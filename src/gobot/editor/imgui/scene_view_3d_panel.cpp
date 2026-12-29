/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * This file is created by Qiqi Wu, 23-3-10
 * SPDX-License-Identifier: Apache-2.0
 */


#include "gobot/editor/imgui/scene_view_3d_panel.hpp"
#include "gobot/editor/node3d_editor.hpp"
#include "gobot/editor/editor.hpp"
#include "gobot/editor/editor_viewport_renderer.hpp"
#include "gobot/editor/ik_ghost_session.hpp"
#include "gobot/editor/motion_planning_session.hpp"
#include "gobot/editor/trajectory_execution_session.hpp"
#include "gobot/core/os/input.hpp"
#include "gobot/main/engine_context.hpp"
#include "gobot/simulation/simulation_server.hpp"
#include "gobot/scene/camera_3d.hpp"
#include "gobot/scene/joint_3d.hpp"
#include "gobot/scene/link_3d.hpp"
#include "gobot/scene/mesh_instance_3d.hpp"
#include "gobot/scene/node.hpp"
#include "gobot/scene/robot_3d.hpp"
#include "gobot/scene/scene_command.hpp"
#include "gobot/error_macros.hpp"
#include "gobot/rendering/render_server.hpp"
#include "gobot/editor/imgui/imgui_utilities.hpp"
#include "imgui_extension/fonts/MaterialDesign.inl"
#include "imgui_extension/icon_fonts/icons_material_design_icons.h"
#include "imgui_extension/gizmos/ImGuizmo.h"
#include "imgui.h"
#include "imgui_internal.h"

#include <fmt/format.h>

#include <vector>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace gobot {

namespace {

Robot3D* FindRobotAncestor(Node* node) {
    return Robot3D::FindOwningRobot(node);
}

Robot3D* FindFirstRobot(Node* node) {
    if (!node) {
        return nullptr;
    }

    if (auto* robot = Object::PointerCastTo<Robot3D>(node);
        robot != nullptr && !robot->IsMountedSubRobot()) {
        return robot;
    }

    for (std::size_t i = 0; i < node->GetChildCount(); ++i) {
        if (auto* robot = FindFirstRobot(node->GetChild(static_cast<int>(i)))) {
            return robot;
        }
    }

    return nullptr;
}

template <typename T>
T* ResolveLiveSceneNode(Node* root, ObjectID id) {
    if (!root || id.IsNull()) return nullptr;
    auto* node = Object::PointerCastTo<T>(ObjectDB::GetInstance(id));
    return node && !node->IsDeletedInUndo() && (node == root || root->IsAncestorOf(node)) ? node : nullptr;
}

Node* ResolveHoveredNode(Node* root, ObjectID id) {
    return ResolveLiveSceneNode<Node>(root, id);
}

Robot3D* FindActiveRobot(Node* scene_root, Node* hovered_node) {
    if (auto* robot = FindRobotAncestor(Editor::GetInstance()->GetSelected())) {
        return robot;
    }
    if (auto* robot = FindRobotAncestor(hovered_node)) {
        return robot;
    }
    return FindFirstRobot(scene_root);
}

bool IsJointMotionEditable(Joint3D* joint) {
    if (!joint) {
        return false;
    }

    auto* robot = FindRobotAncestor(joint);
    return !robot || robot->GetMode() == RobotMode::Motion;
}

Joint3D* FindNearestAncestorJoint(Node* node) {
    Node* current = node;
    while (current) {
        if (auto* joint = Object::PointerCastTo<Joint3D>(current)) {
            return joint;
        }
        current = current->GetParent();
    }
    return nullptr;
}

Joint3D* FindMotionJointForViewportTarget(Node* target) {
    if (!target) {
        return nullptr;
    }

    if (auto* joint = Object::PointerCastTo<Joint3D>(target)) {
        return IsJointMotionEditable(joint) ? joint : nullptr;
    }

    auto* robot = FindRobotAncestor(target);
    if (!robot || robot->GetMode() != RobotMode::Motion) {
        return nullptr;
    }

    auto* parent_joint = FindNearestAncestorJoint(target->GetParent());
    return IsJointMotionEditable(parent_joint) ? parent_joint : nullptr;
}

bool ProjectWorldPoint(const Camera3D* camera,
                       const ImVec2& viewport_position,
                       const ImVec2& viewport_size,
                       const Vector3& world,
                       ImVec2& screen) {
    Vector4 world_h(world.x(), world.y(), world.z(), 1.0f);
    Vector4 clip = camera->GetProjectionMatrix() * camera->GetViewMatrix() * world_h;
    if (std::abs(clip.w()) <= CMP_EPSILON) {
        return false;
    }

    const Vector3 ndc = clip.head<3>() / clip.w();
    if (ndc.z() < -1.0f || ndc.z() > 1.0f) {
        return false;
    }

    screen.x = viewport_position.x + static_cast<float>((ndc.x() + 1.0f) * 0.5f * viewport_size.x);
    screen.y = viewport_position.y + static_cast<float>((1.0f - ndc.y()) * 0.5f * viewport_size.y);
    return true;
}

Vector3 GetJointInteractionPosition(const Joint3D* joint);

bool GetJointScreenAxis(Joint3D* joint,
                        const Camera3D* camera,
                        const ImVec2& viewport_position,
                        const ImVec2& viewport_size,
                        ImVec2& screen_axis) {
    if (!joint || !camera) {
        return false;
    }

    const Vector3 joint_position = GetJointInteractionPosition(joint);
    const Vector3 world_axis = joint->GetGlobalTransform().linear() * joint->GetAxis().normalized();
    ImVec2 joint_screen;
    ImVec2 axis_screen;
    if (!ProjectWorldPoint(camera, viewport_position, viewport_size, joint_position, joint_screen) ||
        !ProjectWorldPoint(camera, viewport_position, viewport_size, joint_position + world_axis, axis_screen)) {
        return false;
    }

    screen_axis = {axis_screen.x - joint_screen.x, axis_screen.y - joint_screen.y};
    const float length = std::sqrt(screen_axis.x * screen_axis.x + screen_axis.y * screen_axis.y);
    if (length <= 2.0f) {
        return false;
    }

    screen_axis.x /= length;
    screen_axis.y /= length;
    return true;
}

Vector3 CameraPlaneDeltaToWorld(const Camera3D* camera, const ImVec2& mouse_delta, RealType scale) {
    if (camera == nullptr) {
        return Vector3::Zero();
    }

    const Vector3 view_direction = camera->GetViewMatrixAt() - camera->GetViewMatrixEye();
    const Vector3 view_right = view_direction.squaredNorm() > CMP_EPSILON2
            ? view_direction.cross(camera->GetViewMatrixUp()).normalized()
            : Vector3::UnitX();
    const Vector3 view_up = camera->GetViewMatrixUp().normalized();
    return (view_right * static_cast<RealType>(mouse_delta.x) +
            view_up * static_cast<RealType>(-mouse_delta.y)) * scale;
}

RealType MouseDepthScale(const Camera3D* camera,
                         const Vector3& point,
                         const ImVec2& viewport_size) {
    if (camera == nullptr || viewport_size.y <= 0.0f) {
        return 1.0;
    }

    const Vector3 view_direction = camera->GetViewMatrixAt() - camera->GetViewMatrixEye();
    if (view_direction.squaredNorm() <= CMP_EPSILON2) {
        return 1.0;
    }

    const RealType depth = std::max<RealType>(1.0, (point - camera->GetViewMatrixEye()).dot(view_direction.normalized()));
    const RealType fovy_radians = camera->GetFovy() * M_PI / 180.0;
    return 2.0 * depth * std::tan(fovy_radians * 0.5) / std::max<RealType>(1.0, viewport_size.y);
}

Vector3 LinkLocalPoint(Link3D* link, const Vector3& world_point) {
    if (link == nullptr) {
        return Vector3::Zero();
    }
    return link->GetGlobalTransform().inverse() * world_point;
}

Vector3 GetJointInteractionPosition(const Joint3D* joint) {
    if (joint == nullptr) {
        return Vector3::Zero();
    }

    if (joint->GetJointType() == JointType::Prismatic && joint->GetChildCount() > 0) {
        if (auto* child_3d = Object::PointerCastTo<Node3D>(joint->GetChild(0))) {
            return child_3d->GetGlobalPosition();
        }
    }

    return joint->GetGlobalPosition();
}

float GetJointScreenRotationSign(Joint3D* joint, const Camera3D* camera) {
    if (!joint || !camera) {
        return 1.0f;
    }

    const Vector3 world_axis = joint->GetGlobalTransform().linear() * joint->GetAxis().normalized();
    const Vector3 joint_to_camera = camera->GetViewMatrixEye() - GetJointInteractionPosition(joint);
    if (joint_to_camera.isZero(CMP_EPSILON)) {
        return 1.0f;
    }

    return world_axis.dot(joint_to_camera.normalized()) >= 0.0 ? -1.0f : 1.0f;
}

float AngleAroundScreenPoint(const ImVec2& center, const ImVec2& point) {
    return std::atan2(point.y - center.y, point.x - center.x);
}

float WrappedAngleDelta(float from, float to) {
    float delta = to - from;
    while (delta > static_cast<float>(M_PI)) {
        delta -= static_cast<float>(M_PI * 2.0);
    }
    while (delta < static_cast<float>(-M_PI)) {
        delta += static_cast<float>(M_PI * 2.0);
    }
    return delta;
}

const char* JointTypeName(JointType joint_type) {
    switch (joint_type) {
        case JointType::Fixed:
            return "Fixed";
        case JointType::Revolute:
            return "Revolute";
        case JointType::Continuous:
            return "Continuous";
        case JointType::Prismatic:
            return "Prismatic";
        default:
            return "Joint";
    }
}

bool IsJointAtLowerLimit(const Joint3D* joint) {
    return joint && joint->HasJointPositionLimits() &&
           std::abs(joint->GetJointPosition() - joint->GetLowerLimit()) <= 0.0001;
}

bool IsJointAtUpperLimit(const Joint3D* joint) {
    return joint && joint->HasJointPositionLimits() &&
           std::abs(joint->GetJointPosition() - joint->GetUpperLimit()) <= 0.0001;
}

double DisplayJointPosition(JointType joint_type, RealType value) {
    if (joint_type == JointType::Revolute || joint_type == JointType::Continuous) {
        return static_cast<double>(value * 180.0 / M_PI);
    }

    return static_cast<double>(value);
}

const char* JointPositionUnit(JointType joint_type) {
    if (joint_type == JointType::Revolute || joint_type == JointType::Continuous) {
        return "deg";
    }

    if (joint_type == JointType::Prismatic) {
        return "m";
    }

    return "";
}

bool ImGuiBlocksViewportInput() {
    ImGuiContext* context = ImGui::GetCurrentContext();
    if (context == nullptr) {
        return false;
    }

    return ImGui::IsPopupOpen(nullptr, ImGuiPopupFlags_AnyPopupId);
}

bool IsSceneRuntimePlaying() {
    auto* editor = Editor::GetInstanceOrNull();
    auto* simulation = SimulationServer::HasInstance() ? SimulationServer::GetInstance() : nullptr;
    return editor != nullptr &&
           editor->IsScenePlaySessionRunning() &&
           simulation != nullptr &&
           !simulation->IsPaused();
}

Link3D* FindNearestAncestorLink(Node* node) {
    Node* current = node;
    while (current != nullptr) {
        if (auto* link = Object::PointerCastTo<Link3D>(current)) {
            return link;
        }
        current = current->GetParent();
    }
    return nullptr;
}

bool ApplyRuntimeSpringForce(Link3D* link,
                             const Vector3& local_point,
                             const Vector3& target_point,
                             const Vector3& force_hint) {
    if (link == nullptr || !SimulationServer::HasInstance()) {
        return false;
    }

    Robot3D* robot = FindRobotAncestor(link);
    if (robot == nullptr) {
        return false;
    }

    SimulationScene* runtime_scene = SimulationServer::GetInstance()->GetRuntimeScene();
    return runtime_scene != nullptr &&
           runtime_scene->SetLinkSpringForce(robot->GetName(),
                                             link->GetName(),
                                             local_point,
                                             target_point,
                                             force_hint);
}

void ClearRuntimeExternalForce() {
    if (SimulationServer::HasInstance()) {
        SimulationScene* runtime_scene = SimulationServer::GetInstance()->GetRuntimeScene();
        if (runtime_scene != nullptr) {
            runtime_scene->ClearExternalForces();
        }
    }
}

std::string FormatShortCollisionShapeName(std::string_view raw) {
    // Strip surrounding quotes if present.
    while (!raw.empty() && (raw.front() == '\'' || raw.front() == '"' || raw.front() == ' ')) {
        raw.remove_prefix(1);
    }
    while (!raw.empty() && (raw.back() == '\'' || raw.back() == '"' || raw.back() == ' ')) {
        raw.remove_suffix(1);
    }
    if (raw.empty()) {
        return {};
    }
    // Robot shape format: "robot/link//root/.../shape" -> return "link".
    if (const std::size_t dbl = raw.find("//"); dbl != std::string_view::npos && dbl > 0) {
        const std::string_view prefix = raw.substr(0, dbl);
        if (const std::size_t slash = prefix.rfind('/'); slash != std::string_view::npos) {
            return std::string(prefix.substr(slash + 1));
        }
        return std::string(prefix);
    }
    // Obstacle scene path format: "/root/.../Node/Collision" -> return last 1-2 path segments.
    const std::size_t last_slash = raw.rfind('/');
    if (last_slash == std::string_view::npos) {
        return std::string(raw);
    }
    const std::string_view leaf = raw.substr(last_slash + 1);
    if (leaf == "Collision" || leaf == "CollisionShape" || leaf == "CollisionShape3D") {
        const std::string_view parent_part = raw.substr(0, last_slash);
        if (const std::size_t prev_slash = parent_part.rfind('/'); prev_slash != std::string_view::npos) {
            return std::string(parent_part.substr(prev_slash + 1));
        }
    }
    return std::string(leaf);
}

std::string FormatCollisionPairForHud(const std::string& pair_str) {
    if (pair_str.empty()) {
        return "margin";
    }
    std::string_view sv = pair_str;
    if (sv.size() >= 2 && sv.front() == '(' && sv.back() == ')') {
        sv.remove_prefix(1);
        sv.remove_suffix(1);
    }
    const std::size_t comma = sv.find(',');
    if (comma == std::string_view::npos) {
        return FormatShortCollisionShapeName(sv);
    }
    const std::string a = FormatShortCollisionShapeName(sv.substr(0, comma));
    const std::string b = FormatShortCollisionShapeName(sv.substr(comma + 1));
    if (a.empty() || b.empty()) {
        return pair_str;
    }
    return a + " <-> " + b;
}

}

void DrawJointMotionHint(Joint3D* joint,
                         const Camera3D* camera,
                         const ImVec2& viewport_position,
                         const ImVec2& viewport_size,
                         ImDrawList* draw_list,
                         bool dragging);

SceneView3DPanel::SceneView3DPanel()
{
    SetName("SceneView3D");
    SetImGuiWindow(ICON_MDI_EYE " Viewer", "scene_view3d");
    SetClosable(false);
    SetImGuiWindowFlag(ImGuiWindowFlags_NoCollapse | ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoScrollWithMouse);
    SetImGuiStyleVar(ImGuiStyleVar_WindowPadding, {0, 0});

    viewport_renderer_ = std::make_unique<EditorViewportRenderer>();

    view_port_ = RS::GetInstance()->ViewportCreate();
}

SceneView3DPanel::~SceneView3DPanel() {
    RS::GetInstance()->Free(view_port_);
}

bool SceneView3DPanel::Begin() {
    if (auto* editor = Editor::GetInstanceOrNull()) {
        SetImGuiWindow(std::string(ICON_MDI_EYE " ") + editor->GetSceneViewTitle(), "scene_view3d");
    }
    return ImGuiWindow::Begin();
}

void SceneView3DPanel::OnImGuiContent()
{
    auto* camera_3d = Node3DEditor::GetInstance()->GetCamera3D();
    if(!camera_3d) {
        return;
    }

    const float viewport_top_offset = 56.0f;
    const ImVec2 window_size = ImGui::GetWindowSize();
    const ImVec2 main_viewport_size = ImGui::GetMainViewport()->Size;
    ImVec2 scene_view_size = {window_size.x, window_size.y - viewport_top_offset};

    if (scene_view_size.x <= 0.0f || scene_view_size.y <= 0.0f) {
        return;
    }

    scene_view_size.x = std::min(scene_view_size.x, main_viewport_size.x);
    scene_view_size.y = std::min(scene_view_size.y, main_viewport_size.y);

    if (scene_view_size.x <= 0.0f || scene_view_size.y <= 0.0f) {
        return;
    }

    scene_view_size.x -= static_cast<int>(scene_view_size.x) % 2 != 0 ? 1.0f : 0.0f;
    scene_view_size.y -= static_cast<int>(scene_view_size.y) % 2 != 0 ? 1.0f : 0.0f;

    RealType aspect = static_cast<RealType>(scene_view_size.x) / static_cast<RealType>(scene_view_size.y);

    if(!AlmostEqual(aspect, camera_3d->GetAspect())) {
        camera_3d->SetAspect(aspect);
    }

    scene_view_size.x -= static_cast<int>(scene_view_size.x) % 2 != 0 ? 1.0f : 0.0f;
    scene_view_size.y -= static_cast<int>(scene_view_size.y) % 2 != 0 ? 1.0f : 0.0f;

    Resize(static_cast<uint32_t>(scene_view_size.x), static_cast<uint32_t>(scene_view_size.y));

    auto* scene_root = Editor::GetInstance()->GetActiveSceneRoot();
    std::shared_ptr<const SimulationStateFrame> physics_frame;
    const PhysicsWorldSettings* physics_settings = nullptr;
    if (SimulationServer::HasInstance()) {
        const auto* simulation = SimulationServer::GetInstance();
        if (simulation->GetSceneRoot() == scene_root) {
            physics_frame = simulation->CaptureStateFrame();
            physics_settings = &simulation->GetPhysicsWorldSettings();
        }
    }
    static const std::vector<DebugArrow> empty_debug_arrows;
    auto* editor = Editor::GetInstance();
    const EngineContext* engine_context = editor->GetEngineContext();
    auto* ik_session = editor->GetIKGhostSession();
    auto* planning_session = editor->GetMotionPlanningSession();
    auto* exec_session = editor->GetTrajectoryExecutionSession();
    const std::vector<DebugArrow>& debug_arrows = engine_context != nullptr
                                                          ? engine_context->GetDebugArrows()
                                                          : empty_debug_arrows;
    std::vector<VisualMeshRenderItem> overlay_meshes;
    DebugPrimitivesData debug_primitives;
    CollectPlanningAndExecutionOverlays(editor, &overlay_meshes, &debug_primitives);

    ImGui::SetCursorPos({0.0f, viewport_top_offset});
    const ImVec2 scene_view_position = ImGui::GetCursorScreenPos();
    ImVec2 min_bound = scene_view_position;
    ImVec2 max_bound = { min_bound.x + scene_view_size.x, min_bound.y + scene_view_size.y };

    const bool play_session_active_early = editor->IsPlayActiveOrResetPending();
    bool has_viewport_drop_preview = false;
    ViewportSceneDropResult viewport_drop_preview;
    bool has_mesh_or_model_preview = false;
    Vector3 mesh_or_model_preview_point = Vector3::Zero();
    bool has_material_preview = false;
    Node* material_preview_hit_mesh = nullptr;
    Vector3 material_preview_hit_point = Vector3::Zero();
    if (!play_session_active_early && scene_root != nullptr) {
        const ImGuiPayload* active_payload = ImGui::GetDragDropPayload();
        if (active_payload != nullptr &&
            active_payload->Data != nullptr &&
            active_payload->DataSize > 0 &&
            ImGui::IsMouseHoveringRect(min_bound, max_bound, false)) {
            if (active_payload->IsDataType("GobotSceneResource")) {
                const std::string dragged_scene_path(static_cast<const char*>(active_payload->Data));
                const std::string owner_scene_path =
                        (engine_context != nullptr && !engine_context->GetSceneSourcePath().empty())
                                ? engine_context->GetSceneSourcePath()
                                : editor->GetCurrentScenePath();
                viewport_drop_preview = SceneAuthoring::ResolveViewportSceneDrop(
                        dragged_scene_path,
                        scene_root,
                        camera_3d,
                        scene_view_position,
                        scene_view_size,
                        ImGui::GetMousePos(),
                        viewport_renderer_.get(),
                        owner_scene_path,
                        editor->IsSceneTreeReadOnly());
                has_viewport_drop_preview = true;
                SceneAuthoring::BuildDropPreviewOverlays(
                        viewport_drop_preview, &overlay_meshes, &debug_primitives);
            } else if (active_payload->IsDataType("GobotMeshResource") ||
                       active_payload->IsDataType("GobotRobotModelResource")) {
                has_mesh_or_model_preview = SceneAuthoring::ResolveViewportPlacementPoint(
                        scene_root, camera_3d, scene_view_position, scene_view_size,
                        ImGui::GetMousePos(), viewport_renderer_.get(),
                        &mesh_or_model_preview_point);
                if (has_mesh_or_model_preview) {
                    const Vector3 o = mesh_or_model_preview_point;
                    constexpr RealType kAxisLen = static_cast<RealType>(0.18);
                    debug_primitives.lines.push_back({o, o + Vector3::UnitX() * kAxisLen, Color(0.95f, 0.28f, 0.28f, 0.95f), 2.5f});
                    debug_primitives.lines.push_back({o, o + Vector3::UnitY() * kAxisLen, Color(0.28f, 0.92f, 0.36f, 0.95f), 2.5f});
                    debug_primitives.lines.push_back({o, o + Vector3::UnitZ() * kAxisLen, Color(0.28f, 0.56f, 0.98f, 0.95f), 2.5f});
                    debug_primitives.spheres.push_back({o, static_cast<RealType>(0.025), Color(0.20f, 0.88f, 0.68f, 0.95f), 2.0f});
                }
            } else if (active_payload->IsDataType("GobotMaterialResource")) {
                Node* hit_node = nullptr;
                bool hit_surf = false;
                if (SceneAuthoring::ResolveViewportPlacementPoint(
                            scene_root, camera_3d, scene_view_position, scene_view_size,
                            ImGui::GetMousePos(), viewport_renderer_.get(),
                            &material_preview_hit_point, &hit_node, &hit_surf) &&
                    hit_surf && hit_node != nullptr) {
                    for (Node* c = hit_node; c != nullptr; c = c->GetParent()) {
                        if (Object::PointerCastTo<MeshInstance3D>(c) != nullptr) {
                            material_preview_hit_mesh = c;
                            break;
                        }
                        if (c == scene_root) break;
                    }
                    has_material_preview = true;
                    debug_primitives.spheres.push_back(
                            {material_preview_hit_point,
                             static_cast<RealType>(0.028),
                             material_preview_hit_mesh != nullptr ? Color(0.20f, 0.95f, 0.65f, 0.95f)
                                                                  : Color(0.96f, 0.30f, 0.30f, 0.95f),
                             2.0f});
                }
            }
        }
    }

    const bool show_collision_debug = true;
    viewport_renderer_->Render(view_port_,
                               scene_root,
                               camera_3d,
                               physics_frame ? &physics_frame->state : nullptr,
                               physics_settings,
                               debug_arrows,
                               show_collision_debug,
                               overlay_meshes,
                               debug_primitives.Empty() ? nullptr : &debug_primitives);

    const auto render_texture = static_cast<ImTextureID>(
            reinterpret_cast<std::uintptr_t>(RS::GetInstance()->GetRenderTargetColorTextureNativeHandle(view_port_)));
    ImGuiUtilities::Image(render_texture,
                          {scene_view_size.x, scene_view_size.y},
                          {0.0f, 1.0f},
                          {1.0f, 0.0f});

    // Accept .jscn, mesh, material, and URDF/MJCF drops directly onto the 3D Viewport.
    if (!play_session_active_early && scene_root != nullptr && ImGui::BeginDragDropTarget()) {
        if (const ImGuiPayload* peek = ImGui::AcceptDragDropPayload(
                    "GobotSceneResource",
                    ImGuiDragDropFlags_AcceptPeekOnly | ImGuiDragDropFlags_AcceptNoDrawDefaultRect);
            peek != nullptr && peek->Data != nullptr && peek->DataSize > 0) {
            const std::string dragged_scene_path(static_cast<const char*>(peek->Data));
            const std::string owner_scene_path =
                    (engine_context != nullptr && !engine_context->GetSceneSourcePath().empty())
                            ? engine_context->GetSceneSourcePath()
                            : editor->GetCurrentScenePath();
            const ViewportSceneDropResult drop = has_viewport_drop_preview
                    ? viewport_drop_preview
                    : SceneAuthoring::ResolveViewportSceneDrop(
                              dragged_scene_path,
                              scene_root,
                              camera_3d,
                              scene_view_position,
                              scene_view_size,
                              ImGui::GetMousePos(),
                              viewport_renderer_.get(),
                              owner_scene_path,
                              editor->IsSceneTreeReadOnly());
            ImGui::BeginTooltip();
            if (drop.validation.valid) {
                const bool is_replace =
                        drop.validation.action_kind == SceneDropActionKind::ReplaceMountedInstance;
                ImGui::TextColored(
                        is_replace ? ImVec4(0.32f, 0.86f, 0.98f, 1.0f) : ImVec4(0.35f, 0.92f, 0.58f, 1.0f),
                        "%s %s",
                        is_replace ? ICON_MDI_SWAP_HORIZONTAL : ICON_MDI_CHECK_CIRCLE,
                        drop.validation.summary.c_str());
                if (!drop.validation.advisory_warning.empty()) {
                    ImGui::TextColored({0.96f, 0.74f, 0.26f, 1.0f}, "%s",
                                       drop.validation.advisory_warning.c_str());
                }
            } else if (!drop.validation.reason.empty()) {
                ImGui::TextColored({0.96f, 0.36f, 0.36f, 1.0f}, "%s %s",
                                   ICON_MDI_ALERT_CIRCLE, drop.validation.reason.c_str());
            }
            ImGui::EndTooltip();

            const ImGuiPayload* delivered = ImGui::AcceptDragDropPayload(
                    "GobotSceneResource", ImGuiDragDropFlags_AcceptNoDrawDefaultRect);
            if (delivered != nullptr && delivered->IsDelivery()) {
                if (drop.validation.valid) {
                    if (drop.validation.action_kind == SceneDropActionKind::ReplaceMountedInstance) {
                        Node* replace_target = Object::PointerCastTo<Node>(
                                ObjectDB::GetInstance(drop.validation.replace_target_node_id));
                        if (replace_target != nullptr) {
                            editor->RequestReplaceSceneInstance(replace_target, dragged_scene_path);
                        }
                    } else {
                        Node* drop_parent = Object::PointerCastTo<Node>(
                                ObjectDB::GetInstance(drop.validation.target_parent_id));
                        if (drop_parent == nullptr) {
                            drop_parent = scene_root;
                        }
                        const bool apply_world_tf =
                                drop.validation.action_kind != SceneDropActionKind::MountRobotOnJoint;
                        editor->AddSceneToEditedSceneAtTransform(
                                dragged_scene_path,
                                drop_parent,
                                drop.ghost_world_transform,
                                apply_world_tf);
                    }
                } else if (!drop.validation.reason.empty()) {
                    editor->SetAuthoringStatusNotice(true, drop.validation.reason);
                }
            }
        } else if (const ImGuiPayload* mesh_peek = ImGui::AcceptDragDropPayload(
                           "GobotMeshResource",
                           ImGuiDragDropFlags_AcceptPeekOnly | ImGuiDragDropFlags_AcceptNoDrawDefaultRect);
                   mesh_peek != nullptr && mesh_peek->Data != nullptr && mesh_peek->DataSize > 0) {
            const std::string mesh_path(static_cast<const char*>(mesh_peek->Data));
            Vector3 pt = mesh_or_model_preview_point;
            if (!has_mesh_or_model_preview) {
                SceneAuthoring::ResolveViewportPlacementPoint(
                        scene_root, camera_3d, scene_view_position, scene_view_size,
                        ImGui::GetMousePos(), viewport_renderer_.get(), &pt);
            }
            ImGui::BeginTooltip();
            ImGui::TextColored({0.35f, 0.92f, 0.58f, 1.0f}, "%s Place mesh '%s'",
                               ICON_MDI_CHECK_CIRCLE,
                               std::filesystem::path(mesh_path).filename().string().c_str());
            ImGui::EndTooltip();
            const ImGuiPayload* delivered = ImGui::AcceptDragDropPayload(
                    "GobotMeshResource", ImGuiDragDropFlags_AcceptNoDrawDefaultRect);
            if (delivered != nullptr && delivered->IsDelivery()) {
                Affine3 tf = Affine3::Identity();
                tf.translation() = pt;
                editor->AddMeshToEditedSceneAtTransform(mesh_path, scene_root, tf, true);
            }
        } else if (const ImGuiPayload* mat_peek = ImGui::AcceptDragDropPayload(
                           "GobotMaterialResource",
                           ImGuiDragDropFlags_AcceptPeekOnly | ImGuiDragDropFlags_AcceptNoDrawDefaultRect);
                   mat_peek != nullptr && mat_peek->Data != nullptr && mat_peek->DataSize > 0) {
            const std::string mat_path(static_cast<const char*>(mat_peek->Data));
            Node* target_mesh = material_preview_hit_mesh;
            if (!has_material_preview) {
                Node* hit_node = nullptr;
                bool hit_surf = false;
                Vector3 hit_pt = Vector3::Zero();
                if (SceneAuthoring::ResolveViewportPlacementPoint(
                            scene_root, camera_3d, scene_view_position, scene_view_size,
                            ImGui::GetMousePos(), viewport_renderer_.get(),
                            &hit_pt, &hit_node, &hit_surf) &&
                    hit_surf && hit_node != nullptr) {
                    for (Node* c = hit_node; c != nullptr; c = c->GetParent()) {
                        if (Object::PointerCastTo<MeshInstance3D>(c) != nullptr) {
                            target_mesh = c;
                            break;
                        }
                        if (c == scene_root) break;
                    }
                }
            }
            ImGui::BeginTooltip();
            if (target_mesh != nullptr) {
                ImGui::TextColored({0.35f, 0.92f, 0.58f, 1.0f}, "%s Apply material '%s' to '%s'",
                                   ICON_MDI_CHECK_CIRCLE,
                                   std::filesystem::path(mat_path).filename().string().c_str(),
                                   target_mesh->GetName().c_str());
            } else {
                ImGui::TextColored({0.96f, 0.36f, 0.36f, 1.0f},
                                   "%s Hover a MeshInstance3D to apply material",
                                   ICON_MDI_ALERT_CIRCLE);
            }
            ImGui::EndTooltip();
            const ImGuiPayload* delivered = ImGui::AcceptDragDropPayload(
                    "GobotMaterialResource", ImGuiDragDropFlags_AcceptNoDrawDefaultRect);
            if (delivered != nullptr && delivered->IsDelivery()) {
                if (target_mesh != nullptr) {
                    editor->ApplyMaterialToNode(target_mesh, mat_path);
                } else {
                    editor->SetAuthoringStatusNotice(true, "Material drop did not hit a MeshInstance3D.");
                }
            }
        } else if (const ImGuiPayload* model_peek = ImGui::AcceptDragDropPayload(
                           "GobotRobotModelResource",
                           ImGuiDragDropFlags_AcceptPeekOnly | ImGuiDragDropFlags_AcceptNoDrawDefaultRect);
                   model_peek != nullptr && model_peek->Data != nullptr && model_peek->DataSize > 0) {
            const std::string model_path(static_cast<const char*>(model_peek->Data));
            Vector3 pt = mesh_or_model_preview_point;
            if (!has_mesh_or_model_preview) {
                SceneAuthoring::ResolveViewportPlacementPoint(
                        scene_root, camera_3d, scene_view_position, scene_view_size,
                        ImGui::GetMousePos(), viewport_renderer_.get(), &pt);
            }
            ImGui::BeginTooltip();
            ImGui::TextColored({0.35f, 0.92f, 0.58f, 1.0f}, "%s Import robot model '%s' in-memory",
                               ICON_MDI_CHECK_CIRCLE,
                               std::filesystem::path(model_path).filename().string().c_str());
            ImGui::EndTooltip();
            const ImGuiPayload* delivered = ImGui::AcceptDragDropPayload(
                    "GobotRobotModelResource", ImGuiDragDropFlags_AcceptNoDrawDefaultRect);
            if (delivered != nullptr && delivered->IsDelivery()) {
                Affine3 tf = Affine3::Identity();
                tf.translation() = pt;
                editor->ImportRobotModelToEditedSceneAtTransform(model_path, scene_root, tf, true);
            }
        }
        ImGui::EndDragDropTarget();
    }

    auto* node3d_editor = Node3DEditor::GetInstance();
    ImGuizmo::SetRect(scene_view_position.x, scene_view_position.y, scene_view_size.x, scene_view_size.y);
    ImGuizmo::SetGizmoSizeClipSpace(0.13f);
    node3d_editor->OnImGuizmo();

    const ImVec2 toolbar_position{scene_view_position.x + 8.0f, scene_view_position.y + 8.0f};
    const ImVec2 toolbar_size = GetToolBarSize(toolbar_position);
    const ImVec2 toolbar_max{toolbar_position.x + toolbar_size.x, toolbar_position.y + toolbar_size.y};
    const bool toolbar_blocks_viewport_input = ImGui::IsMouseHoveringRect(toolbar_position, toolbar_max, false);
    const bool imgui_blocks_viewport_input = ImGuiBlocksViewportInput() || toolbar_blocks_viewport_input;
    bool mouse_inside_rect = ImGui::IsMouseHoveringRect(min_bound, max_bound) && !imgui_blocks_viewport_input;

    auto* input = Input::GetInstance();
    if (!Editor::GetInstance()->IsScenePlaySessionRunning()) {
        input->SetControlFocus(false);
    } else {
        const bool viewport_clicked =
                mouse_inside_rect && ImGui::IsMouseClicked(ImGuiMouseButton_Left) &&
                !ImGuizmo::IsUsing() && !ImGuizmo::IsOver();
        const bool viewport_accepts_keyboard =
                !ImGuiBlocksViewportInput();
        if (viewport_clicked && viewport_accepts_keyboard) {
            ImGui::ClearActiveID();
            input->SetControlFocus(true);
        } else if (viewport_accepts_keyboard &&
                   !ImGui::GetIO().WantTextInput &&
                   (mouse_inside_rect || input->HasControlFocus())) {
            input->SetControlFocus(true);
        } else if (!viewport_accepts_keyboard || ImGui::GetIO().WantTextInput) {
            input->SetControlFocus(false);
        }
    }

    ProcessViewportInput(scene_root, scene_view_position, scene_view_size, mouse_inside_rect,
                         imgui_blocks_viewport_input);
    Joint3D* dragged_joint = ResolveLiveSceneNode<Joint3D>(scene_root, dragged_joint_id_);
    if (dragged_joint == nullptr) {
        dragged_joint_id_ = ObjectID{};
    }
    Joint3D* motion_target_joint = ResolveLiveSceneNode<Joint3D>(scene_root, motion_target_joint_id_);
    if (motion_target_joint == nullptr) {
        motion_target_joint_id_ = ObjectID{};
    }
    node3d_editor->SetNeedUpdateCamera(mouse_inside_rect && !dragged_joint && !drag_force_active_ &&
                                       !ImGuizmo::IsUsing() && !ImGuizmo::IsOver());

    const bool play_session_active = editor->IsPlayActiveOrResetPending();
    auto* selected_motion_joint = play_session_active
            ? nullptr
            : FindMotionJointForViewportTarget(editor->GetSelected());
    auto* active_motion_joint = play_session_active
            ? nullptr
            : (dragged_joint ? dragged_joint
                             : (motion_target_joint ? motion_target_joint : selected_motion_joint));
    viewport_renderer_->RenderOverlay(scene_root, camera_3d, scene_view_position, scene_view_size,
                                      ImGui::GetWindowDrawList(), ResolveHoveredNode(scene_root, hovered_node_id_), active_motion_joint,
                                      !play_session_active, joint_handle_display_mode_);
    const bool show_motion_hint = !play_session_active &&
                                  (joint_handle_display_mode_ != JointHandleDisplayMode::Hidden ||
                                   dragged_joint != nullptr);
    if (show_motion_hint) {
        DrawJointMotionHint(active_motion_joint,
                            camera_3d,
                            scene_view_position,
                            scene_view_size,
                            ImGui::GetWindowDrawList(),
                            dragged_joint != nullptr);
    }
    // Stack bottom-left viewport HUD badges upward cleanly so Selection, IK Ghost, Trajectory,
    // and Motion Planning badges never overlap (S2.4.7e e4).
    float bottom_left_hud_y = scene_view_position.y + scene_view_size.y - 10.0f;
    if (scene_view_size.x >= 180.0f && scene_view_size.y >= 120.0f) {
        const auto& selected_nodes = editor->GetSelectedNodes();
        Node* primary_sel = editor->GetSelected();
        if (primary_sel != nullptr && !selected_nodes.empty()) {
            std::string sel_label;
            if (selected_nodes.size() == 1u) {
                const auto type_sv = primary_sel->GetType().get_name();
                const std::string type_name(type_sv.data(), type_sv.size());
                sel_label = fmt::format("{}  ·  {}", primary_sel->GetName(), type_name);
            } else {
                sel_label = fmt::format("{}  (+{} selected)",
                                        primary_sel->GetName(),
                                        selected_nodes.size() - 1u);
            }
            const ImVec2 pad{9.0f, 5.0f};
            const float max_badge_w = std::max(80.0f, scene_view_size.x - 24.0f);
            const float max_text_w = std::max(40.0f, max_badge_w - pad.x * 2.0f);
            ImVec2 tsz = ImGui::CalcTextSize(sel_label.c_str());
            if (tsz.x > max_text_w && sel_label.size() > 6u) {
                while (sel_label.size() > 4u &&
                       ImGui::CalcTextSize((sel_label + "...").c_str()).x > max_text_w) {
                    sel_label.pop_back();
                }
                sel_label += "...";
                tsz = ImGui::CalcTextSize(sel_label.c_str());
            }
            auto* draw_list = ImGui::GetWindowDrawList();
            const float box_h = tsz.y + pad.y * 2.0f;
            const ImVec2 bmin{scene_view_position.x + 10.0f, bottom_left_hud_y - box_h};
            const ImVec2 bmax{bmin.x + std::min(tsz.x + pad.x * 2.0f, max_badge_w), bottom_left_hud_y};
            ImVec4 bg_col = ImGui::GetStyleColorVec4(ImGuiCol_PopupBg);
            bg_col.w = 0.80f;
            ImVec4 border_col = ImGui::GetStyleColorVec4(ImGuiCol_Border);
            border_col.w = std::max(border_col.w, 0.55f);
            draw_list->AddRectFilled(bmin, bmax, ImGui::ColorConvertFloat4ToU32(bg_col), 5.0f);
            draw_list->AddRect(bmin, bmax, ImGui::ColorConvertFloat4ToU32(border_col), 5.0f, 0, 1.0f);
            draw_list->AddText({bmin.x + pad.x, bmin.y + pad.y},
                               ImGui::GetColorU32(ImGuiCol_Text),
                               sel_label.c_str());
            bottom_left_hud_y = bmin.y - 6.0f;
        }
    }
    if (ik_session != nullptr && !play_session_active && ik_session->IsEnabled()) {
        const IKGhostDiagnostics diag = ik_session->GetDiagnostics();
        auto* draw_list = ImGui::GetWindowDrawList();
        if (diag.status == IKGhostStatus::PoseNotSolved && diag.displayed_seq == diag.target_seq &&
            ik_session->HasActiveTarget()) {
            ImVec2 target_screen;
            if (ProjectWorldPoint(camera_3d, scene_view_position, scene_view_size,
                                  ik_session->GetTargetPose().translation(), target_screen)) {
                const ImU32 red = IM_COL32(245, 72, 72, 240);
                draw_list->AddCircle(target_screen, 11.0f, red, 20, 2.0f);
                draw_list->AddLine({target_screen.x - 14.0f, target_screen.y},
                                   {target_screen.x + 14.0f, target_screen.y}, red, 2.0f);
                draw_list->AddLine({target_screen.x, target_screen.y - 14.0f},
                                   {target_screen.x, target_screen.y + 14.0f}, red, 2.0f);
            }
        }
        ImU32 badge_col = IM_COL32(140, 180, 235, 255);
        std::string badge_text;
        const std::string ee_label = diag.end_effector_link.empty() ? "TCP" : diag.end_effector_link;
        switch (diag.status) {
            case IKGhostStatus::Ok:
                badge_col = IM_COL32(52, 224, 112, 255);
                badge_text = fmt::format("IK Ghost [{}]  OK", ee_label);
                if (std::isfinite(diag.min_distance)) {
                    badge_text += fmt::format("  clear {:.1f} mm", diag.min_distance * 1000.0);
                }
                badge_text += fmt::format("  ({:.1f} ms / p95 {:.1f} ms)",
                                          diag.last_solve_ms, diag.p95_input_to_display_ms);
                break;
            case IKGhostStatus::Collision:
                badge_col = IM_COL32(250, 148, 32, 255);
                badge_text = fmt::format("IK Ghost [{}]  COLLISION ({})",
                                         ee_label, FormatCollisionPairForHud(diag.collision_pair));
                if (diag.min_distance == -std::numeric_limits<double>::infinity()) {
                    badge_text += "  mesh intersection (depth unknown)";
                } else if (std::isfinite(diag.min_distance)) {
                    badge_text += fmt::format("  dist {:.1f} mm", diag.min_distance * 1000.0);
                }
                break;
            case IKGhostStatus::PoseNotSolved:
                badge_col = IM_COL32(242, 68, 68, 255);
                badge_text = fmt::format("IK Ghost [{}]  NOT SOLVED  pos {:.1f} mm / rot {:.1f} deg",
                                         ee_label,
                                         diag.pos_err * 1000.0,
                                         diag.rot_err * 180.0 / M_PI);
                break;
            case IKGhostStatus::Solving:
                badge_text = fmt::format("IK Goal [{}]  Solving...", ee_label);
                break;
            default:
                badge_text = fmt::format("IK Goal [{}]  {}",
                                         ee_label,
                                         diag.status_message.empty() ? "Inactive" : diag.status_message);
                break;
        }
        const ImVec2 text_size = ImGui::CalcTextSize(badge_text.c_str());
        const ImVec2 pad{10.0f, 6.0f};
        const float dot_radius = 4.5f;
        const float dot_space = dot_radius * 2.0f + 8.0f;
        const float box_h = text_size.y + pad.y * 2.0f;
        const ImVec2 box_min{scene_view_position.x + 10.0f, bottom_left_hud_y - box_h};
        const ImVec2 box_max{box_min.x + pad.x * 2.0f + dot_space + text_size.x, bottom_left_hud_y};
        draw_list->AddRectFilled(box_min, box_max, IM_COL32(22, 24, 28, 215), 5.0f);
        draw_list->AddRect(box_min, box_max, badge_col, 5.0f, 0, 1.5f);
        draw_list->AddCircleFilled({box_min.x + pad.x + dot_radius,
                                    (box_min.y + box_max.y) * 0.5f},
                                   dot_radius, badge_col, 16);
        draw_list->AddText({box_min.x + pad.x + dot_space, box_min.y + pad.y},
                           IM_COL32(242, 245, 248, 255),
                           badge_text.c_str());
        bottom_left_hud_y = box_min.y - 6.0f;
    }
    if (exec_session != nullptr && exec_session->IsActive()) {
        std::string etext;
        ImU32 ecol = IM_COL32(60, 195, 245, 255);
        if (BuildTrajectoryExecutionHudBadge(exec_session, &etext, &ecol)) {
            auto* draw_list = ImGui::GetWindowDrawList();
            const ImVec2 tsz = ImGui::CalcTextSize(etext.c_str());
            const ImVec2 pad{10.0f, 5.0f};
            const float box_h = tsz.y + pad.y * 2.0f;
            const ImVec2 bmin{scene_view_position.x + 10.0f, bottom_left_hud_y - box_h};
            const ImVec2 bmax{bmin.x + pad.x * 2.0f + tsz.x, bottom_left_hud_y};
            draw_list->AddRectFilled(bmin, bmax, IM_COL32(22, 24, 28, 220), 5.0f);
            draw_list->AddRect(bmin, bmax, ecol, 5.0f, 0, 1.5f);
            draw_list->AddText({bmin.x + pad.x, bmin.y + pad.y}, IM_COL32(242, 245, 248, 255), etext.c_str());
            bottom_left_hud_y = bmin.y - 6.0f;
        }
    } else if (planning_session != nullptr && !editor->IsPlayActiveOrResetPending()) {
        const MotionPlanningDiagnostics pdiag = planning_session->GetDiagnostics();
        const bool show_plan_hud = (pdiag.status == MotionPlanningStatus::Planning ||
                                    pdiag.status == MotionPlanningStatus::Stale ||
                                    planning_session->IsPreviewActive());
        if (show_plan_hud) {
            auto* draw_list = ImGui::GetWindowDrawList();
            ImU32 pcol = IM_COL32(60, 195, 245, 255);
            std::string ptext;
            if (pdiag.status == MotionPlanningStatus::Planning) {
                pcol = IM_COL32(82, 184, 250, 255);
                ptext = "Motion Planning: Solving...";
            } else if (planning_session->GetDebugOverlayData().is_stale) {
                pcol = IM_COL32(250, 148, 32, 255);
                ptext = planning_session->IsPreviewActive()
                        ? fmt::format("Plan Preview (STALE - Re-Plan needed)  t={:.2f}/{:.2f}s",
                                      planning_session->GetPreviewTime(),
                                      planning_session->GetTrajectoryDuration())
                        : "Motion Plan: STALE (Scene/settings changed - click Re-Plan)";
            } else {
                pcol = IM_COL32(48, 220, 238, 255);
                ptext = fmt::format("Plan Preview (Ready)  t={:.2f}/{:.2f}s",
                                    planning_session->GetPreviewTime(),
                                    planning_session->GetTrajectoryDuration());
            }
            const ImVec2 tsz = ImGui::CalcTextSize(ptext.c_str());
            const ImVec2 pad{10.0f, 5.0f};
            const float box_h = tsz.y + pad.y * 2.0f;
            const ImVec2 bmin{scene_view_position.x + 10.0f, bottom_left_hud_y - box_h};
            const ImVec2 bmax{bmin.x + pad.x * 2.0f + tsz.x, bottom_left_hud_y};
            draw_list->AddRectFilled(bmin, bmax, IM_COL32(22, 24, 28, 215), 5.0f);
            draw_list->AddRect(bmin, bmax, pcol, 5.0f, 0, 1.5f);
            draw_list->AddText({bmin.x + pad.x, bmin.y + pad.y}, IM_COL32(242, 245, 248, 255), ptext.c_str());
            bottom_left_hud_y = bmin.y - 6.0f;
        }
    }
    if (drag_force_active_) {
        Link3D* dragged_force_link = ResolveLiveSceneNode<Link3D>(scene_root, dragged_force_link_id_);
        if (dragged_force_link == nullptr || !IsSceneRuntimePlaying()) {
            ClearRuntimeExternalForce();
            dragged_force_link_id_ = ObjectID{};
            drag_force_joint_id_ = ObjectID{};
            drag_force_active_ = false;
            drag_force_point_locked_ = false;
        } else {
            ImVec2 start;
            ImVec2 end;
            const Vector3 force_start =
                    dragged_force_link->GetGlobalTransform() * drag_force_local_point_;
            if (ProjectWorldPoint(camera_3d, scene_view_position, scene_view_size, force_start, start) &&
                ProjectWorldPoint(camera_3d, scene_view_position, scene_view_size,
                                  drag_force_target_point_, end)) {
                auto* draw_list = ImGui::GetWindowDrawList();
                const ImU32 color = IM_COL32(255, 196, 64, 255);
                draw_list->AddCircleFilled(start, 5.0f, color, 16);
                draw_list->AddLine(start, end, color, 3.0f);
                const ImVec2 direction{end.x - start.x, end.y - start.y};
                const float length = std::sqrt(direction.x * direction.x + direction.y * direction.y);
                if (length > 1.0f) {
                    const ImVec2 unit{direction.x / length, direction.y / length};
                    const ImVec2 normal{-unit.y, unit.x};
                    const ImVec2 tip = end;
                    draw_list->AddTriangleFilled(tip,
                                                 {tip.x - unit.x * 12.0f + normal.x * 5.0f,
                                                  tip.y - unit.y * 12.0f + normal.y * 5.0f},
                                                 {tip.x - unit.x * 12.0f - normal.x * 5.0f,
                                                  tip.y - unit.y * 12.0f - normal.y * 5.0f},
                                                 color);
                }
            }
        }
    }

    // Render 2D mount socket indicators and drop placement HUD while dragging a .jscn over the viewport.
    if (has_viewport_drop_preview) {
        auto* draw_list = ImGui::GetWindowDrawList();
        for (const SceneMountCandidate& cand : viewport_drop_preview.mount_candidates) {
            ImVec2 screen{};
            if (!ProjectWorldPoint(camera_3d, scene_view_position, scene_view_size, cand.world_position, screen)) {
                continue;
            }
            const bool is_active = viewport_drop_preview.snapped_to_mount_joint &&
                                   viewport_drop_preview.validation.target_parent_id == cand.joint_id;
            ImU32 ring_col = IM_COL32(64, 215, 240, 210);
            if (is_active) {
                ring_col = viewport_drop_preview.validation.valid
                        ? IM_COL32(48, 232, 138, 255)
                        : IM_COL32(245, 72, 72, 255);
            } else if (cand.occupied_by_mounted_robot || cand.motion_locked) {
                ring_col = IM_COL32(245, 168, 52, 190);
            }
            const float radius = is_active ? 14.0f : 10.0f;
            draw_list->AddCircle(screen, radius, ring_col, 24, is_active ? 2.5f : 1.5f);
            draw_list->AddCircleFilled(screen, is_active ? 4.0f : 2.5f, ring_col, 12);
        }

        const ImU32 border_col = viewport_drop_preview.validation.valid
                ? IM_COL32(48, 224, 148, 220)
                : IM_COL32(245, 76, 76, 230);
        draw_list->AddRect(min_bound, max_bound, border_col, 0.0f, 0, 2.0f);

        std::string hud_text;
        if (viewport_drop_preview.validation.valid) {
            if (viewport_drop_preview.snapped_to_mount_joint) {
                hud_text = viewport_drop_preview.validation.summary;
            } else {
                const Vector3& p = viewport_drop_preview.placement_point;
                hud_text = fmt::format("Place '{}' at ({:.2f}, {:.2f}, {:.2f})",
                                       viewport_drop_preview.asset.file_name,
                                       static_cast<double>(p.x()),
                                       static_cast<double>(p.y()),
                                       static_cast<double>(p.z()));
            }
        } else {
            hud_text = viewport_drop_preview.validation.reason.empty()
                    ? "Invalid drop target"
                    : viewport_drop_preview.validation.reason;
        }
        const ImVec2 mouse = ImGui::GetMousePos();
        const ImVec2 tsz = ImGui::CalcTextSize(hud_text.c_str());
        const ImVec2 pad{9.0f, 5.0f};
        float pill_x = std::clamp(mouse.x + 16.0f,
                                  min_bound.x + 8.0f,
                                  std::max(min_bound.x + 8.0f, max_bound.x - tsz.x - pad.x * 2.0f - 8.0f));
        float pill_y = std::clamp(mouse.y - tsz.y - pad.y * 2.0f - 12.0f,
                                  min_bound.y + 8.0f,
                                  std::max(min_bound.y + 8.0f, max_bound.y - tsz.y - pad.y * 2.0f - 8.0f));
        const ImVec2 pmin{pill_x, pill_y};
        const ImVec2 pmax{pill_x + tsz.x + pad.x * 2.0f, pill_y + tsz.y + pad.y * 2.0f};
        draw_list->AddRectFilled(pmin, pmax, IM_COL32(20, 23, 28, 230), 5.0f);
        draw_list->AddRect(pmin, pmax, border_col, 5.0f, 0, 1.5f);
        draw_list->AddText({pmin.x + pad.x, pmin.y + pad.y}, IM_COL32(242, 246, 250, 255), hud_text.c_str());
    }

    // Draw transient non-blocking authoring status notice (auto-fades after 6 s),
    // anchored cleanly below the viewport toolbar and clear of the top-right ViewCube,
    // wrapping cleanly across lines when the message exceeds the available horizontal band.
    if (const auto& notice = editor->GetAuthoringStatusNotice(); notice.active) {
        const double elapsed_s = std::chrono::duration<double>(
                std::chrono::steady_clock::now() - notice.timestamp).count();
        if (elapsed_s > 6.0) {
            editor->ClearAuthoringStatusNotice();
        } else {
            auto* draw_list = ImGui::GetWindowDrawList();
            ImFont* font = ImGui::GetFont();
            const float font_size = ImGui::GetFontSize();
            const ImVec2 pad{10.0f, 6.0f};
            const float view_cube_reserved_w = 136.0f;
            float toast_x = toolbar_position.x;
            float toast_y = toolbar_max.y + 8.0f;
            float max_w = (max_bound.x - view_cube_reserved_w) - toast_x;
            if (max_w < 180.0f) {
                toast_y = std::max(toast_y, min_bound.y + 184.0f);
                max_w = std::max(120.0f, (max_bound.x - 10.0f) - toast_x);
            }
            const float wrap_w = std::max(80.0f, max_w - pad.x * 2.0f);
            const ImVec2 tsz = font->CalcTextSizeA(
                    font_size, FLT_MAX, wrap_w, notice.message.c_str());
            const float box_w = std::min(tsz.x + pad.x * 2.0f, max_w);
            const float box_h = tsz.y + pad.y * 2.0f;
            const ImVec2 bmin{toast_x, toast_y};
            const ImVec2 bmax{toast_x + box_w, toast_y + box_h};
            const ImU32 accent = notice.is_error ? IM_COL32(245, 76, 76, 240)
                                                 : IM_COL32(56, 212, 146, 230);
            draw_list->AddRectFilled(bmin, bmax, IM_COL32(22, 24, 29, 228), 5.0f);
            draw_list->AddRect(bmin, bmax, accent, 5.0f, 0, 1.5f);
            draw_list->AddText(font,
                               font_size,
                               {bmin.x + pad.x, bmin.y + pad.y},
                               IM_COL32(242, 246, 250, 255),
                               notice.message.c_str(),
                               nullptr,
                               wrap_w);
        }
    }

    RefreshAssemblyReport(editor->GetEditedSceneRoot(), editor->GetSceneChangeVersion(), false);

    ToolBar(toolbar_position);
    ImGui::SetCursorScreenPos({scene_view_position.x, scene_view_position.y + scene_view_size.y});
    ImGui::Dummy({1.0f, 1.0f});

}

void SceneView3DPanel::CollectPlanningAndExecutionOverlays(
        const Editor* editor,
        std::vector<VisualMeshRenderItem>* out_overlay_meshes,
        DebugPrimitivesData* out_debug_primitives) {
    if (out_overlay_meshes != nullptr) {
        out_overlay_meshes->clear();
    }
    if (out_debug_primitives != nullptr) {
        out_debug_primitives->lines.clear();
        out_debug_primitives->spheres.clear();
    }
    if (editor == nullptr) {
        return;
    }

    const auto* exec_session = editor->GetTrajectoryExecutionSession();
    const auto* planning_session = editor->GetMotionPlanningSession();
    const auto* ik_session = editor->GetIKGhostSession();
    const bool play_active = editor->IsPlayActiveOrResetPending();

    if (exec_session != nullptr && exec_session->IsActive()) {
        if (exec_session->IsRestartPending()) {
            return;
        }
        const TrajectoryExecutionConfig& ecfg = exec_session->GetActiveConfig();
        const TrajectoryExecutionState estate = exec_session->GetState();
        const bool fault_or_abort = (estate == TrajectoryExecutionState::Aborted ||
                                     estate == TrajectoryExecutionState::Faulted);

        if (ecfg.show_reference_ghost && out_overlay_meshes != nullptr) {
            const Color tint = fault_or_abort ? Color(0.98f, 0.58f, 0.16f, 0.32f)
                                              : Color(0.18f, 0.84f, 0.98f, 0.30f);
            const Color emissive = fault_or_abort ? Color(0.32f, 0.14f, 0.04f, 1.0f)
                                                  : Color(0.05f, 0.28f, 0.38f, 1.0f);
            *out_overlay_meshes = exec_session->BuildReferenceGhostOverlayMeshes(
                    planning_session, tint, emissive);
        }

        if (out_debug_primitives != nullptr) {
            if (ecfg.show_reference_ee_path) {
                const auto& ref_pts = exec_session->GetReferenceEndEffectorPathPoints();
                if (ref_pts.size() >= 2) {
                    const Color ref_color(0.16f, 0.86f, 0.96f, 0.82f);
                    for (std::size_t i = 0; i + 1 < ref_pts.size(); ++i) {
                        out_debug_primitives->lines.push_back(DebugLineSegment{
                                ref_pts[i], ref_pts[i + 1], ref_color, 2.5f});
                    }
                }
            }
            if (ecfg.show_actual_ee_trail) {
                const auto& actual_pts = exec_session->GetActualEndEffectorPathPoints();
                const Color actual_color = fault_or_abort
                        ? Color(0.98f, 0.34f, 0.22f, 0.98f)
                        : Color(0.22f, 0.96f, 0.46f, 0.98f);
                if (actual_pts.size() >= 2) {
                    for (std::size_t i = 0; i + 1 < actual_pts.size(); ++i) {
                        out_debug_primitives->lines.push_back(DebugLineSegment{
                                actual_pts[i], actual_pts[i + 1], actual_color, 3.5f});
                    }
                }
                if (!actual_pts.empty()) {
                    const Vector3& tip = actual_pts.back();
                    const RealType r = 0.012;
                    out_debug_primitives->lines.push_back(DebugLineSegment{
                            tip - Vector3::UnitX() * r, tip + Vector3::UnitX() * r, actual_color, 2.5f});
                    out_debug_primitives->lines.push_back(DebugLineSegment{
                            tip - Vector3::UnitY() * r, tip + Vector3::UnitY() * r, actual_color, 2.5f});
                    out_debug_primitives->lines.push_back(DebugLineSegment{
                            tip - Vector3::UnitZ() * r, tip + Vector3::UnitZ() * r, actual_color, 2.5f});
                }
            }
        }
        return;
    }

    if (play_active) {
        return;
    }

    const bool show_plan_preview = (planning_session != nullptr && planning_session->IsPreviewActive());
    if (out_overlay_meshes != nullptr) {
        if (show_plan_preview) {
            *out_overlay_meshes = planning_session->GetPreviewOverlayMeshes();
        } else if (ik_session != nullptr && ik_session->IsEnabled()) {
            *out_overlay_meshes = ik_session->GetOverlayMeshes();
        }
    }

    if (planning_session != nullptr && out_debug_primitives != nullptr) {
        const MotionPlanningConfig& pcfg = planning_session->GetConfig();
        const TrajectoryDebugOverlayData& dbg = planning_session->GetDebugOverlayData();
        if (pcfg.show_ee_path && dbg.valid && dbg.ee_path_points.size() >= 2) {
            const Color path_color = dbg.is_stale
                    ? Color(0.98f, 0.56f, 0.10f, 0.92f)
                    : Color(0.16f, 0.88f, 0.96f, 0.95f);
            for (std::size_t i = 0; i + 1 < dbg.ee_path_points.size(); ++i) {
                out_debug_primitives->lines.push_back(DebugLineSegment{
                        dbg.ee_path_points[i], dbg.ee_path_points[i + 1], path_color, 3.0f});
            }
        }
        auto append_witness_marker = [&](const Vector3& wa, const Vector3& wb, const Color& col) {
            out_debug_primitives->lines.push_back(DebugLineSegment{wa, wb, col, 3.0f});
            const RealType r = 0.015;
            for (const Vector3& pt : {wa, wb}) {
                out_debug_primitives->lines.push_back(DebugLineSegment{pt - Vector3::UnitX() * r, pt + Vector3::UnitX() * r, col, 2.0f});
                out_debug_primitives->lines.push_back(DebugLineSegment{pt - Vector3::UnitY() * r, pt + Vector3::UnitY() * r, col, 2.0f});
                out_debug_primitives->lines.push_back(DebugLineSegment{pt - Vector3::UnitZ() * r, pt + Vector3::UnitZ() * r, col, 2.0f});
            }
        };
        if (pcfg.show_collision_witnesses) {
            if (dbg.valid && dbg.has_witness_points) {
                const Color wcol = (dbg.sampled_mesh_intersection || dbg.sampled_margin_violation)
                        ? Color(0.98f, 0.24f, 0.20f, 0.98f)
                        : Color(1.0f, 0.84f, 0.16f, 0.95f);
                append_witness_marker(dbg.witness_a, dbg.witness_b, wcol);
            }
            if (planning_session->IsPreviewActive()) {
                const CurrentTimeClearanceData& cur_clr = planning_session->GetCurrentTimeClearance();
                if (cur_clr.valid && cur_clr.has_witness_points) {
                    const Color ccol = (cur_clr.mesh_intersection || cur_clr.margin_violation)
                            ? Color(1.0f, 0.18f, 0.42f, 0.98f)
                            : Color(0.86f, 0.42f, 1.0f, 0.95f);
                    append_witness_marker(cur_clr.witness_a, cur_clr.witness_b, ccol);
                }
            }
            if (ik_session != nullptr && ik_session->IsEnabled()) {
                const IKGhostDiagnostics ik_diag = ik_session->GetDiagnostics();
                if (ik_diag.has_witness) {
                    append_witness_marker(ik_diag.witness_a, ik_diag.witness_b, Color(1.0f, 0.32f, 0.14f, 0.98f));
                }
            }
        }
        if (pcfg.show_link_spheres) {
            const Color scol(0.32f, 0.78f, 1.0f, 0.50f);
            for (const LinkSphereOverlay& sp : planning_session->CollectCurrentLinkSpheres()) {
                out_debug_primitives->spheres.push_back(DebugSphereWireframe{
                        sp.center, static_cast<RealType>(sp.radius), scol, 1.25f});
            }
        }
    }
}

bool SceneView3DPanel::BuildTrajectoryExecutionHudBadge(
        const TrajectoryExecutionSession* exec_session,
        std::string* out_text,
        ImU32* out_color) {
    if (exec_session == nullptr || !exec_session->IsActive()) {
        return false;
    }
    const TrajectoryExecutionDiagnostics diag = exec_session->GetDiagnostics();
    const TrajectoryExecutionStats& stats = diag.stats;
    ImU32 col = IM_COL32(60, 195, 245, 255);
    std::string text;
    switch (diag.state) {
        case TrajectoryExecutionState::Initializing:
            col = IM_COL32(82, 184, 250, 255);
            text = diag.restart_pending
                           ? "MuJoCo Tracking: Restarting (waiting for worker)..."
                           : "MuJoCo Tracking: Initializing...";
            break;
        case TrajectoryExecutionState::Executing:
            col = IM_COL32(52, 224, 112, 255);
            text = fmt::format("MuJoCo Tracking: Executing  t={:.2f}/{:.2f}s  peak err {:.1f} mm",
                               stats.current_time_s,
                               stats.trajectory_duration_s,
                               stats.peak_ee_error_m * 1000.0);
            break;
        case TrajectoryExecutionState::HoldingGoal:
            col = IM_COL32(72, 235, 174, 255);
            text = stats.settling_window_completed
                           ? fmt::format("MuJoCo Tracking: Goal Settled  EE {:.1f} mm / joint {:.3f} rad",
                                         stats.settling_ee_error_m * 1000.0,
                                         stats.settling_joint_error_rad)
                           : fmt::format("MuJoCo Tracking: Holding Goal  t={:.2f}s", stats.current_time_s);
            break;
        case TrajectoryExecutionState::Aborted:
            col = IM_COL32(250, 148, 32, 255);
            text = fmt::format("MuJoCo Tracking: ABORTED @ t={:.2f}s  {}",
                               stats.abort_time_s,
                               diag.status_message.empty() ? "Safety guard triggered" : diag.status_message);
            break;
        case TrajectoryExecutionState::Faulted:
            col = IM_COL32(242, 68, 68, 255);
            text = fmt::format("MuJoCo Tracking: FAULTED  {}",
                               diag.status_message.empty() ? "Execution interrupted" : diag.status_message);
            break;
        case TrajectoryExecutionState::Idle:
        default:
            return false;
    }
    if (out_text != nullptr) {
        *out_text = std::move(text);
    }
    if (out_color != nullptr) {
        *out_color = col;
    }
    return true;
}

void SceneView3DPanel::RefreshAssemblyReport(const Node* scene_root,
                                             std::uint64_t scene_change_version,
                                             bool force) {
    const ObjectID root_id = scene_root != nullptr ? scene_root->GetInstanceId() : ObjectID{};
    if (!force &&
        cached_assembly_report_root_id_ == root_id &&
        cached_assembly_report_version_ == scene_change_version) {
        return;
    }
    cached_assembly_report_root_id_ = root_id;
    cached_assembly_report_version_ = scene_change_version;
    cached_assembly_report_ = SceneAuthoring::ValidateSceneAssembly(scene_root);
}

void SceneView3DPanel::ClearInteractionState() {
    cached_assembly_report_version_ = std::numeric_limits<std::uint64_t>::max();
    cached_assembly_report_root_id_ = ObjectID{};
    cached_assembly_report_ = {};
    hovered_node_id_ = ObjectID{};
    motion_target_joint_id_ = ObjectID{};
    pressed_joint_id_ = ObjectID{};
    dragged_joint_id_ = ObjectID{};
    if (drag_force_active_) {
        ClearRuntimeExternalForce();
    }
    dragged_force_link_id_ = ObjectID{};
    drag_force_joint_id_ = ObjectID{};
    drag_force_active_ = false;
    drag_force_point_locked_ = false;
    drag_force_point_ = Vector3::Zero();
    drag_force_local_point_ = Vector3::Zero();
    drag_force_target_point_ = Vector3::Zero();
    drag_force_vector_ = Vector3::Zero();
    drag_force_world_axis_ = Vector3::UnitX();
    drag_force_scale_ = 1.0;
    drag_force_axis_valid_ = false;
    drag_joint_screen_center_valid_ = false;
    drag_joint_screen_axis_valid_ = false;
    drag_last_angle_valid_ = false;
    drag_joint_rotation_sign_ = 1.0f;
    pending_ctrl_click_active_ = false;
    pending_ctrl_click_runtime_ = false;
    pending_ctrl_click_hovered_id_ = ObjectID{};
    if (joint_drag_tx_.IsTransactionActive() || joint_drag_tx_.IsGestureCancelled()) {
        auto* editor = Editor::GetInstanceOrNull();
        auto* context = editor != nullptr ? editor->GetEngineContext() : nullptr;
        if (context != nullptr && !context->IsScenePlayActive()) {
            joint_drag_tx_.CommitAndReset(context);
        } else {
            joint_drag_tx_.Abandon();
        }
    }
    if (auto* node3d_editor = Node3DEditor::GetInstanceOrNull()) {
        node3d_editor->SetBlockCameraInput(false);
    }
}

void SceneView3DPanel::ProcessViewportInput(Node* scene_root,
                                            const ImVec2& viewport_position,
                                            const ImVec2& viewport_size,
                                            bool mouse_inside_rect,
                                            bool viewport_input_blocked) {
    auto* node3d_editor = Node3DEditor::GetInstance();
    auto* editor = Editor::GetInstance();
    const bool gizmo_captures_mouse = ImGuizmo::IsUsing() || ImGuizmo::IsOver();
    const bool play_session_active = editor != nullptr && editor->IsPlayActiveOrResetPending();
    const bool runtime_playing = IsSceneRuntimePlaying();
    const ImGuiIO& io = ImGui::GetIO();
    const bool left_down = ImGui::IsMouseDown(ImGuiMouseButton_Left);
    const bool toggle_mod = (io.KeyCtrl || io.KeySuper) && !io.KeyAlt && !io.KeyShift;
    const bool camera_modifier_down = io.KeyShift || io.KeyAlt;
    const bool runtime_zooming =
            runtime_playing && std::abs(io.MouseWheel) > CMP_EPSILON;
    const bool should_pick =
            scene_root != nullptr &&
            mouse_inside_rect &&
            !gizmo_captures_mouse &&
            (!runtime_playing ||
             runtime_zooming ||
             (ImGui::IsMouseClicked(ImGuiMouseButton_Left) && !camera_modifier_down && !viewport_input_blocked));
    Node* hovered = nullptr;
    if (!scene_root || !mouse_inside_rect || gizmo_captures_mouse) {
        hovered_node_id_ = ObjectID{};
        motion_target_joint_id_ = ObjectID{};
        node3d_editor->SetViewportZoomPivot(Vector3::Zero(), false);
    } else if (should_pick) {
        Vector3 hit_point = Vector3::Zero();
        Joint3D* prev_motion_joint = play_session_active
                ? nullptr
                : ResolveLiveSceneNode<Joint3D>(scene_root, motion_target_joint_id_);
        const JointHandleDisplayMode effective_joint_mode =
                play_session_active ? JointHandleDisplayMode::Hidden : joint_handle_display_mode_;
        hovered = viewport_renderer_->PickNode(scene_root, node3d_editor->GetCamera3D(),
                                                     viewport_position, viewport_size, ImGui::GetMousePos(),
                                                     &hit_point, runtime_playing, runtime_playing,
                                                     effective_joint_mode, prev_motion_joint);
        hovered_node_id_ = hovered ? hovered->GetInstanceId() : ObjectID{};
        node3d_editor->SetViewportZoomPivot(hit_point, hovered != nullptr);
        if (hovered != nullptr && !drag_force_point_locked_) {
            drag_force_point_ = hit_point;
        }
    } else if (runtime_playing) {
        hovered = ResolveHoveredNode(scene_root, hovered_node_id_);
        if (hovered == nullptr) {
            hovered_node_id_ = ObjectID{};
        }
        motion_target_joint_id_ = ObjectID{};
    }

    auto* motion_joint = play_session_active ? nullptr : FindMotionJointForViewportTarget(hovered);
    motion_target_joint_id_ = motion_joint != nullptr ? motion_joint->GetInstanceId() : ObjectID{};

    auto ctrl_click_exceeded_drag = [&]() -> bool {
        if (node3d_editor != nullptr &&
            (node3d_editor->IsCtrlOrbitEngaged() ||
             node3d_editor->GetCtrlOrbitEngagementSeq() != pending_ctrl_click_orbit_seq_)) {
            return true;
        }
        const float drag_threshold = std::max(io.MouseDragThreshold, 1.0f);
        const float threshold_sqr = drag_threshold * drag_threshold;
        const ImVec2 mouse_pos = ImGui::GetMousePos();
        const float dx = mouse_pos.x - pending_ctrl_click_pos_.x;
        const float dy = mouse_pos.y - pending_ctrl_click_pos_.y;
        const float dist_sqr = dx * dx + dy * dy;
        const float max_drag_sqr = io.MouseDragMaxDistanceSqr[ImGuiMouseButton_Left];
        return dist_sqr >= threshold_sqr || max_drag_sqr >= threshold_sqr;
    };

    if (!left_down || viewport_input_blocked) {
        if (pending_ctrl_click_active_) {
            const bool should_commit_ctrl_click =
                    !left_down &&
                    !viewport_input_blocked &&
                    !gizmo_captures_mouse &&
                    runtime_playing == pending_ctrl_click_runtime_ &&
                    !ctrl_click_exceeded_drag();
            const ObjectID clicked_id = pending_ctrl_click_hovered_id_;
            pending_ctrl_click_active_ = false;
            pending_ctrl_click_runtime_ = false;
            pending_ctrl_click_hovered_id_ = ObjectID{};
            if (should_commit_ctrl_click && clicked_id.IsValid()) {
                if (Node* picked = ResolveHoveredNode(scene_root, clicked_id); picked != nullptr) {
                    Node* target = runtime_playing
                            ? picked
                            : Editor::ResolveViewportToggleSelection(
                                      picked,
                                      editor->GetSelectedNodes(),
                                      editor->GetSelected(),
                                      scene_root);
                    editor->ToggleSelection(target);
                }
            }
        }
        if (joint_drag_tx_.IsTransactionActive() || joint_drag_tx_.IsGestureCancelled()) {
            auto* context = editor != nullptr ? editor->GetEngineContext() : nullptr;
            if (context != nullptr && !context->IsScenePlayActive()) {
                joint_drag_tx_.CommitAndReset(context);
            } else {
                joint_drag_tx_.Abandon();
            }
        }
        pressed_joint_id_ = ObjectID{};
        dragged_joint_id_ = ObjectID{};
        if (drag_force_active_) {
            ClearRuntimeExternalForce();
        }
        dragged_force_link_id_ = ObjectID{};
        drag_force_active_ = false;
        drag_force_point_locked_ = false;
        drag_force_joint_id_ = ObjectID{};
        drag_force_point_ = Vector3::Zero();
        drag_force_local_point_ = Vector3::Zero();
        drag_force_target_point_ = Vector3::Zero();
        drag_force_vector_ = Vector3::Zero();
        drag_force_world_axis_ = Vector3::UnitX();
        drag_force_scale_ = 1.0;
        drag_force_axis_valid_ = false;
        drag_joint_screen_center_valid_ = false;
        drag_joint_screen_axis_valid_ = false;
        drag_last_angle_valid_ = false;
        drag_joint_rotation_sign_ = 1.0f;
        node3d_editor->SetBlockCameraInput(false);
        return;
    }

    if (mouse_inside_rect && ImGui::IsMouseClicked(ImGuiMouseButton_Left) &&
        !camera_modifier_down && !gizmo_captures_mouse) {
        if (toggle_mod) {
            const bool orbit_already_engaged =
                    node3d_editor != nullptr && node3d_editor->IsCtrlOrbitEngaged();
            pending_ctrl_click_active_ = (hovered != nullptr) && !orbit_already_engaged;
            pending_ctrl_click_runtime_ = runtime_playing;
            pending_ctrl_click_hovered_id_ = hovered ? hovered->GetInstanceId() : ObjectID{};
            pending_ctrl_click_pos_ = ImGui::GetMousePos();
            pending_ctrl_click_orbit_seq_ = node3d_editor != nullptr
                    ? node3d_editor->GetCtrlOrbitEngagementSeq()
                    : 0;
        } else {
            pending_ctrl_click_active_ = false;
            pending_ctrl_click_runtime_ = false;
            pending_ctrl_click_hovered_id_ = ObjectID{};
            if (hovered) {
                Node* target = runtime_playing
                        ? hovered
                        : Editor::ResolveViewportPickSelection(
                                  hovered,
                                  editor->GetSelected(),
                                  scene_root);
                editor->SetSelected(target);
            } else {
                editor->SetSelected(nullptr);
            }
        }

        if (!toggle_mod && motion_joint) {
            pressed_joint_id_ = motion_joint->GetInstanceId();
            dragged_joint_id_ = motion_joint->GetInstanceId();
            drag_last_mouse_ = ImGui::GetIO().MouseClickedPos[ImGuiMouseButton_Left];
            drag_joint_screen_center_valid_ = ProjectWorldPoint(node3d_editor->GetCamera3D(),
                                                                viewport_position,
                                                                viewport_size,
                                                                GetJointInteractionPosition(motion_joint),
                                                                drag_joint_screen_center_);
            drag_joint_screen_axis_valid_ = GetJointScreenAxis(motion_joint, node3d_editor->GetCamera3D(),
                                                               viewport_position, viewport_size,
                                                               drag_joint_screen_axis_);
            drag_joint_rotation_sign_ = GetJointScreenRotationSign(motion_joint, node3d_editor->GetCamera3D());
            drag_last_angle_valid_ = drag_joint_screen_center_valid_;
            if (drag_last_angle_valid_) {
                drag_last_angle_ = AngleAroundScreenPoint(drag_joint_screen_center_, drag_last_mouse_);
            }
        } else if (!toggle_mod && runtime_playing) {
            if (auto* link = FindNearestAncestorLink(hovered);
                link && !editor->GetEngineContext()->HasRuntimePoseTarget(link->GetInstanceId())) {
                dragged_force_link_id_ = link->GetInstanceId();
                Joint3D* force_joint = FindNearestAncestorJoint(link);
                drag_force_local_point_ = LinkLocalPoint(link, drag_force_point_);
                drag_force_target_point_ = drag_force_point_;
                drag_force_scale_ = MouseDepthScale(node3d_editor->GetCamera3D(), drag_force_point_, viewport_size);
                drag_force_axis_valid_ = false;
                if (force_joint != nullptr &&
                    force_joint->GetJointType() == JointType::Prismatic &&
                    force_joint->GetAxis().squaredNorm() > CMP_EPSILON2) {
                    drag_force_joint_id_ = force_joint->GetInstanceId();
                    drag_force_world_axis_ = (force_joint->GetGlobalTransform().linear() *
                                             force_joint->GetAxis().normalized()).normalized();
                    drag_force_axis_valid_ = true;
                } else {
                    drag_force_joint_id_ = ObjectID{};
                    drag_force_world_axis_ = Vector3::UnitX();
                }
                drag_last_mouse_ = ImGui::GetIO().MouseClickedPos[ImGuiMouseButton_Left];
                drag_force_vector_ = Vector3::Zero();
                drag_force_active_ = ApplyRuntimeSpringForce(link,
                                                             drag_force_local_point_,
                                                             drag_force_target_point_,
                                                             drag_force_vector_);
                if (!drag_force_active_) {
                    dragged_force_link_id_ = ObjectID{};
                    drag_force_joint_id_ = ObjectID{};
                }
                drag_force_point_locked_ = drag_force_active_;
            }
        }
    }

    Joint3D* pressed_joint = play_session_active
            ? nullptr
            : ResolveLiveSceneNode<Joint3D>(scene_root, pressed_joint_id_);
    if (pressed_joint == nullptr) {
        pressed_joint_id_ = ObjectID{};
    }
    Joint3D* dragged_joint = play_session_active
            ? nullptr
            : ResolveLiveSceneNode<Joint3D>(scene_root, dragged_joint_id_);
    if (dragged_joint == nullptr) {
        dragged_joint_id_ = ObjectID{};
    }

    const bool can_capture_joint = mouse_inside_rect && IsJointMotionEditable(pressed_joint) &&
                                   !camera_modifier_down && !toggle_mod &&
                                   !gizmo_captures_mouse && !play_session_active;

    if (!dragged_joint && can_capture_joint && ImGui::IsMouseDragging(ImGuiMouseButton_Left, 1.0f)) {
        dragged_joint = pressed_joint;
        dragged_joint_id_ = dragged_joint->GetInstanceId();
        drag_last_mouse_ = ImGui::GetIO().MouseClickedPos[ImGuiMouseButton_Left];
        drag_joint_screen_center_valid_ = ProjectWorldPoint(node3d_editor->GetCamera3D(),
                                                            viewport_position,
                                                            viewport_size,
                                                            GetJointInteractionPosition(dragged_joint),
                                                            drag_joint_screen_center_);
        drag_joint_screen_axis_valid_ = GetJointScreenAxis(dragged_joint, node3d_editor->GetCamera3D(),
                                                           viewport_position, viewport_size,
                                                           drag_joint_screen_axis_);
        drag_joint_rotation_sign_ = GetJointScreenRotationSign(dragged_joint, node3d_editor->GetCamera3D());
        drag_last_angle_valid_ = drag_joint_screen_center_valid_;
        if (drag_last_angle_valid_) {
            drag_last_angle_ = AngleAroundScreenPoint(drag_joint_screen_center_, drag_last_mouse_);
        }
    }

    Link3D* dragged_force_link = runtime_playing
            ? ResolveLiveSceneNode<Link3D>(scene_root, dragged_force_link_id_)
            : nullptr;
    if (drag_force_active_ && dragged_force_link == nullptr) {
        ClearRuntimeExternalForce();
        dragged_force_link_id_ = ObjectID{};
        drag_force_joint_id_ = ObjectID{};
        drag_force_active_ = false;
        drag_force_point_locked_ = false;
    }

    if (dragged_joint) {
        auto* context = editor->GetEngineContext();
        if (ImGui::IsKeyPressed(ImGuiKey_Escape, false) && joint_drag_tx_.IsTransactionActive()) {
            joint_drag_tx_.CancelOnEscape(context);
        }
        if (joint_drag_tx_.IsGestureCancelled()) {
            drag_last_mouse_ = ImGui::GetMousePos();
            node3d_editor->SetBlockCameraInput(true);
            return;
        }
        const ImVec2 mouse_position = ImGui::GetMousePos();
        const ImVec2 mouse_delta{mouse_position.x - drag_last_mouse_.x,
                                 mouse_position.y - drag_last_mouse_.y};
        const JointType joint_type = dragged_joint->GetJointType();
        const RealType old_joint_position = dragged_joint->GetJointPosition();
        if ((joint_type == JointType::Revolute || joint_type == JointType::Continuous) &&
            drag_joint_screen_center_valid_ && drag_last_angle_valid_) {
            const float current_angle = AngleAroundScreenPoint(drag_joint_screen_center_, mouse_position);
            const float delta_angle = WrappedAngleDelta(drag_last_angle_, current_angle);
            if (std::abs(delta_angle) > CMP_EPSILON) {
                const RealType new_joint_position = old_joint_position + drag_joint_rotation_sign_ * delta_angle;
                if (std::abs(new_joint_position - old_joint_position) > CMP_EPSILON) {
                    joint_drag_tx_.ExecuteMutation(
                            context,
                            "Move Joint",
                            std::make_unique<SetNodePropertyCommand>(
                                    dragged_joint->GetInstanceId(),
                                    "joint_position",
                                    Variant(new_joint_position)));
                }
            }
            drag_last_angle_ = current_angle;
        } else if (joint_type == JointType::Prismatic) {
            const float signed_pixels = drag_joint_screen_axis_valid_
                    ? mouse_delta.x * drag_joint_screen_axis_.x + mouse_delta.y * drag_joint_screen_axis_.y
                    : mouse_delta.x - mouse_delta.y;
            if (std::abs(signed_pixels) > CMP_EPSILON) {
                const RealType new_joint_position = old_joint_position + signed_pixels * 0.005f;
                if (std::abs(new_joint_position - old_joint_position) > CMP_EPSILON) {
                    joint_drag_tx_.ExecuteMutation(
                            context,
                            "Move Joint",
                            std::make_unique<SetNodePropertyCommand>(
                                    dragged_joint->GetInstanceId(),
                                    "joint_position",
                                    Variant(new_joint_position)));
                }
            }
        }
        drag_last_mouse_ = mouse_position;
    } else if (drag_force_active_ && dragged_force_link != nullptr) {
        const ImVec2 mouse_position = ImGui::GetMousePos();
        const ImVec2 mouse_delta{mouse_position.x - drag_last_mouse_.x,
                                 mouse_position.y - drag_last_mouse_.y};
        const Vector3 world_delta = CameraPlaneDeltaToWorld(node3d_editor->GetCamera3D(),
                                                            mouse_delta,
                                                            drag_force_scale_);
        if (drag_force_axis_valid_) {
            drag_force_target_point_ += drag_force_world_axis_ * world_delta.dot(drag_force_world_axis_);
        } else {
            drag_force_target_point_ += world_delta;
        }
        drag_force_point_ = dragged_force_link->GetGlobalTransform() * drag_force_local_point_;
        drag_force_vector_ = drag_force_target_point_ - drag_force_point_;
        drag_force_active_ = ApplyRuntimeSpringForce(dragged_force_link,
                                                     drag_force_local_point_,
                                                     drag_force_target_point_,
                                                     drag_force_axis_valid_ ? drag_force_world_axis_ : Vector3::Zero());
        if (!drag_force_active_) {
            dragged_force_link_id_ = ObjectID{};
            drag_force_joint_id_ = ObjectID{};
        }
        drag_force_point_locked_ = drag_force_active_;
        drag_last_mouse_ = mouse_position;
    }

    if (pending_ctrl_click_active_ &&
        (camera_modifier_down || gizmo_captures_mouse ||
         runtime_playing != pending_ctrl_click_runtime_ ||
         ctrl_click_exceeded_drag())) {
        pending_ctrl_click_active_ = false;
        pending_ctrl_click_runtime_ = false;
        pending_ctrl_click_hovered_id_ = ObjectID{};
    }

    node3d_editor->SetBlockCameraInput(
            can_capture_joint || dragged_joint != nullptr || drag_force_active_);
}

void DrawJointMotionHint(Joint3D* joint,
                         const Camera3D* camera,
                         const ImVec2& viewport_position,
                         const ImVec2& viewport_size,
                         ImDrawList* draw_list,
                         bool dragging) {
    if (!joint || !camera || !draw_list) {
        return;
    }

    ImVec2 joint_screen;
    if (!ProjectWorldPoint(camera, viewport_position, viewport_size,
                           GetJointInteractionPosition(joint), joint_screen)) {
        return;
    }

    const JointType joint_type = joint->GetJointType();
    std::vector<std::string> lines;
    if (joint_type == JointType::Revolute || joint_type == JointType::Continuous) {
        lines.emplace_back(fmt::format("{}  {:.1f} {}", JointTypeName(joint_type),
                                       DisplayJointPosition(joint_type, joint->GetJointPosition()),
                                       JointPositionUnit(joint_type)));
    } else if (joint_type == JointType::Prismatic) {
        lines.emplace_back(fmt::format("{}  {:.3f} {}", JointTypeName(joint_type),
                                       DisplayJointPosition(joint_type, joint->GetJointPosition()),
                                       JointPositionUnit(joint_type)));
    } else {
        lines.emplace_back(JointTypeName(joint_type));
    }

    const bool has_limits = joint->HasJointPositionLimits();
    const bool at_lower_limit = IsJointAtLowerLimit(joint);
    const bool at_upper_limit = IsJointAtUpperLimit(joint);
    if (has_limits) {
        if (joint_type == JointType::Revolute) {
            lines.emplace_back(fmt::format("limit  {:.1f} .. {:.1f} deg",
                                           DisplayJointPosition(joint_type, joint->GetLowerLimit()),
                                           DisplayJointPosition(joint_type, joint->GetUpperLimit())));
        } else {
            lines.emplace_back(fmt::format("limit  {:.3f} .. {:.3f} m",
                                           DisplayJointPosition(joint_type, joint->GetLowerLimit()),
                                           DisplayJointPosition(joint_type, joint->GetUpperLimit())));
        }

        if (at_lower_limit) {
            lines.emplace_back("lower limit");
        } else if (at_upper_limit) {
            lines.emplace_back("upper limit");
        }
    }

    ImVec2 text_size{0.0f, 0.0f};
    const float line_gap = 2.0f;
    for (const auto& line : lines) {
        const ImVec2 line_size = ImGui::CalcTextSize(line.c_str());
        text_size.x = std::max(text_size.x, line_size.x);
        text_size.y += line_size.y;
    }
    if (lines.size() > 1) {
        text_size.y += line_gap * static_cast<float>(lines.size() - 1);
    }

    const ImVec2 padding{8.0f, 5.0f};
    const float limit_bar_height = has_limits ? 4.0f : 0.0f;
    ImVec2 box_min{joint_screen.x + 14.0f, joint_screen.y - text_size.y - 18.0f};
    ImVec2 box_max{box_min.x + text_size.x + padding.x * 2.0f,
                   box_min.y + text_size.y + padding.y * 2.0f + limit_bar_height};
    const ImVec2 viewport_min = viewport_position;
    const ImVec2 viewport_max{viewport_position.x + viewport_size.x, viewport_position.y + viewport_size.y};
    if (box_max.x > viewport_max.x - 4.0f) {
        const float shift = box_max.x - (viewport_max.x - 4.0f);
        box_min.x -= shift;
        box_max.x -= shift;
    }
    if (box_min.y < viewport_min.y + 4.0f) {
        const float shift = (viewport_min.y + 4.0f) - box_min.y;
        box_min.y += shift;
        box_max.y += shift;
    }

    const ImU32 box_fill = dragging ? IM_COL32(36, 96, 142, 235)
                                    : IM_COL32(28, 28, 28, 220);
    const ImU32 border_color = (at_lower_limit || at_upper_limit)
            ? IM_COL32(255, 172, 64, 255)
            : (dragging ? IM_COL32(120, 205, 255, 255) : IM_COL32(96, 184, 255, 220));
    draw_list->AddRectFilled(box_min, box_max,
                             box_fill,
                             4.0f);
    draw_list->AddRect(box_min, box_max, border_color, 4.0f);

    float text_y = box_min.y + padding.y;
    for (const auto& line : lines) {
        draw_list->AddText({box_min.x + padding.x, text_y},
                           IM_COL32(245, 245, 245, 255),
                           line.c_str());
        text_y += ImGui::CalcTextSize(line.c_str()).y + line_gap;
    }

    if (has_limits) {
        const float bar_min_x = box_min.x + padding.x;
        const float bar_max_x = box_max.x - padding.x;
        const float bar_y = box_max.y - padding.y - limit_bar_height;
        draw_list->AddRectFilled({bar_min_x, bar_y}, {bar_max_x, bar_y + limit_bar_height},
                                 IM_COL32(70, 70, 70, 255), 2.0f);
        const float t = static_cast<float>((joint->GetJointPosition() - joint->GetLowerLimit()) /
                                           (joint->GetUpperLimit() - joint->GetLowerLimit()));
        const float marker_x = bar_min_x + std::clamp(t, 0.0f, 1.0f) * (bar_max_x - bar_min_x);
        draw_list->AddRectFilled({bar_min_x, bar_y}, {marker_x, bar_y + limit_bar_height},
                                 border_color, 2.0f);
    }
}

void SceneView3DPanel::Resize(uint32_t width, uint32_t height) {
    bool resize = false;
    ERR_FAIL_COND_MSG(width == 0 || height == 0, "Scene3D View Dimensions 0");

    if(width_ != width || height_ != height) {
        resize   = true;
        width_  = width;
        height_ = height;
    }

    if(resize) {
        RS::GetInstance()->ViewportSetSize(view_port_, width_, height_);
    }
}

void SceneView3DPanel::ToolBar()
{
    ToolBar(ImGui::GetCursorScreenPos());
}

ImVec2 SceneView3DPanel::GetToolBarSize(const ImVec2& screen_position) const {
    const float base_font_size = ImGui::GetFontSize();
    const float button_extent = std::max(28.0f, base_font_size * 1.30f);
    const float spacing = 3.0f;
    const float separator_width = 10.0f;
    const float pad_x = 6.0f;
    const float pad_y = 4.0f;
    const float content_right = ImGui::GetWindowPos().x + ImGui::GetWindowContentRegionMax().x - 8.0f;
    // Reserve the top-right ViewCube band (128px + 8px margin) so narrow viewports (e.g. Scripting)
    // wrap toolbar icons cleanly to the left of the orientation cube instead of colliding with it.
    const float view_cube_reserved_w =
            (ImGui::GetWindowWidth() >= 300.0f) ? 136.0f : 0.0f;
    const float min_row_width = button_extent * 3.0f + spacing * 2.0f + pad_x * 2.0f;
    const float right_limit = std::max(screen_position.x + min_row_width,
                                       content_right - view_cube_reserved_w);
    const float inner_start_x = screen_position.x + pad_x;
    const float inner_right_limit = std::max(inner_start_x + button_extent, right_limit - pad_x);

    // 5 functional groups wrapped atomically so groups never split mid-group and rows never end
    // with an orphaned trailing separator (S2.4.7e e4):
    //   Group 0: Select (1)
    //   Group 1: Transform (5: translate, rotate, scale, universal, bounds)
    //   Group 2: Precision (2: snap, gizmo_space)
    //   Group 3: Robotics (4: assembly, motion, ik_goal, joint_handles)
    //   Group 4: View & QA (3: renderer, assembly_diagnostics, maximize_viewport)
    constexpr int kGroupButtonCounts[5] = {1, 5, 2, 4, 3};
    const auto group_width_for = [&](int count) -> float {
        return count * button_extent + std::max(0, count - 1) * spacing;
    };

    const float available_inner_w = std::max(button_extent, inner_right_limit - inner_start_x);
    int row_count = 1;
    float row_width = 0.0f;
    float max_row_width = 0.0f;
    for (int g = 0; g < 5; ++g) {
        const float gw = group_width_for(kGroupButtonCounts[g]);
        if (row_width > 0.0f) {
            const float needed = spacing + separator_width + spacing + gw;
            if (inner_start_x + row_width + needed > inner_right_limit) {
                max_row_width = std::max(max_row_width, row_width);
                row_width = 0.0f;
                ++row_count;
            } else {
                row_width += spacing + separator_width + spacing;
            }
        }
        // If even a single group is wider than an ultra-narrow viewport, fall back to item wrap.
        if (row_width == 0.0f && inner_start_x + gw > inner_right_limit) {
            for (int b = 0; b < kGroupButtonCounts[g]; ++b) {
                if (row_width > 0.0f && inner_start_x + row_width + spacing + button_extent > inner_right_limit) {
                    max_row_width = std::max(max_row_width, row_width);
                    row_width = 0.0f;
                    ++row_count;
                }
                if (row_width > 0.0f) {
                    row_width += spacing;
                }
                row_width += button_extent;
            }
        } else {
            row_width += gw;
        }
    }
    max_row_width = std::max(max_row_width, row_width);

    return {std::min(max_row_width, available_inner_w) + pad_x * 2.0f,
            row_count * button_extent + (row_count - 1) * spacing + pad_y * 2.0f};
}

void SceneView3DPanel::ToolBar(const ImVec2& screen_position)
{
    auto node3d_editor = Node3DEditor::GetInstance();
    auto* root = Editor::GetInstance()->GetActiveSceneRoot();
    auto* active_robot = FindActiveRobot(root, ResolveHoveredNode(root, hovered_node_id_));
    const float base_font_size = ImGui::GetFontSize();
    const float button_extent = std::max(28.0f, base_font_size * 1.30f);
    const ImVec2 button_size{button_extent, button_extent};
    const float icon_font_size = std::max(17.0f, base_font_size * 1.04f);
    const float separator_height = button_extent * 0.62f;
    const float spacing = 3.0f;
    const float separator_width = 10.0f;
    const float pad_x = 6.0f;
    const float pad_y = 4.0f;
    const float rounding = 4.0f;
    const float content_right = ImGui::GetWindowPos().x + ImGui::GetWindowContentRegionMax().x - 8.0f;
    const float view_cube_reserved_w =
            (ImGui::GetWindowWidth() >= 300.0f) ? 136.0f : 0.0f;
    const float min_row_width = button_extent * 3.0f + spacing * 2.0f + pad_x * 2.0f;
    const float right_limit = std::max(screen_position.x + min_row_width,
                                       content_right - view_cube_reserved_w);
    const float row_start_x = screen_position.x + pad_x;
    const float inner_right_limit = std::max(row_start_x + button_extent, right_limit - pad_x);

    // Unified floating toolbar container pill (S2.4.7e e4), derived from current theme colors.
    const ImVec2 pill_size = GetToolBarSize(screen_position);
    {
        auto* draw_list = ImGui::GetWindowDrawList();
        const ImVec2 pill_min = screen_position;
        const ImVec2 pill_max{screen_position.x + pill_size.x, screen_position.y + pill_size.y};
        ImVec4 bg_col = ImGui::GetStyleColorVec4(ImGuiCol_PopupBg);
        bg_col.w = 0.84f;
        ImVec4 border_col = ImGui::GetStyleColorVec4(ImGuiCol_Border);
        border_col.w = std::max(border_col.w, 0.55f);
        draw_list->AddRectFilled(pill_min, pill_max, ImGui::ColorConvertFloat4ToU32(bg_col), 6.0f);
        draw_list->AddRect(pill_min, pill_max, ImGui::ColorConvertFloat4ToU32(border_col), 6.0f, 0, 1.0f);
    }

    ImGui::SetCursorScreenPos({row_start_x, screen_position.y + pad_y});
    ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing, {spacing, spacing});

    struct ToolbarButtonStyle {
        ImVec2 size;
        float icon_size;
        float rounding;
    };
    const ToolbarButtonStyle toolbar_style{button_size, icon_font_size, rounding};

    auto wrap_toolbar_item = [&](float item_width) {
        const ImVec2 cursor = ImGui::GetCursorScreenPos();
        if (cursor.x > row_start_x && cursor.x + item_width > inner_right_limit) {
            ImGui::NewLine();
            ImGui::SetCursorScreenPos({row_start_x, cursor.y + button_size.y + spacing});
        }
    };

    auto draw_toolbar_button = [&](const char* id, const char* icon, const char* tooltip,
                                   bool selected, bool enabled, const auto& on_pressed) {
        wrap_toolbar_item(toolbar_style.size.x);
        if (!enabled) {
            ImGui::BeginDisabled();
        }

        ImGui::PushID(id);
        const bool pressed = ImGui::InvisibleButton("button", toolbar_style.size);
        const bool hovered = ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled);
        const ImVec2 item_min = ImGui::GetItemRectMin();
        const ImVec2 item_max = ImGui::GetItemRectMax();
        auto* draw_list = ImGui::GetWindowDrawList();

        if (selected || hovered) {
            const ImGuiCol bg_color = selected ? ImGuiCol_ButtonActive : ImGuiCol_ButtonHovered;
            draw_list->AddRectFilled(item_min, item_max, ImGui::GetColorU32(bg_color), toolbar_style.rounding);
        }

        const ImVec4 text_color = !enabled
                                  ? ImGui::GetStyleColorVec4(ImGuiCol_TextDisabled)
                                  : (selected ? ImVec4(ImGuiUtilities::GetSelectedColor())
                                              : ImGui::GetStyleColorVec4(ImGuiCol_Text));
        ImFont* font = ImGui::GetFont();
        const ImVec2 text_size = font->CalcTextSizeA(toolbar_style.icon_size,
                                                     std::numeric_limits<float>::max(),
                                                     0.0f,
                                                     icon);
        const ImVec2 text_position{
                item_min.x + (toolbar_style.size.x - text_size.x) * 0.5f,
                item_min.y + (toolbar_style.size.y - text_size.y) * 0.5f
        };
        draw_list->AddText(font, toolbar_style.icon_size, text_position, ImGui::GetColorU32(text_color), icon);

        if (hovered) {
            ImGui::BeginTooltip();
            const float wrap_w = std::min(
                    ImGui::GetFontSize() * 24.0f,
                    std::max(200.0f, ImGui::GetIO().DisplaySize.x * 0.45f));
            ImGui::PushTextWrapPos(wrap_w);
            ImGui::TextUnformatted(tooltip);
            ImGui::PopTextWrapPos();
            ImGui::EndTooltip();
        }
        if (pressed && enabled) {
            on_pressed();
        }

        ImGui::PopID();
        if (!enabled) {
            ImGui::EndDisabled();
        }
        ImGui::SameLine();
    };

    auto draw_operation_button = [&](const char* id, const char* icon, const char* tooltip, uint32_t operation) {
        const bool enabled=!Editor::GetInstance()->IsPlayActiveOrResetPending() ||
                operation==Node3DEditor::InvalidGuizmoOperation() || operation==ImGuizmo::TRANSLATE;
        draw_toolbar_button(id, icon, tooltip, node3d_editor->GetImGuizmoOperation() == operation, enabled, [&]() {
            node3d_editor->SetImGuizmoOperation(operation);
        });
    };

    auto begin_next_group = [&](int next_group_button_count) {
        const float next_gw = next_group_button_count * button_extent +
                              std::max(0, next_group_button_count - 1) * spacing;
        const ImVec2 cursor = ImGui::GetCursorScreenPos();
        if (cursor.x > row_start_x) {
            if (cursor.x + separator_width + spacing + next_gw > inner_right_limit) {
                // Wrap the whole next group onto a fresh row without leaving a trailing divider.
                ImGui::NewLine();
                ImGui::SetCursorScreenPos({row_start_x, cursor.y + button_size.y + spacing});
                return;
            }
            auto* draw_list = ImGui::GetWindowDrawList();
            const float x = cursor.x + separator_width * 0.5f;
            const float y = cursor.y + (button_size.y - separator_height) * 0.5f;
            draw_list->AddLine({x, y},
                               {x, y + separator_height},
                               ImGui::GetColorU32(ImGuiCol_Separator),
                               1.0f);
            ImGui::Dummy({separator_width, button_size.y});
            ImGui::SameLine();
        }
    };

    draw_operation_button("select", ICON_MDI_CURSOR_DEFAULT, "Select nodes in the viewport", Node3DEditor::InvalidGuizmoOperation());
    begin_next_group(5);
    draw_operation_button("translate", ICON_MDI_ARROW_ALL, "Move selected Node3D", ImGuizmo::TRANSLATE);
    draw_operation_button("rotate", ICON_MDI_ROTATE_3D, "Rotate selected Node3D", ImGuizmo::ROTATE);
    draw_operation_button("scale", ICON_MDI_ARROW_EXPAND_ALL, "Scale selected Node3D", ImGuizmo::SCALE);
    draw_operation_button("universal", ICON_MDI_CROP_ROTATE, "Universal transform gizmo", ImGuizmo::UNIVERSAL);
    draw_operation_button("bounds", ICON_MDI_BORDER_NONE, "Edit selection bounds", ImGuizmo::BOUNDS);
    begin_next_group(2);

    {
        const bool selected = node3d_editor->SnapGuizmo();
        draw_toolbar_button("snap", ICON_MDI_MAGNET, "Toggle transform snapping", selected, true, [&]() {
            node3d_editor->SnapGuizmo() = !selected;
        });
        const bool world_mode = node3d_editor->GetGizmoMode() == Node3DEditor::GizmoMode::World;
        draw_toolbar_button("gizmo_space",
                            world_mode ? ICON_MDI_AXIS : ICON_MDI_CUBE_OUTLINE,
                            world_mode ? "Gizmo space: World (click for Local)"
                                       : "Gizmo space: Local (click for World)",
                            world_mode,
                            true,
                            [&]() {
                                node3d_editor->SetGizmoMode(world_mode ? Node3DEditor::GizmoMode::Local
                                                                       : Node3DEditor::GizmoMode::World);
                            });
    }

    begin_next_group(4);

    {
        const bool play_active = Editor::GetInstance()->IsPlayActiveOrResetPending();
        const bool robot_available = active_robot != nullptr && !play_active;
        const bool assembly_mode = active_robot != nullptr && active_robot->GetMode() == RobotMode::Assembly;
        const bool motion_mode = active_robot != nullptr && active_robot->GetMode() == RobotMode::Motion;

        draw_toolbar_button("assembly_mode",
                            ICON_MDI_ROBOT_INDUSTRIAL,
                            play_active ? "Robot mode is locked while Scene Play is active"
                                        : "Robot assembly mode: edit links and structure",
                            assembly_mode,
                            robot_available,
                            [&]() {
            Editor::GetInstance()->SetRobotMode(active_robot, RobotMode::Assembly);
        });
        draw_toolbar_button("motion_mode",
                            ICON_MDI_AXIS_ARROW,
                            play_active ? "Robot mode is locked while Scene Play is active"
                                        : "Robot motion mode: edit joint positions",
                            motion_mode,
                            robot_available,
                            [&]() {
            Editor::GetInstance()->SetRobotMode(active_robot, RobotMode::Motion);
        });
        auto* ik_session = Editor::GetInstance()->GetIKGhostSession();
        const bool ik_available = ik_session != nullptr && InteractiveIKGhostSession::IsAvailable() &&
                                  robot_available && !Editor::GetInstance()->IsPlayActiveOrResetPending();
        const bool ik_selected = ik_session != nullptr && ik_session->IsEnabled();
        const char* ik_tooltip = InteractiveIKGhostSession::IsAvailable()
                                         ? "Interactive IK Goal mode: drag TCP ghost with live collision preview"
                                         : "Interactive IK Goal mode unavailable (requires GOB_BUILD_COAL=ON)";
        draw_toolbar_button("ik_goal_mode", ICON_MDI_TARGET, ik_tooltip, ik_selected, ik_available, [&]() {
            ik_session->SetEnabled(!ik_selected);
        });

        bool open_joint_handles_popup = false;
        const char* joint_handles_icon = ICON_MDI_VECTOR_POLYLINE;
        const char* joint_handles_tooltip = "Joint handles: Selected Joint / Chain (click to change)";
        if (joint_handle_display_mode_ == JointHandleDisplayMode::All) {
            joint_handles_icon = ICON_MDI_BULLSEYE;
            joint_handles_tooltip = "Joint handles: All Joints (click to change)";
        } else if (joint_handle_display_mode_ == JointHandleDisplayMode::Hidden) {
            joint_handles_icon = ICON_MDI_EYE_OFF_OUTLINE;
            joint_handles_tooltip = "Joint handles: Hidden (click to change)";
        }
        draw_toolbar_button("joint_handles_mode",
                            joint_handles_icon,
                            joint_handles_tooltip,
                            joint_handle_display_mode_ == JointHandleDisplayMode::All,
                            !Editor::GetInstance()->IsPlayActiveOrResetPending(),
                            [&]() { open_joint_handles_popup = true; });
        if (open_joint_handles_popup) {
            ImGui::OpenPopup("joint_handles_mode_popup");
        }
        if (ImGui::BeginPopup("joint_handles_mode_popup")) {
            ImGui::TextDisabled("Joint Handles");
            ImGui::Separator();
            if (ImGui::MenuItem("Selected Joint / Chain", nullptr,
                                joint_handle_display_mode_ == JointHandleDisplayMode::SelectedChain)) {
                joint_handle_display_mode_ = JointHandleDisplayMode::SelectedChain;
            }
            if (ImGui::MenuItem("All Joints", nullptr,
                                joint_handle_display_mode_ == JointHandleDisplayMode::All)) {
                joint_handle_display_mode_ = JointHandleDisplayMode::All;
            }
            if (ImGui::MenuItem("Hidden", nullptr,
                                joint_handle_display_mode_ == JointHandleDisplayMode::Hidden)) {
                joint_handle_display_mode_ = JointHandleDisplayMode::Hidden;
            }
            ImGui::EndPopup();
        }
    }

    begin_next_group(3);

    bool open_renderer_popup = false;
    auto* render_server = RS::GetInstance();
    SceneRendererSettings renderer_settings = render_server->GetSceneRendererSettings();
    const SceneRendererCapabilities renderer_capabilities = render_server->GetSceneRendererCapabilities();
    const bool ray_tracing_selected = renderer_settings.mode != SceneRendererMode::Raster;
    draw_toolbar_button("renderer_mode",
                        ICON_MDI_CAMERA_IRIS,
                        renderer_capabilities.status.c_str(),
                        ray_tracing_selected,
                        true,
                        [&]() { open_renderer_popup = true; });
    if (open_renderer_popup) {
        ImGui::OpenPopup("renderer_mode_popup");
    }
    if (ImGui::BeginPopup("renderer_mode_popup")) {
        bool settings_changed = false;
        if (ImGui::MenuItem("Raster", nullptr, renderer_settings.mode == SceneRendererMode::Raster)) {
            renderer_settings.mode = SceneRendererMode::Raster;
            settings_changed = true;
        }
        if (!renderer_capabilities.realtime || !renderer_capabilities.progressive) {
            ImGui::BeginDisabled();
        }
        if (ImGui::MenuItem("Ray Tracing Auto", nullptr,
                            renderer_settings.mode == SceneRendererMode::RayTracingAuto)) {
            renderer_settings.mode = SceneRendererMode::RayTracingAuto;
            settings_changed = true;
        }
        if (!renderer_capabilities.realtime || !renderer_capabilities.progressive) {
            ImGui::EndDisabled();
        }
        if (!renderer_capabilities.realtime) {
            ImGui::BeginDisabled();
        }
        if (ImGui::MenuItem("Realtime Ray Tracing", nullptr,
                            renderer_settings.mode == SceneRendererMode::RealtimeRayTracing)) {
            renderer_settings.mode = SceneRendererMode::RealtimeRayTracing;
            settings_changed = true;
        }
        if (!renderer_capabilities.realtime) {
            ImGui::EndDisabled();
        }
        if (!renderer_capabilities.progressive) {
            ImGui::BeginDisabled();
        }
        if (ImGui::MenuItem("Progressive Path Tracing", nullptr,
                            renderer_settings.mode == SceneRendererMode::ProgressivePathTracing)) {
            renderer_settings.mode = SceneRendererMode::ProgressivePathTracing;
            settings_changed = true;
        }
        if (!renderer_capabilities.progressive) {
            ImGui::EndDisabled();
        }

        ImGui::Separator();
        if (renderer_settings.mode == SceneRendererMode::Raster) {
            settings_changed |= ImGui::Checkbox(
                    "Frustum Culling", &renderer_settings.raster.frustum_culling);

            int anti_aliasing = static_cast<int>(renderer_settings.raster.anti_aliasing);
            constexpr const char* anti_aliasing_items[] = {"Disabled", "FXAA"};
            if (ImGui::Combo("Anti-aliasing", &anti_aliasing, anti_aliasing_items,
                             static_cast<int>(std::size(anti_aliasing_items)))) {
                renderer_settings.raster.anti_aliasing =
                        static_cast<RasterAntiAliasingMode>(anti_aliasing);
                settings_changed = true;
            }

            int shadow_quality = static_cast<int>(renderer_settings.raster.shadow_quality);
            constexpr const char* shadow_quality_items[] = {"Disabled", "Low", "Medium", "High"};
            if (ImGui::Combo("Shadows", &shadow_quality, shadow_quality_items,
                             static_cast<int>(std::size(shadow_quality_items)))) {
                renderer_settings.raster.shadow_quality =
                        static_cast<RasterShadowQuality>(shadow_quality);
                settings_changed = true;
            }
            if (renderer_settings.raster.shadow_quality != RasterShadowQuality::Disabled) {
                float shadow_distance = static_cast<float>(renderer_settings.raster.shadow_distance);
                if (ImGui::SliderFloat("Shadow Distance", &shadow_distance, 1.0f, 250.0f, "%.0f m")) {
                    renderer_settings.raster.shadow_distance = shadow_distance;
                    settings_changed = true;
                }
            }
        } else {
            settings_changed |= ImGui::SliderInt("Target FPS", &renderer_settings.target_fps, 1, 120);
            settings_changed |= ImGui::SliderInt("Samples", &renderer_settings.samples_per_frame, 1, 64);
            settings_changed |= ImGui::SliderInt("Bounces", &renderer_settings.max_bounces, 1, 12);
            if (!renderer_capabilities.denoise) {
                ImGui::BeginDisabled();
            }
            settings_changed |= ImGui::Checkbox("Denoise", &renderer_settings.denoise);
            if (!renderer_capabilities.denoise) {
                ImGui::EndDisabled();
            }
            settings_changed |= ImGui::Checkbox("Adaptive Quality", &renderer_settings.adaptive_quality);
        }

        const SceneRendererStats renderer_stats = render_server->GetSceneRendererStats();
        ImGui::Separator();
        ImGui::Text("Samples: %llu", static_cast<unsigned long long>(renderer_stats.accumulated_samples));
        ImGui::Text("Render: %.2f ms", renderer_stats.render_ms);
        if (renderer_stats.active_mode == SceneRendererMode::Raster) {
            ImGui::Text("Visible: %llu  Culled: %llu",
                        static_cast<unsigned long long>(renderer_stats.visible_items),
                        static_cast<unsigned long long>(renderer_stats.culled_items));
            ImGui::Text("Draws: %llu  Shadow: %.2f ms  FXAA: %.2f ms",
                        static_cast<unsigned long long>(renderer_stats.draw_calls),
                        renderer_stats.shadow_ms,
                        renderer_stats.post_process_ms);
        }
        if (!renderer_stats.status.empty()) {
            ImGui::TextWrapped("%s", renderer_stats.status.c_str());
        }
        if (settings_changed) {
            render_server->SetSceneRendererSettings(renderer_settings);
        }
        ImGui::EndPopup();
    }

    bool open_assembly_diag_popup = false;
    const bool has_asm_errors = cached_assembly_report_.error_count > 0;
    const bool has_asm_warnings = cached_assembly_report_.warning_count > 0;
    const char* asm_icon = has_asm_errors
            ? ICON_MDI_ALERT_CIRCLE
            : (has_asm_warnings ? ICON_MDI_ALERT : ICON_MDI_CHECK_CIRCLE);
    const std::string asm_tooltip = has_asm_errors
            ? fmt::format("Assembly Diagnostics: {} error(s), {} warning(s) (click to inspect)",
                          cached_assembly_report_.error_count,
                          cached_assembly_report_.warning_count)
            : (has_asm_warnings
                       ? fmt::format("Assembly Diagnostics: {} warning(s) (click to inspect)",
                                     cached_assembly_report_.warning_count)
                       : std::string("Assembly Diagnostics: Scene valid for physics simulation"));
    draw_toolbar_button("assembly_diagnostics",
                        asm_icon,
                        asm_tooltip.c_str(),
                        has_asm_errors || has_asm_warnings,
                        true,
                        [&]() { open_assembly_diag_popup = true; });
    if (open_assembly_diag_popup) {
        RefreshAssemblyReport(Editor::GetInstance()->GetEditedSceneRoot(),
                              Editor::GetInstance()->GetSceneChangeVersion(),
                              /*force=*/true);
        ImGui::OpenPopup("assembly_diagnostics_popup");
    }
    if (ImGui::BeginPopup("assembly_diagnostics_popup")) {
        ImGui::Text("Scene Assembly Diagnostics (%zu error(s), %zu warning(s))",
                    cached_assembly_report_.error_count,
                    cached_assembly_report_.warning_count);
        ImGui::Separator();
        if (cached_assembly_report_.diagnostics.empty()) {
            ImGui::TextColored({0.35f, 0.90f, 0.55f, 1.0f},
                               "%s All robots, mounts, joints, and overrides are valid.",
                               ICON_MDI_CHECK_CIRCLE);
        } else {
            Node* edited_root = Editor::GetInstance()->GetEditedSceneRoot();
            for (std::size_t i = 0; i < cached_assembly_report_.diagnostics.size(); ++i) {
                const auto& diag = cached_assembly_report_.diagnostics[i];
                ImGui::PushID(static_cast<int>(i));
                const ImVec4 col = diag.is_error
                        ? ImVec4(0.96f, 0.36f, 0.36f, 1.0f)
                        : ImVec4(0.96f, 0.72f, 0.24f, 1.0f);
                const char* icon = diag.is_error ? ICON_MDI_ALERT_CIRCLE : ICON_MDI_ALERT;
                ImGui::TextColored(col, "%s %s", icon, diag.is_error ? "Error" : "Warning");
                if (!diag.node_path.empty()) {
                    ImGui::SameLine();
                    if (ImGui::SmallButton(diag.node_path.c_str()) && edited_root != nullptr) {
                        if (Node* target = edited_root->GetNodeOrNull(NodePath(diag.node_path))) {
                            Editor::GetInstance()->SetSelected(target);
                        }
                    }
                }
                ImGui::PushTextWrapPos(ImGui::GetCursorPosX() + 420.0f);
                ImGui::TextUnformatted(diag.message.c_str());
                ImGui::PopTextWrapPos();
                ImGui::PopID();
            }
        }
        ImGui::EndPopup();
    }

    {
        auto* editor_inst = Editor::GetInstanceOrNull();
        const bool viewport_maximized =
                editor_inst != nullptr && editor_inst->IsPanelMaximized() &&
                editor_inst->GetMaximizedPanelId() == "###scene_view3d";
        draw_toolbar_button("maximize_viewport",
                            viewport_maximized ? ICON_MDI_FULLSCREEN_EXIT : ICON_MDI_FULLSCREEN,
                            viewport_maximized ? "Restore Layout (Shift+Space)"
                                               : "Maximize 3D Viewport (Shift+Space)",
                            viewport_maximized,
                            editor_inst != nullptr,
                            [&]() {
                                if (editor_inst != nullptr) {
                                    editor_inst->ToggleMaximizeViewport();
                                }
                            });
    }

    ImGui::PopStyleVar();
}

}
