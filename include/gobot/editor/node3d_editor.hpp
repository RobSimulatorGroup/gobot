/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * This file is created by Qiqi Wu, 23-2-28
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "gobot/core/object.hpp"
#include "gobot/core/config/project_setting.hpp"
#include "gobot/editor/drag_transaction_controller.hpp"
#include "gobot/scene/camera_3d.hpp"
#include "gobot/scene/imgui_node.hpp"

struct ImVec2;

namespace gobot {

class Camera3D;
class Node3D;
class SceneView3DPanel;

class GOBOT_EXPORT Node3DEditor : public ImGuiNode {
    GOBCLASS(Node3DEditor, ImGuiNode)
public:
    enum class GizmoMode {
        Local,
        World,
    };

    Node3DEditor();

    void ResetCamera();

    // Compute world bounds of the primary scene subject (robots first; otherwise compact
    // non-ground/non-terrain subjects), excluding infinite planes and large terrain geometry.
    static bool ComputeDefaultSceneSubjectBounds(const Node* scene_root,
                                                 Vector3* out_min,
                                                 Vector3* out_max);

    // Frame the default scene subject cleanly on initial scene open when no valid saved camera
    // state exists. Returns true if a valid subject was framed; returns false without altering
    // the camera if the scene has no frameable subject.
    bool FrameDefaultSceneSubject(const Node* scene_root);

    [[nodiscard]] EditorSceneViewState GetSceneViewState() const;

    void ApplySceneViewState(const EditorSceneViewState& state);

    ~Node3DEditor() override;

    static Node3DEditor* GetInstance();

    static Node3DEditor* GetInstanceOrNull() { return s_singleton; }

    void UpdateCamera(double interp_delta);

    void OnImGuizmo();

    FORCE_INLINE Camera3D* GetCamera3D() { return camera3d_; }

    FORCE_INLINE SceneView3DPanel* GetSceneView3DPanel() const { return scene_view3d_panel_; }

    void ClearInteractionState(EngineContext* context);

    FORCE_INLINE static uint32_t InvalidGuizmoOperation() { return UINT32_MAX; }

    FORCE_INLINE uint32_t GetImGuizmoOperation() const { return imguizmo_operation_; }

    FORCE_INLINE void SetImGuizmoOperation(uint32_t imGuizmo_operation) { imguizmo_operation_ = imGuizmo_operation; }

    FORCE_INLINE GizmoMode GetGizmoMode() const { return gizmo_mode_; }

    FORCE_INLINE void SetGizmoMode(GizmoMode mode) { gizmo_mode_ = mode; }

    void SetNeedUpdateCamera(bool update_camera);

    void SetBlockCameraInput(bool block_camera_input);

    [[nodiscard]] bool IsCtrlOrbitEngaged() const { return ctrl_orbit_engaged_; }

    [[nodiscard]] std::uint64_t GetCtrlOrbitEngagementSeq() const { return ctrl_orbit_engagement_seq_; }

    void SetViewportZoomPivot(const Vector3& pivot, bool valid);

    void FocusNode(const Node3D* node);

    // Apply an ImGuizmo float32 delta matrix onto an authoritative RealType (f32/f64)
    // world transform matrix without quantizing untouched components or idle frames.
    // Pass the active ImGuizmo::OPERATION bitmask (or InvalidGuizmoOperation() for combined auto-dispatch).
    static Matrix4 ApplyGizmoDeltaToTransform(const Matrix4& original_matrix,
                                              const float (&object_before_f32)[16],
                                              const float (&object_after_f32)[16],
                                              const float (&delta_matrix_f32)[16],
                                              uint32_t operation = InvalidGuizmoOperation());

    bool& SnapGuizmo();

protected:
    void NotificationCallBack(NotificationType notification);

private:
    void ApplyCameraViewMatrix(const Matrix4& view_matrix);

    void DrawViewManipulator(const ImVec2& position, const ImVec2& size);

    void SetCameraOrbit(const Vector3& eye, const Vector3& at, const Vector3& up);

    static Node3DEditor* s_singleton;

    Camera3D* camera3d_;

    Vector2i mouse_position_last_{0, 0};
    Vector2i mouse_position_now_{0, 0};

    float orbit_speed_{0.004f};
    float pan_speed_{0.0015f};
    float dolly_speed_{0.005f};
    float fly_speed_{3.0f};

    float horizontal_angle_{0.01f};
    float vertical_angle_{0.0};

    float distance_{0.0};
    Vector3 zoom_pivot_{Vector3::Zero()};
    bool zoom_pivot_valid_{false};

    bool mouse_down_{false};
    bool prev_left_mouse_down_{false};
    bool ctrl_orbit_gesture_active_{false};
    bool ctrl_orbit_started_with_press_{false};
    bool ctrl_orbit_engaged_{false};
    std::uint64_t ctrl_orbit_press_seq_{0};
    std::uint64_t ctrl_orbit_engagement_seq_{0};
    Vector2i ctrl_orbit_anchor_pos_{0, 0};

    bool update_camera_{false};
    bool editing_{false};
    bool block_camera_input_{false};

    uint32_t imguizmo_operation_ = UINT32_MAX;
    GizmoMode gizmo_mode_{GizmoMode::Local};

    bool snap_guizmo_{false};
    EditorDragTransactionController gizmo_drag_tx_;

    SceneView3DPanel* scene_view3d_panel_;

};

}
