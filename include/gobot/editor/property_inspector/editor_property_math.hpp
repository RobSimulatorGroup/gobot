/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * This file is created by Qiqi Wu, 23-4-5
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <array>
#include <cstdint>
#include <string>

#include "gobot/editor/property_inspector/editor_property_builtin.hpp"

namespace gobot {

class EditorPropertyVector2 : public EditorBuiltInProperty {
    GOBCLASS(EditorPropertyVector2, EditorBuiltInProperty)
public:
    using EditorBuiltInProperty::EditorBuiltInProperty;

    void OnImGuiContent() override;

private:
    std::variant<Vector2i, Vector2f, Vector2d> data_;
    std::array<std::uint64_t, 2> active_gesture_ids_{0, 0};
    std::array<std::string, 2> mixed_input_bufs_;
};


///////////////////////////////////////////////////////////////////

class EditorPropertyVector3 : public EditorBuiltInProperty {
    GOBCLASS(EditorPropertyVector3, EditorBuiltInProperty)
public:
    using EditorBuiltInProperty::EditorBuiltInProperty;

    void OnImGuiContent() override;

private:
    std::variant<Vector3i, Vector3f, Vector3d> data_;
    std::array<std::uint64_t, 3> active_gesture_ids_{0, 0, 0};
    std::array<std::string, 3> mixed_input_bufs_;
};


///////////////////////////////////////////////////////////////////////


class EditorPropertyVector4 : public EditorBuiltInProperty {
    GOBCLASS(EditorPropertyVector4, EditorBuiltInProperty)
public:
    using EditorBuiltInProperty::EditorBuiltInProperty;

    void OnImGuiContent() override;

private:
    std::variant<Vector4i, Vector4f, Vector4d> data_;
    std::array<std::uint64_t, 4> active_gesture_ids_{0, 0, 0, 0};
    std::array<std::string, 4> mixed_input_bufs_;
};

//////////////////////////////////////////////////////////////////////

class EditorPropertyQuaternion : public EditorBuiltInProperty {
    GOBCLASS(EditorPropertyQuaternion, EditorBuiltInProperty)
public:
    struct QuaternionFieldLayout {
        int columns{2};
        float button_width{0.0f};
        float input_width{0.0f};
    };

    static constexpr const char* kDefaultDisplayFormat = "%.4f";
    static constexpr float kDefaultDragSpeed = 0.001f;
    static constexpr ImGuiSliderFlags kDefaultDragFlags =
            ImGuiSliderFlags_AlwaysClamp | ImGuiSliderFlags_NoRoundToFormat;

    using EditorBuiltInProperty::EditorBuiltInProperty;

    static QuaternionFieldLayout ComputeFieldLayout(float available_width,
                                                    float button_width,
                                                    float min_value_width,
                                                    float column_spacing);

    void OnImGuiContent() override;

    [[nodiscard]] QuaternionFieldLayout GetLastFieldLayout() const { return last_layout_; }

    void SetFreeEditMode(bool enabled) { free_edit_mode_ = enabled; }
    [[nodiscard]] bool IsFreeEditMode() const { return free_edit_mode_; }

private:
    bool free_edit_mode_{false};
    std::variant<Quaternionf, Quaterniond> data_;
    std::array<std::uint64_t, 4> active_gesture_ids_{0, 0, 0, 0};
    QuaternionFieldLayout last_layout_{};
};

//////////////////////////////////////////////////////////////////////

struct MathCellEditState {
    struct MixedInputSession {
        int cell{-1};
        int frame{0};
        char buf[128]{};

        void Reset() {
            cell = -1;
            frame = 0;
            buf[0] = '\0';
        }
    };

    std::uint64_t active_gesture_id{0};
    int active_gesture_cell{-1};
    MixedInputSession active_mixed{};
    MixedInputSession deactivating_mixed{};

    void Reset() {
        active_gesture_id = 0;
        active_gesture_cell = -1;
        active_mixed.Reset();
        deactivating_mixed.Reset();
    }

    void PruneStaleDeactivating(int current_frame) {
        if (deactivating_mixed.cell != -1 && current_frame > deactivating_mixed.frame + 1) {
            deactivating_mixed.Reset();
        }
    }
};

class EditorPropertyMatrix2 : public EditorBuiltInProperty {
    GOBCLASS(EditorPropertyMatrix2, EditorBuiltInProperty)
public:
    using EditorBuiltInProperty::EditorBuiltInProperty;

    void OnImGuiContent() override;

private:
    std::variant<Matrix2i, Matrix2f, Matrix2d> data_;
    MathCellEditState cell_edit_state_{};
};

//////////////////////////////////////////////////////////////////////

class EditorPropertyMatrix3 : public EditorBuiltInProperty {
    GOBCLASS(EditorPropertyMatrix3, EditorBuiltInProperty)
public:
    using EditorBuiltInProperty::EditorBuiltInProperty;

    void OnImGuiContent() override;

private:
    std::variant<Matrix3i, Matrix3f, Matrix3d> data_;
    MathCellEditState cell_edit_state_{};
};

//////////////////////////////////////////////////////////////////////

class EditorPropertyVectorX : public EditorBuiltInProperty {
    GOBCLASS(EditorPropertyVectorX, EditorBuiltInProperty)
public:
    using EditorBuiltInProperty::EditorBuiltInProperty;

    void OnImGuiContent() override;

private:
    std::variant<VectorXi, VectorXf, VectorXd> data_;
    int rows_{0};
    MathCellEditState cell_edit_state_{};
};


//////////////////////////////////////////////////////////////////////

class EditorPropertyMatrixX : public EditorBuiltInProperty {
    GOBCLASS(EditorPropertyMatrixX, EditorBuiltInProperty)
public:
    using EditorBuiltInProperty::EditorBuiltInProperty;

    void OnImGuiContent() override;

private:
    std::variant<MatrixXi, MatrixXf, MatrixXd> data_;
    int rows_{0};
    int columns_{0};
    MathCellEditState cell_edit_state_{};
};


//////////////////////////////////////////////////////////////////////

class EditorPropertyTransform2 : public EditorBuiltInProperty {
    GOBCLASS(EditorPropertyTransform2, EditorBuiltInProperty)
public:
    using EditorBuiltInProperty::EditorBuiltInProperty;

    void OnImGuiContent() override;

private:
    std::variant<Isometry2f, Isometry2d, Affine2f, Affine2d, Projective2f, Projective2d> data_;
    MathCellEditState cell_edit_state_{};
};

//////////////////////////////////////////////////////////////////////

class EditorPropertyTransform3 : public EditorBuiltInProperty {
    GOBCLASS(EditorPropertyTransform3, EditorBuiltInProperty)
public:
    using EditorBuiltInProperty::EditorBuiltInProperty;

    void OnImGuiContent() override;

private:
    std::variant<Isometry3f, Isometry3d, Affine3f, Affine3d, Projective3f, Projective3d> data_;
    MathCellEditState cell_edit_state_{};
};

}
