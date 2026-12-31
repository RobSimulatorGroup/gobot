/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * This file is created by Qiqi Wu, 23-4-5
 * SPDX-License-Identifier: Apache-2.0
 */

#include "gobot/editor/property_inspector/editor_property_math.hpp"
#include "imgui_internal.h"
#include "imgui_stdlib.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <type_traits>

#include <fmt/format.h>

namespace gobot {
namespace {

struct AxisVisualStyle {
    const char* label;
    const char* drag_id;
    ImVec4 normal;
    ImVec4 hovered;
    ImVec4 active;
};

constexpr std::array<AxisVisualStyle, 4> kAxisStyles = {{
        {"x", "##X", {0.8f, 0.1f, 0.15f, 1.0f}, {0.9f, 0.2f, 0.2f, 1.0f}, {0.8f, 0.1f, 0.15f, 1.0f}},
        {"y", "##Y", {0.2f, 0.7f, 0.2f, 1.0f}, {0.3f, 0.8f, 0.3f, 1.0f}, {0.2f, 0.7f, 0.2f, 1.0f}},
        {"z", "##Z", {0.1f, 0.25f, 0.8f, 1.0f}, {0.2f, 0.35f, 0.9f, 1.0f}, {0.1f, 0.25f, 0.8f, 1.0f}},
        {"w", "##W", {0.54f, 0.17f, 0.89f, 1.0f}, {0.66f, 0.29f, 0.95f, 1.0f}, {0.54f, 0.17f, 0.89f, 1.0f}},
}};

constexpr std::array<AxisVisualStyle, 4> kQuaternionAxisStyles = {{
        {"qx", "##QX", {0.8f, 0.1f, 0.15f, 1.0f}, {0.9f, 0.2f, 0.2f, 1.0f}, {0.8f, 0.1f, 0.15f, 1.0f}},
        {"qy", "##QY", {0.2f, 0.7f, 0.2f, 1.0f}, {0.3f, 0.8f, 0.3f, 1.0f}, {0.2f, 0.7f, 0.2f, 1.0f}},
        {"qz", "##QZ", {0.1f, 0.25f, 0.8f, 1.0f}, {0.2f, 0.35f, 0.9f, 1.0f}, {0.1f, 0.25f, 0.8f, 1.0f}},
        {"qw", "##QW", {0.54f, 0.17f, 0.89f, 1.0f}, {0.66f, 0.29f, 0.95f, 1.0f}, {0.54f, 0.17f, 0.89f, 1.0f}},
}};

struct MatrixCellSpec {
    int row;
    int col;
    const char* label;
    const char* drag_id;
};

constexpr std::array<MatrixCellSpec, 4> kMatrix2Cells = {{
        {0, 0, "xx", "##XX"},
        {0, 1, "xy", "##XY"},
        {1, 0, "yx", "##YX"},
        {1, 1, "yy", "##YY"},
}};

constexpr std::array<MatrixCellSpec, 9> kMatrix3Cells = {{
        {0, 0, "xx", "##XX"},
        {0, 1, "xy", "##XY"},
        {0, 2, "xz", "##XZ"},
        {1, 0, "yx", "##YX"},
        {1, 1, "yy", "##YY"},
        {1, 2, "yz", "##YZ"},
        {2, 0, "zx", "##ZX"},
        {2, 1, "zy", "##ZY"},
        {2, 2, "zz", "##ZZ"},
}};

template <typename QuatT>
auto* QuaternionComponentPtr(QuatT& q, int axis) {
    switch (axis) {
        case 0:
            return &q.x();
        case 1:
            return &q.y();
        case 2:
            return &q.z();
        default:
            return &q.w();
    }
}

template <typename QuatT>
void NormalizeQuaternionSafely(QuatT& q) {
    using Scalar = typename QuatT::Scalar;
    const Scalar sq_norm = q.squaredNorm();
    if (sq_norm > Scalar(0) && std::isfinite(sq_norm)) {
        q.normalize();
    } else {
        q = QuatT::Identity();
    }
}

bool ParseMixedComponentDouble(const std::string& text, double* out_val) {
    const char* begin = text.c_str();
    while (*begin == ' ' || *begin == '\t') {
        ++begin;
    }
    if (*begin == '\0') {
        return false;
    }
    char* end = nullptr;
    const double parsed = std::strtod(begin, &end);
    if (end == begin || !std::isfinite(parsed)) {
        return false;
    }
    while (*end == ' ' || *end == '\t') {
        ++end;
    }
    if (*end != '\0') {
        return false;
    }
    if (out_val != nullptr) {
        *out_val = parsed;
    }
    return true;
}

template <typename Scalar>
bool ParseMixedCellScalar(const std::string& text,
                          const void* p_clamp_min,
                          const void* p_clamp_max,
                          Scalar* out_scalar) {
    double parsed = 0.0;
    if (!ParseMixedComponentDouble(text, &parsed)) {
        return false;
    }
    if (p_clamp_min != nullptr) {
        parsed = std::max(parsed, static_cast<double>(*static_cast<const Scalar*>(p_clamp_min)));
    }
    if (p_clamp_max != nullptr) {
        parsed = std::min(parsed, static_cast<double>(*static_cast<const Scalar*>(p_clamp_max)));
    }
    if (!std::isfinite(parsed)) {
        return false;
    }
    if constexpr (std::is_same_v<Scalar, int>) {
        const double rounded = std::round(parsed);
        if (rounded < static_cast<double>(std::numeric_limits<int>::min()) ||
            rounded > static_cast<double>(std::numeric_limits<int>::max())) {
            return false;
        }
        if (out_scalar != nullptr) {
            *out_scalar = static_cast<int>(rounded);
        }
        return true;
    } else if constexpr (std::is_same_v<Scalar, float>) {
        if (parsed < static_cast<double>(std::numeric_limits<float>::lowest()) ||
            parsed > static_cast<double>(std::numeric_limits<float>::max())) {
            return false;
        }
        const float narrowed = static_cast<float>(parsed);
        if (!std::isfinite(narrowed)) {
            return false;
        }
        if (out_scalar != nullptr) {
            *out_scalar = narrowed;
        }
        return true;
    } else {
        if (out_scalar != nullptr) {
            *out_scalar = static_cast<Scalar>(parsed);
        }
        return true;
    }
}

bool TempInputTextWithHint(const ImRect& bb,
                           ImGuiID id,
                           const char* label,
                           const char* hint,
                           char* buf,
                           std::size_t buf_size,
                           ImGuiInputTextFlags flags) {
    ImGuiContext& g = *GImGui;
    ImGuiWindow* window = g.CurrentWindow;

    const bool init = (g.TempInputId != id);
    if (init) {
        ImGui::ClearActiveID();
    }

    const ImVec2 backup_pos = window->DC.CursorPos;
    window->DC.CursorPos = bb.Min;
    g.LastItemData.ItemFlags |= ImGuiItemFlags_AllowDuplicateId;
    const bool result = ImGui::InputTextEx(
            label,
            hint,
            buf,
            static_cast<int>(buf_size),
            bb.GetSize(),
            flags | static_cast<ImGuiInputTextFlags>(ImGuiInputTextFlags_TempInput) | ImGuiInputTextFlags_AutoSelectAll);
    ImGui::KeepAliveID(id);
    if (init && g.ActiveId == id) {
        g.TempInputId = g.ActiveId;
    }
    if (g.ActiveId != id) {
        g.TempInputId = 0;
    }
    window->DC.CursorPos = backup_pos;
    return result;
}

std::uint64_t TrackCellEditGesture(int cell_index,
                                   bool changed,
                                   std::uint64_t* active_gesture_id,
                                   int* active_gesture_cell) {
    const bool activated = ImGui::IsItemActivated();
    const bool active = ImGui::IsItemActive();
    if (activated) {
        *active_gesture_id = PropertyDataModel::AllocateEditGestureId();
        *active_gesture_cell = cell_index;
    }

    std::uint64_t gesture_id = 0;
    if (changed) {
        if (*active_gesture_cell == cell_index && *active_gesture_id != 0) {
            gesture_id = *active_gesture_id;
        } else {
            gesture_id = PropertyDataModel::AllocateEditGestureId();
            if (active) {
                *active_gesture_id = gesture_id;
                *active_gesture_cell = cell_index;
            }
        }
    }

    if (!active && *active_gesture_cell == cell_index) {
        *active_gesture_id = 0;
        *active_gesture_cell = -1;
    }
    return gesture_id;
}

template <typename Scalar>
bool DrawMathCellScalar(const char* drag_id,
                        Scalar* value,
                        float default_speed,
                        const PropertyInfo& info,
                        bool clamp_unit_interval = false) {
    ImGuiDataType data_type = ImGuiDataType_Float;
    const char* format = "%.3f";
    if constexpr (std::is_same_v<Scalar, int>) {
        data_type = ImGuiDataType_S32;
        format = "%d";
    } else if constexpr (std::is_same_v<Scalar, float>) {
        data_type = ImGuiDataType_Float;
        format = "%.3f";
    } else if constexpr (std::is_same_v<Scalar, double>) {
        data_type = ImGuiDataType_Double;
        format = "%.3f";
    }

    float speed = default_speed;
    Scalar min_v = std::numeric_limits<Scalar>::lowest();
    Scalar max_v = std::numeric_limits<Scalar>::max();
    const void* p_min = nullptr;
    const void* p_max = nullptr;
    ImGuiSliderFlags flags = std::is_floating_point_v<Scalar>
            ? ImGuiSliderFlags_NoRoundToFormat
            : ImGuiSliderFlags_None;

    if (clamp_unit_interval) {
        min_v = static_cast<Scalar>(-1);
        max_v = static_cast<Scalar>(1);
        p_min = &min_v;
        p_max = &max_v;
        flags |= ImGuiSliderFlags_AlwaysClamp;
    }

    if (info.range.has_value()) {
        const PropertyRange& range = *info.range;
        if (range.step > 0.0) {
            speed = static_cast<float>(range.step);
        }
        if (range.min.has_value() && std::isfinite(*range.min)) {
            min_v = static_cast<Scalar>(*range.min);
            p_min = &min_v;
        }
        if (range.max.has_value() && std::isfinite(*range.max)) {
            max_v = static_cast<Scalar>(*range.max);
            p_max = &max_v;
        }
        if (range.clamp_input) {
            flags |= ImGuiSliderFlags_AlwaysClamp;
        }
    }

    Scalar edited = *value;
    const bool changed = ImGui::DragScalar(drag_id, data_type, &edited, speed, p_min, p_max, format, flags);
    if constexpr (std::is_floating_point_v<Scalar>) {
        if (changed && !std::isfinite(edited)) {
            return false;
        }
    }
    if (changed) {
        *value = edited;
    }
    return changed;
}

template <typename Scalar>
bool DrawMathCellScalarWithMixed(const char* drag_id,
                                 int cell_index,
                                 Scalar* value,
                                 float default_speed,
                                 const PropertyInfo& info,
                                 bool clamp_unit_interval,
                                 bool is_mixed,
                                 MathCellEditState* state,
                                 std::uint64_t* out_gesture_id,
                                 bool* out_allow_merge) {
    const bool owns_mixed_session =
            state != nullptr &&
            (state->active_mixed.cell == cell_index || state->deactivating_mixed.cell == cell_index);
    if (!is_mixed && !owns_mixed_session) {
        const bool changed = DrawMathCellScalar(drag_id, value, default_speed, info, clamp_unit_interval);
        const std::uint64_t gesture_id =
                TrackCellEditGesture(cell_index, changed, &state->active_gesture_id, &state->active_gesture_cell);
        if (changed) {
            if (out_gesture_id != nullptr) {
                *out_gesture_id = gesture_id;
            }
            if (out_allow_merge != nullptr) {
                *out_allow_merge = true;
            }
        }
        return changed;
    }

    ImGuiWindow* window = ImGui::GetCurrentWindow();
    if (window->SkipItems) {
        return false;
    }

    ImGuiDataType data_type = ImGuiDataType_Float;
    const char* format = "%.3f";
    if constexpr (std::is_same_v<Scalar, int>) {
        data_type = ImGuiDataType_S32;
        format = "%d";
    } else if constexpr (std::is_same_v<Scalar, float>) {
        data_type = ImGuiDataType_Float;
        format = "%.3f";
    } else if constexpr (std::is_same_v<Scalar, double>) {
        data_type = ImGuiDataType_Double;
        format = "%.3f";
    }

    float speed = default_speed;
    Scalar min_v = std::numeric_limits<Scalar>::lowest();
    Scalar max_v = std::numeric_limits<Scalar>::max();
    const void* p_min = nullptr;
    const void* p_max = nullptr;
    ImGuiSliderFlags flags = std::is_floating_point_v<Scalar>
            ? ImGuiSliderFlags_NoRoundToFormat
            : ImGuiSliderFlags_None;

    if (clamp_unit_interval) {
        min_v = static_cast<Scalar>(-1);
        max_v = static_cast<Scalar>(1);
        p_min = &min_v;
        p_max = &max_v;
        flags |= ImGuiSliderFlags_AlwaysClamp;
    }

    if (info.range.has_value()) {
        const PropertyRange& range = *info.range;
        if (range.step > 0.0) {
            speed = static_cast<float>(range.step);
        }
        if (range.min.has_value() && std::isfinite(*range.min)) {
            min_v = static_cast<Scalar>(*range.min);
            p_min = &min_v;
        }
        if (range.max.has_value() && std::isfinite(*range.max)) {
            max_v = static_cast<Scalar>(*range.max);
            p_max = &max_v;
        }
        if (range.clamp_input) {
            flags |= ImGuiSliderFlags_AlwaysClamp;
        }
    }

    const bool clamp_on_input = (flags & ImGuiSliderFlags_AlwaysClamp) != 0;

    ImGuiContext& g = *GImGui;
    const ImGuiStyle& style = g.Style;
    const ImGuiID id = window->GetID(drag_id);
    const float w = ImGui::CalcItemWidth();

    const char* label_end = ImGui::FindRenderedTextEnd(drag_id);
    const ImVec2 label_size = ImGui::CalcTextSize(drag_id, label_end, false);
    const ImRect frame_bb(
            window->DC.CursorPos,
            ImVec2(window->DC.CursorPos.x + w,
                   window->DC.CursorPos.y + label_size.y + style.FramePadding.y * 2.0f));
    const ImRect total_bb(
            frame_bb.Min,
            ImVec2(frame_bb.Max.x + (label_size.x > 0.0f ? style.ItemInnerSpacing.x + label_size.x : 0.0f),
                   frame_bb.Max.y));

    const bool temp_input_allowed = (flags & ImGuiSliderFlags_NoInput) == 0;
    ImGui::ItemSize(total_bb, style.FramePadding.y);
    if (!ImGui::ItemAdd(total_bb, id, &frame_bb, temp_input_allowed ? ImGuiItemFlags_Inputable : 0)) {
        return false;
    }

    const bool is_read_only =
            (g.LastItemData.ItemFlags & ImGuiItemFlags_ReadOnly) != 0 ||
            (g.CurrentItemFlags & ImGuiItemFlags_Disabled) != 0;
    const bool temp_input_was_active = temp_input_allowed && !is_read_only && ImGui::TempInputIsActive(id);

    Scalar edited = *value;
    bool committed_from_blur = false;
    Scalar blur_committed_value{};
    auto consume_deactivated_session = [&](MathCellEditState::MixedInputSession* session) {
        if (session->cell != cell_index) {
            return;
        }
        const bool deactivated_after_edit = ImGui::IsItemDeactivatedAfterEdit();
        std::string text;
        if (g.InputTextDeactivatedState.ID == id) {
            if (g.InputTextDeactivatedState.TextA.Size > 0 &&
                g.InputTextDeactivatedState.TextA.Data != nullptr) {
                text = g.InputTextDeactivatedState.TextA.Data;
            }
            g.InputTextDeactivatedState.ID = 0;
        } else {
            text = session->buf;
        }
        session->Reset();
        if (deactivated_after_edit && !is_read_only && !text.empty()) {
            Scalar parsed_scalar{};
            if (ParseMixedCellScalar<Scalar>(
                        text,
                        clamp_on_input ? p_min : nullptr,
                        clamp_on_input ? p_max : nullptr,
                        &parsed_scalar)) {
                committed_from_blur = true;
                blur_committed_value = parsed_scalar;
                edited = parsed_scalar;
            }
        }
    };

    if (!temp_input_was_active) {
        consume_deactivated_session(&state->deactivating_mixed);
        if (state->active_mixed.cell == cell_index && g.ActiveId != id) {
            consume_deactivated_session(&state->active_mixed);
        }
    }

    const bool hovered = ImGui::ItemHoverable(frame_bb, id, g.LastItemData.ItemFlags);
    bool temp_input_is_active = temp_input_was_active;
    bool starting_temp_input = false;
    if (!temp_input_is_active && !is_read_only) {
        const bool clicked = hovered && ImGui::IsMouseClicked(0, ImGuiInputFlags_None, id);
        const bool double_clicked =
                hovered && g.IO.MouseClickedCount[0] == 2 && ImGui::TestKeyOwner(ImGuiKey_MouseLeft, id);
        const bool make_active = clicked || double_clicked || g.NavActivateId == id;
        if (make_active && (clicked || double_clicked)) {
            ImGui::SetKeyOwner(ImGuiKey_MouseLeft, id);
        }
        if (make_active && temp_input_allowed) {
            if ((clicked && g.IO.KeyCtrl) || double_clicked ||
                (g.NavActivateId == id && (g.NavActivateFlags & ImGuiActivateFlags_PreferInput) != 0)) {
                temp_input_is_active = true;
                starting_temp_input = true;
            }
        }
        if (g.IO.ConfigDragClickToInputText && temp_input_allowed && !temp_input_is_active) {
            if (g.ActiveId == id && hovered && g.IO.MouseReleased[0] &&
                !ImGui::IsMouseDragPastThreshold(0, g.IO.MouseDragThreshold * 0.50f)) {
                g.NavActivateId = id;
                g.NavActivateFlags = ImGuiActivateFlags_PreferInput;
                temp_input_is_active = true;
                starting_temp_input = true;
            }
        }
        if (make_active) {
            std::memcpy(&g.ActiveIdValueOnActivation, &edited, ImGui::DataTypeGetInfo(data_type)->Size);
        }
        if (make_active && !temp_input_is_active) {
            ImGui::SetActiveID(id, window);
            ImGui::SetFocusID(id, window);
            ImGui::FocusWindow(window);
            g.ActiveIdUsingNavDirMask = (1 << ImGuiDir_Left) | (1 << ImGuiDir_Right);
        }
    }

    if (temp_input_is_active) {
        if (starting_temp_input) {
            if (state->active_mixed.cell != -1 && state->active_mixed.cell != cell_index) {
                state->deactivating_mixed = state->active_mixed;
                state->deactivating_mixed.frame = ImGui::GetFrameCount();
            }
            state->active_mixed.cell = cell_index;
            state->active_mixed.buf[0] = '\0';
            state->active_mixed.frame = ImGui::GetFrameCount();
            if (state->active_gesture_cell == cell_index) {
                state->active_gesture_id = 0;
                state->active_gesture_cell = -1;
            }
        } else if (state->active_mixed.cell != cell_index) {
            state->active_mixed.cell = cell_index;
            state->active_mixed.buf[0] = '\0';
            state->active_mixed.frame = ImGui::GetFrameCount();
        }

        const ImGuiInputTextFlags input_flags =
                ImGuiInputTextFlags_EnterReturnsTrue |
                static_cast<ImGuiInputTextFlags>(ImGuiInputTextFlags_LocalizeDecimalPoint);
        const bool enter_pressed = TempInputTextWithHint(
                frame_bb,
                id,
                drag_id,
                "—",
                state->active_mixed.buf,
                sizeof(state->active_mixed.buf),
                input_flags);
        const bool deactivated_after_edit = ImGui::IsItemDeactivatedAfterEdit();
        const bool still_active = (g.ActiveId == id);

        bool committed = false;
        if ((enter_pressed || deactivated_after_edit) && state->active_mixed.buf[0] != '\0') {
            Scalar parsed_scalar{};
            if (ParseMixedCellScalar<Scalar>(
                        state->active_mixed.buf,
                        clamp_on_input ? p_min : nullptr,
                        clamp_on_input ? p_max : nullptr,
                        &parsed_scalar)) {
                *value = parsed_scalar;
                if (out_gesture_id != nullptr) {
                    *out_gesture_id = 0;
                }
                if (out_allow_merge != nullptr) {
                    *out_allow_merge = false;
                }
                committed = true;
            }
        }
        if (!still_active || enter_pressed) {
            state->active_mixed.Reset();
        }
        return committed;
    }

    const ImU32 frame_col = ImGui::GetColorU32(
            g.ActiveId == id ? ImGuiCol_FrameBgActive
                             : (hovered ? ImGuiCol_FrameBgHovered : ImGuiCol_FrameBg));
    ImGui::RenderNavCursor(frame_bb, id);
    ImGui::RenderFrame(frame_bb.Min, frame_bb.Max, frame_col, false, style.FrameRounding);
    ImGui::RenderFrameBorder(frame_bb.Min, frame_bb.Max, style.FrameRounding);

    const bool drag_changed = ImGui::DragBehavior(id, data_type, &edited, speed, p_min, p_max, format, flags);
    if (drag_changed) {
        ImGui::MarkItemEdited(id);
    }

    const bool show_mixed_dash = is_mixed && !committed_from_blur && g.ActiveId != id;
    if (show_mixed_dash) {
        constexpr const char* kMixedDash = "—";
        if (g.LogEnabled) {
            ImGui::LogSetNextTextDecoration("{", "}");
        }
        ImGui::RenderTextClipped(
                frame_bb.Min,
                frame_bb.Max,
                kMixedDash,
                kMixedDash + std::strlen(kMixedDash),
                nullptr,
                ImVec2(0.5f, 0.5f));
    } else {
        char value_buf[64];
        const char* value_buf_end =
                value_buf + ImGui::DataTypeFormatString(value_buf, IM_COUNTOF(value_buf), data_type, &edited, format);
        if (g.LogEnabled) {
            ImGui::LogSetNextTextDecoration("{", "}");
        }
        ImGui::RenderTextClipped(frame_bb.Min, frame_bb.Max, value_buf, value_buf_end, nullptr, ImVec2(0.5f, 0.5f));
    }

    if (label_size.x > 0.0f) {
        ImGui::RenderText(
                ImVec2(frame_bb.Max.x + style.ItemInnerSpacing.x, frame_bb.Min.y + style.FramePadding.y),
                drag_id,
                label_end,
                false);
    }

    const std::uint64_t drag_gesture_id =
            TrackCellEditGesture(cell_index, drag_changed, &state->active_gesture_id, &state->active_gesture_cell);
    if (drag_changed) {
        if constexpr (std::is_floating_point_v<Scalar>) {
            if (!std::isfinite(edited)) {
                return false;
            }
        }
        *value = edited;
        if (out_gesture_id != nullptr) {
            *out_gesture_id = drag_gesture_id;
        }
        if (out_allow_merge != nullptr) {
            *out_allow_merge = true;
        }
        return true;
    }
    if (committed_from_blur) {
        *value = blur_committed_value;
        if (out_gesture_id != nullptr) {
            *out_gesture_id = 0;
        }
        if (out_allow_merge != nullptr) {
            *out_allow_merge = false;
        }
        return true;
    }
    return false;
}

template <typename Scalar>
bool DrawVectorComponentScalar(const char* drag_id,
                               Scalar* value,
                               const PropertyInfo& info) {
    return DrawMathCellScalar(drag_id, value, 0.1f, info, false);
}

template <typename VectorT, int Dim>
void DrawFixedVectorEditor(PropertyDataModel* model,
                           VectorT& vec,
                           std::array<std::uint64_t, Dim>& gesture_ids,
                           std::array<std::string, Dim>& mixed_bufs) {
    const PropertyInfo& info = model->GetPropertyInfo();
    const PropertyDisplayUnit display_unit = model->GetDisplayUnit();
    const ImGuiStyle& imgui_style = ImGui::GetStyle();
    const float avail_x = std::max(1.0f, ImGui::GetContentRegionAvail().x);
    const float spacing = std::max(2.0f, imgui_style.ItemInnerSpacing.x);
    const float axis_gap = (avail_x < 190.0f) ? 2.0f : spacing;
    const float unit_width = display_unit.unit.empty()
            ? 0.0f
            : (ImGui::CalcTextSize(display_unit.unit.c_str()).x + axis_gap);
    const float frame_height = ImGui::GetFrameHeight();
    // Sleek compact axis chip (e.g. 16-20px) frees horizontal budget for 3-decimal values.
    const float axis_btn_w = std::clamp(frame_height * 0.76f, 16.0f, 20.0f);
    const ImVec2 button_size = {axis_btn_w, frame_height};

    // Subtract inter-axis gaps BEFORE dividing so the final component never overflows/clips!
    const float single_row_budget = std::max(
            1.0f, avail_x - unit_width - axis_gap * static_cast<float>(Dim - 1));
    const float single_row_input_w = (single_row_budget / static_cast<float>(Dim)) - axis_btn_w;
    const float min_single_row_input_w = ImGui::CalcTextSize("0.000").x + 6.0f;
    const bool stack_vertical = (Dim >= 3 && single_row_input_w < min_single_row_input_w);
    const float field_input_w = stack_vertical
            ? std::max(24.0f, avail_x - unit_width - axis_btn_w)
            : std::max(16.0f, single_row_input_w);
    const bool tight_padding = (!stack_vertical && field_input_w < 58.0f);

    ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing,
                        ImVec2(axis_gap, imgui_style.ItemInnerSpacing.y));
    if (tight_padding) {
        ImGui::PushStyleVar(ImGuiStyleVar_FramePadding,
                            ImVec2(std::min(3.0f, imgui_style.FramePadding.x),
                                   imgui_style.FramePadding.y));
    }
    for (int axis = 0; axis < Dim; ++axis) {
        if (axis > 0 && !stack_vertical) {
            ImGui::SameLine(0.0f, axis_gap);
        }
        const auto& style = kAxisStyles[static_cast<std::size_t>(axis)];
        ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing, ImVec2{0.0f, imgui_style.ItemInnerSpacing.y});
        ImGui::PushStyleColor(ImGuiCol_Text, ImVec4{1.0f, 1.0f, 1.0f, 1.0f});
        ImGui::PushStyleColor(ImGuiCol_Button, style.normal);
        ImGui::PushStyleColor(ImGuiCol_ButtonHovered, style.hovered);
        ImGui::PushStyleColor(ImGuiCol_ButtonActive, style.active);
        ImGui::Button(style.label, button_size);
        ImGui::PopStyleColor(4);
        ImGui::SameLine(0.0f, 0.0f);
        ImGui::SetNextItemWidth(field_input_w);

        const std::size_t idx = static_cast<std::size_t>(axis);
        if (model->IsMultiTarget() && gesture_ids[idx] == 0 && model->HasMixedVectorComponent(axis)) {
            const std::string mixed_id = std::string(style.drag_id) + "_mixed";
            const bool enter = ImGui::InputTextWithHint(
                    mixed_id.c_str(),
                    "—",
                    &mixed_bufs[idx],
                    ImGuiInputTextFlags_EnterReturnsTrue);
            if ((enter || ImGui::IsItemDeactivatedAfterEdit()) && !mixed_bufs[idx].empty()) {
                double parsed = 0.0;
                if (ParseMixedComponentDouble(mixed_bufs[idx], &parsed)) {
                    if (info.range.has_value() && info.range->clamp_input) {
                        if (info.range->min.has_value() && std::isfinite(*info.range->min)) {
                            parsed = std::max(parsed, *info.range->min);
                        }
                        if (info.range->max.has_value() && std::isfinite(*info.range->max)) {
                            parsed = std::min(parsed, *info.range->max);
                        }
                    }
                    model->SetVectorComponent(axis, parsed, false, 0);
                }
                mixed_bufs[idx].clear();
            }
            if (!ImGui::IsItemActive()) {
                mixed_bufs[idx].clear();
            }
        } else {
            const bool changed = DrawVectorComponentScalar(style.drag_id, &vec[axis], info);
            if (ImGui::IsItemActivated() || (changed && gesture_ids[idx] == 0)) {
                gesture_ids[idx] = PropertyDataModel::AllocateEditGestureId();
            }
            const std::uint64_t gesture_id = gesture_ids[idx];
            if (!ImGui::IsItemActive()) {
                gesture_ids[idx] = 0;
            }
            if (changed) {
                if (model->IsMultiTarget()) {
                    model->SetVectorComponent(axis, static_cast<double>(vec[axis]), true, gesture_id);
                } else {
                    model->SetValue(vec, true, gesture_id);
                }
            }
        }
        ImGui::PopStyleVar();
        if (stack_vertical && axis == 0 && !display_unit.unit.empty()) {
            ImGui::SameLine(0.0f, axis_gap);
            ImGui::TextDisabled("%s", display_unit.unit.c_str());
        }
    }
    if (!stack_vertical && !display_unit.unit.empty()) {
        ImGui::SameLine(0.0f, axis_gap);
        ImGui::TextDisabled("%s", display_unit.unit.c_str());
    }
    if (tight_padding) {
        ImGui::PopStyleVar();
    }
    ImGui::PopStyleVar();
}

template <int Dim, typename MatrixLikeT>
void DrawFixedMatrixGridEditor(PropertyDataModel* model,
                               MatrixLikeT& matrix,
                               float default_speed,
                               bool clamp_unit_interval,
                               MathCellEditState* state) {
    static_assert(Dim == 2 || Dim == 3, "DrawFixedMatrixGridEditor supports 2x2 and 3x3 grids.");
    state->PruneStaleDeactivating(ImGui::GetFrameCount());
    const PropertyInfo& info = model->GetPropertyInfo();
    const ImVec2 inner_spacing = ImGui::GetStyle().ItemInnerSpacing;
    const float avail_x = std::max(1.0f, ImGui::GetContentRegionAvail().x);
    const float col_gap = inner_spacing.x;
    const float cell_width = (avail_x - col_gap * static_cast<float>(Dim - 1)) / static_cast<float>(Dim);
    const float frame_height = ImGui::GetFrameHeight();
    const ImVec2 button_size = {frame_height + 3.0f, frame_height};
    const float input_width = std::max(1.0f, cell_width - button_size.x);

    const auto& cells = [&]() -> const auto& {
        if constexpr (Dim == 2) {
            return kMatrix2Cells;
        } else {
            return kMatrix3Cells;
        }
    }();

    ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing, inner_spacing);
    for (int cell_idx = 0; cell_idx < Dim * Dim; ++cell_idx) {
        const MatrixCellSpec& spec = cells[static_cast<std::size_t>(cell_idx)];
        if (spec.col > 0) {
            ImGui::SameLine(0.0f, col_gap);
        }
        const auto& col_style = kAxisStyles[static_cast<std::size_t>(spec.col)];
        ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing, ImVec2{0.0f, inner_spacing.y});
        ImGui::PushStyleColor(ImGuiCol_Text, ImVec4{1.0f, 1.0f, 1.0f, 1.0f});
        ImGui::PushStyleColor(ImGuiCol_Button, col_style.normal);
        ImGui::PushStyleColor(ImGuiCol_ButtonHovered, col_style.hovered);
        ImGui::PushStyleColor(ImGuiCol_ButtonActive, col_style.active);
        ImGui::Button(spec.label, button_size);
        ImGui::PopStyleColor(4);
        ImGui::SameLine(0.0f, 0.0f);
        ImGui::SetNextItemWidth(input_width);

        using Scalar = typename MatrixLikeT::Scalar;
        Scalar cell = matrix(spec.row, spec.col);
        const bool cell_is_mixed = model->IsMultiTarget() && model->HasMixedMatrixCell(spec.row, spec.col);
        std::uint64_t gesture_id = 0;
        bool allow_merge = true;
        const bool changed = DrawMathCellScalarWithMixed(
                spec.drag_id,
                cell_idx,
                &cell,
                default_speed,
                info,
                clamp_unit_interval,
                cell_is_mixed,
                state,
                &gesture_id,
                &allow_merge);
        if (changed) {
            matrix(spec.row, spec.col) = cell;
            model->SetMatrixCell(spec.row, spec.col, static_cast<double>(cell), allow_merge, gesture_id);
        }
        ImGui::PopStyleVar();
    }
    ImGui::PopStyleVar();
}

} // namespace

void EditorPropertyVector2::OnImGuiContent() {
    const Variant baseline = property_data_model_->GetEditableBaselineValue();
    if (!baseline.is_valid()) {
        return;
    }
    if (type_category_ == TypeCategory::Vector2i) {
        data_ = baseline.convert<Vector2i>();
    } else if (type_category_ == TypeCategory::Vector2f) {
        data_ = baseline.convert<Vector2f>();
    } else if (type_category_ == TypeCategory::Vector2d) {
        data_ = baseline.convert<Vector2d>();
    }

    ImGui::PushID(GetImGuiID().c_str());
    std::visit([this](auto&& arg) {
        DrawFixedVectorEditor<std::decay_t<decltype(arg)>, 2>(
                property_data_model_, arg, active_gesture_ids_, mixed_input_bufs_);
    }, data_);
    ImGui::PopID();
}

///////////////////////////////////////////////////////////////////

void EditorPropertyVector3::OnImGuiContent() {
    const Variant baseline = property_data_model_->GetEditableBaselineValue();
    if (!baseline.is_valid()) {
        return;
    }
    if (type_category_ == TypeCategory::Vector3i) {
        data_ = baseline.convert<Vector3i>();
    } else if (type_category_ == TypeCategory::Vector3f) {
        data_ = baseline.convert<Vector3f>();
    } else if (type_category_ == TypeCategory::Vector3d) {
        data_ = baseline.convert<Vector3d>();
    }

    ImGui::PushID(GetImGuiID().c_str());
    std::visit([this](auto&& arg) {
        DrawFixedVectorEditor<std::decay_t<decltype(arg)>, 3>(
                property_data_model_, arg, active_gesture_ids_, mixed_input_bufs_);
    }, data_);
    ImGui::PopID();
}

///////////////////////////////////////////////////////////////////

void EditorPropertyVector4::OnImGuiContent() {
    const Variant baseline = property_data_model_->GetEditableBaselineValue();
    if (!baseline.is_valid()) {
        return;
    }
    if (type_category_ == TypeCategory::Vector4i) {
        data_ = baseline.convert<Vector4i>();
    } else if (type_category_ == TypeCategory::Vector4f) {
        data_ = baseline.convert<Vector4f>();
    } else if (type_category_ == TypeCategory::Vector4d) {
        data_ = baseline.convert<Vector4d>();
    }

    ImGui::PushID(GetImGuiID().c_str());
    std::visit([this](auto&& arg) {
        DrawFixedVectorEditor<std::decay_t<decltype(arg)>, 4>(
                property_data_model_, arg, active_gesture_ids_, mixed_input_bufs_);
    }, data_);
    ImGui::PopID();
}

///////////////////////////////////////////////////////////////////

EditorPropertyQuaternion::QuaternionFieldLayout
EditorPropertyQuaternion::ComputeFieldLayout(float available_width,
                                             float button_width,
                                             float min_value_width,
                                             float column_spacing) {
    QuaternionFieldLayout layout;
    const float avail = std::max(1.0f, available_width);
    const float btn_w = std::max(1.0f, button_width);
    const float min_val_w = std::max(1.0f, min_value_width);
    const float gap = std::max(0.0f, column_spacing);

    const float single_row_slot = (avail - gap * 3.0f) / 4.0f;
    if (single_row_slot - btn_w >= min_val_w) {
        layout.columns = 4;
        layout.button_width = btn_w;
        layout.input_width = std::max(1.0f, single_row_slot - btn_w);
        return layout;
    }

    const float two_col_slot = (avail - gap) / 2.0f;
    if (two_col_slot - btn_w >= min_val_w) {
        layout.columns = 2;
        layout.button_width = btn_w;
        layout.input_width = std::max(1.0f, two_col_slot - btn_w);
        return layout;
    }

    layout.columns = 1;
    layout.button_width = btn_w;
    layout.input_width = std::max(1.0f, avail - btn_w);
    return layout;
}

void EditorPropertyQuaternion::OnImGuiContent() {
    const Variant baseline = property_data_model_->GetEditableBaselineValue();
    if (!baseline.is_valid()) {
        return;
    }
    if (type_category_ == TypeCategory::Quaternionf) {
        data_ = baseline.convert<Quaternionf>();
    } else if (type_category_ == TypeCategory::Quaterniond) {
        data_ = baseline.convert<Quaterniond>();
    }

    const ImGuiStyle& style = ImGui::GetStyle();
    const float frame_height = ImGui::GetFrameHeight();
    const float button_width = std::max(
            frame_height + 3.0f,
            ImGui::CalcTextSize("qw").x + style.FramePadding.x * 2.0f + 2.0f);
    const ImVec2 button_size = {button_width, frame_height};
    const float min_value_width =
            ImGui::CalcTextSize("-0.0000").x + style.FramePadding.x * 2.0f + 4.0f;
    const ImVec2 inner_item_spacing = style.ItemInnerSpacing;
    const float avail_width = std::max(1.0f, ImGui::GetContentRegionAvail().x);
    last_layout_ = ComputeFieldLayout(avail_width, button_width, min_value_width, inner_item_spacing.x);

    ImGui::PushID(GetImGuiID().c_str());
    ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing, inner_item_spacing);

    for (int axis = 0; axis < 4; ++axis) {
        if (axis % last_layout_.columns > 0) {
            ImGui::SameLine();
        }
        const auto& axis_style = kQuaternionAxisStyles[static_cast<std::size_t>(axis)];
        const std::size_t idx = static_cast<std::size_t>(axis);

        // Keep horizontal button+input flush while preserving vertical row spacing for 2x2 / 1x4 grids.
        ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing, ImVec2{0.0f, inner_item_spacing.y});
        ImGui::PushStyleColor(ImGuiCol_Text, ImVec4{1.0f, 1.0f, 1.0f, 1.0f});
        ImGui::PushStyleColor(ImGuiCol_Button, axis_style.normal);
        ImGui::PushStyleColor(ImGuiCol_ButtonHovered, axis_style.hovered);
        ImGui::PushStyleColor(ImGuiCol_ButtonActive, axis_style.active);
        const bool button_clicked = ImGui::Button(axis_style.label, button_size);
        ImGui::PopStyleColor(4);

        if (axis == 0) {
            if (button_clicked) {
                ImGui::OpenPopup("Edit Mode");
            }
            if (ImGui::BeginPopup("Edit Mode")) {
                const bool last_edit_mode = free_edit_mode_;
                if (ImGui::Checkbox("Edit Free ", &free_edit_mode_) && free_edit_mode_) {
                    LOG_INFO("Starting quaternion free edit mode, you can edit quaternion without normalized. You can make quaternion normalize when you close Free Edit Mode");
                }
                if (last_edit_mode && !free_edit_mode_) {
                    std::visit([this](auto&& arg) {
                        NormalizeQuaternionSafely(arg);
                        property_data_model_->SetValue(arg, false, 0);
                    }, data_);
                }
                ImGui::EndPopup();
            }
        }

        ImGui::SameLine();
        ImGui::SetNextItemWidth(last_layout_.input_width);

        std::visit([this, axis, idx, &axis_style](auto&& arg) {
            using T = std::decay_t<decltype(arg)>;
            using Scalar = typename T::Scalar;
            Scalar* component_ptr = QuaternionComponentPtr(arg, axis);
            constexpr ImGuiDataType kDataType =
                    std::is_same_v<Scalar, double> ? ImGuiDataType_Double : ImGuiDataType_Float;
            constexpr Scalar kMin = Scalar(-1);
            constexpr Scalar kMax = Scalar(1);

            const bool changed = ImGui::DragScalar(
                    axis_style.drag_id,
                    kDataType,
                    component_ptr,
                    kDefaultDragSpeed,
                    &kMin,
                    &kMax,
                    kDefaultDisplayFormat,
                    kDefaultDragFlags);

            if (ImGui::IsItemActivated() || (changed && active_gesture_ids_[idx] == 0)) {
                active_gesture_ids_[idx] = PropertyDataModel::AllocateEditGestureId();
            }
            const std::uint64_t gesture_id = active_gesture_ids_[idx];
            if (!ImGui::IsItemActive()) {
                active_gesture_ids_[idx] = 0;
            }

            if (changed && std::isfinite(*component_ptr)) {
                if (!free_edit_mode_) {
                    NormalizeQuaternionSafely(arg);
                }
                property_data_model_->SetValue(arg, true, gesture_id);
            }

            if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayNormal | ImGuiHoveredFlags_NoSharedDelay)) {
                ImGui::BeginTooltip();
                ImGui::Text("%s = %.8g", axis_style.label, static_cast<double>(*component_ptr));
                ImGui::TextDisabled("q = (%.7g, %.7g, %.7g, %.7g)",
                                    static_cast<double>(arg.x()),
                                    static_cast<double>(arg.y()),
                                    static_cast<double>(arg.z()),
                                    static_cast<double>(arg.w()));
                ImGui::TextDisabled("Ctrl+Click or Double-Click for exact input");
                ImGui::EndTooltip();
            }
        }, data_);

        ImGui::PopStyleVar();
    }

    ImGui::PopStyleVar();
    ImGui::PopID();
}

////////////////////////////////////////////////////////////////////

void EditorPropertyMatrix2::OnImGuiContent() {
    const Variant baseline = property_data_model_->GetEditableBaselineValue();
    if (!baseline.is_valid()) {
        cell_edit_state_.Reset();
        return;
    }
    if (type_category_ == TypeCategory::Matrix2i) {
        data_ = baseline.convert<Matrix2i>();
    } else if (type_category_ == TypeCategory::Matrix2f) {
        data_ = baseline.convert<Matrix2f>();
    } else if (type_category_ == TypeCategory::Matrix2d) {
        data_ = baseline.convert<Matrix2d>();
    }

    ImGui::PushID(GetImGuiID().c_str());
    std::visit([this](auto&& arg) {
        DrawFixedMatrixGridEditor<2>(
                property_data_model_, arg, 0.1f, false, &cell_edit_state_);
    }, data_);
    ImGui::PopID();
}

/////////////////////////////////////////////////////////////////////

void EditorPropertyMatrix3::OnImGuiContent() {
    const Variant baseline = property_data_model_->GetEditableBaselineValue();
    if (!baseline.is_valid()) {
        cell_edit_state_.Reset();
        return;
    }
    if (type_category_ == TypeCategory::Matrix3i) {
        data_ = baseline.convert<Matrix3i>();
    } else if (type_category_ == TypeCategory::Matrix3f) {
        data_ = baseline.convert<Matrix3f>();
    } else if (type_category_ == TypeCategory::Matrix3d) {
        data_ = baseline.convert<Matrix3d>();
    }

    ImGui::PushID(GetImGuiID().c_str());
    std::visit([this](auto&& arg) {
        DrawFixedMatrixGridEditor<3>(
                property_data_model_, arg, 0.1f, false, &cell_edit_state_);
    }, data_);
    ImGui::PopID();
}

//////////////////////////////////////////////////////////////////////////////

void EditorPropertyTransform2::OnImGuiContent() {
    const Variant baseline = property_data_model_->GetEditableBaselineValue();
    if (!baseline.is_valid()) {
        cell_edit_state_.Reset();
        return;
    }
    if (type_category_ == TypeCategory::Isometry2f) {
        data_ = baseline.convert<Isometry2f>();
    } else if (type_category_ == TypeCategory::Isometry2d) {
        data_ = baseline.convert<Isometry2d>();
    } else if (type_category_ == TypeCategory::Affine2f) {
        data_ = baseline.convert<Affine2f>();
    } else if (type_category_ == TypeCategory::Affine2d) {
        data_ = baseline.convert<Affine2d>();
    } else if (type_category_ == TypeCategory::Projective2f) {
        data_ = baseline.convert<Projective2f>();
    } else if (type_category_ == TypeCategory::Projective2d) {
        data_ = baseline.convert<Projective2d>();
    }

    ImGui::PushID(GetImGuiID().c_str());
    std::visit([this](auto&& arg) {
        using T = std::decay_t<decltype(arg)>;
        constexpr bool kIsIsometry = std::is_same_v<T, Isometry2f> || std::is_same_v<T, Isometry2d>;
        DrawFixedMatrixGridEditor<2>(
                property_data_model_, arg, 0.01f, kIsIsometry, &cell_edit_state_);
    }, data_);
    ImGui::PopID();
}

//////////////////////////////////////////////////////////////

void EditorPropertyVectorX::OnImGuiContent() {
    ImGui::PushID(GetImGuiID().c_str());
    if (property_data_model_->HasIncompatibleDynamicMathDimensions()) {
        cell_edit_state_.Reset();
        ImGui::TextDisabled("Mixed vector sizes (batch edit unavailable)");
        ImGui::PopID();
        return;
    }
    const Variant baseline = property_data_model_->GetEditableBaselineValue();
    if (!baseline.is_valid()) {
        cell_edit_state_.Reset();
        ImGui::PopID();
        return;
    }
    if (type_category_ == TypeCategory::VectorXi) {
        auto vec = baseline.convert<VectorXi>();
        rows_ = static_cast<int>(vec.size());
        data_ = std::move(vec);
    } else if (type_category_ == TypeCategory::VectorXf) {
        auto vec = baseline.convert<VectorXf>();
        rows_ = static_cast<int>(vec.size());
        data_ = std::move(vec);
    } else if (type_category_ == TypeCategory::VectorXd) {
        auto vec = baseline.convert<VectorXd>();
        rows_ = static_cast<int>(vec.size());
        data_ = std::move(vec);
    }

    if (rows_ <= 0) {
        cell_edit_state_.Reset();
        ImGui::TextDisabled("Empty (0)");
        ImGui::PopID();
        return;
    }

    cell_edit_state_.PruneStaleDeactivating(ImGui::GetFrameCount());
    const PropertyInfo& info = property_data_model_->GetPropertyInfo();
    const float avail_x = std::max(1.0f, ImGui::GetContentRegionAvail().x);
    const float frame_height = ImGui::GetFrameHeight();
    const ImVec2 button_size = {frame_height + 3.0f, frame_height};
    const float input_width = std::max(1.0f, avail_x - button_size.x);
    const ImVec2 inner_spacing = ImGui::GetStyle().ItemInnerSpacing;

    ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing, inner_spacing);
    for (int i = 0; i < rows_; ++i) {
        ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing, ImVec2{0.0f, inner_spacing.y});
        ImGui::PushStyleColor(ImGuiCol_Text, ImVec4{1.0f, 1.0f, 1.0f, 1.0f});
        ImGui::PushStyleColor(ImGuiCol_Button, ImVec4{0.59f, 0.71f, 0.26f, 1.0f});
        ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ImVec4{0.5f, 0.9f, 0.5f, 1.0f});
        ImGui::PushStyleColor(ImGuiCol_ButtonActive, ImVec4{0.6f, 0.7f, 0.5f, 1.0f});
        ImGui::Button(std::to_string(i).c_str(), button_size);
        ImGui::PopStyleColor(4);
        ImGui::SameLine(0.0f, 0.0f);
        ImGui::SetNextItemWidth(input_width);

        std::visit([i, &info, this](auto&& arg) {
            using T = std::decay_t<decltype(arg)>;
            using Scalar = typename T::Scalar;
            Scalar cell = arg[i];
            const std::string drag_id = fmt::format("##{}", i);
            const bool cell_is_mixed =
                    property_data_model_->IsMultiTarget() && property_data_model_->HasMixedVectorComponent(i);
            std::uint64_t gesture_id = 0;
            bool allow_merge = true;
            const bool changed = DrawMathCellScalarWithMixed(
                    drag_id.c_str(),
                    i,
                    &cell,
                    0.01f,
                    info,
                    false,
                    cell_is_mixed,
                    &cell_edit_state_,
                    &gesture_id,
                    &allow_merge);
            if (changed) {
                arg[i] = cell;
                property_data_model_->SetVectorComponent(i, static_cast<double>(cell), allow_merge, gesture_id);
            }
        }, data_);
        ImGui::PopStyleVar();
    }
    ImGui::PopStyleVar();
    ImGui::PopID();
}

//////////////////////////////////////////////////////////////

void EditorPropertyMatrixX::OnImGuiContent() {
    ImGui::PushID(GetImGuiID().c_str());
    if (property_data_model_->HasIncompatibleDynamicMathDimensions()) {
        cell_edit_state_.Reset();
        ImGui::TextDisabled("Mixed matrix dimensions (batch edit unavailable)");
        ImGui::PopID();
        return;
    }
    const Variant baseline = property_data_model_->GetEditableBaselineValue();
    if (!baseline.is_valid()) {
        cell_edit_state_.Reset();
        ImGui::PopID();
        return;
    }
    if (type_category_ == TypeCategory::MatrixXi) {
        auto matrix = baseline.convert<MatrixXi>();
        rows_ = static_cast<int>(matrix.rows());
        columns_ = static_cast<int>(matrix.cols());
        data_ = std::move(matrix);
    } else if (type_category_ == TypeCategory::MatrixXf) {
        auto matrix = baseline.convert<MatrixXf>();
        rows_ = static_cast<int>(matrix.rows());
        columns_ = static_cast<int>(matrix.cols());
        data_ = std::move(matrix);
    } else if (type_category_ == TypeCategory::MatrixXd) {
        auto matrix = baseline.convert<MatrixXd>();
        rows_ = static_cast<int>(matrix.rows());
        columns_ = static_cast<int>(matrix.cols());
        data_ = std::move(matrix);
    }

    if (rows_ <= 0 || columns_ <= 0) {
        cell_edit_state_.Reset();
        ImGui::TextDisabled("Empty (%dx%d)", rows_, columns_);
        ImGui::PopID();
        return;
    }

    cell_edit_state_.PruneStaleDeactivating(ImGui::GetFrameCount());
    const PropertyInfo& info = property_data_model_->GetPropertyInfo();
    const float column_0_width = 40.0f;
    const float table_width = std::max(
            1.0f,
            (ImGui::GetContentRegionAvail().x - column_0_width) / static_cast<float>(columns_));
    const ImVec2 inner_spacing = ImGui::GetStyle().ItemInnerSpacing;

    ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing, inner_spacing);
    if (ImGui::BeginTable("table_matrix",
                          columns_ + 1,
                          ImGuiTableFlags_BordersV | ImGuiTableFlags_BordersOuterH |
                          ImGuiTableFlags_RowBg | ImGuiTableFlags_NoBordersInBody |
                          ImGuiTableFlags_NoSavedSettings)) {
        ImGui::TableSetupColumn("Index",
                                ImGuiTableColumnFlags_NoHide | ImGuiTableColumnFlags_WidthStretch,
                                column_0_width,
                                0);
        for (int j = 0; j < columns_; ++j) {
            ImGui::TableSetupColumn(std::to_string(j).c_str(),
                                    ImGuiTableColumnFlags_NoHide | ImGuiTableColumnFlags_WidthStretch,
                                    table_width,
                                    static_cast<ImGuiID>(j + 1));
        }
        ImGui::TableSetupScrollFreeze(0, 1);
        ImGui::TableHeadersRow();

        for (int i = 0; i < rows_; ++i) {
            ImGui::TableNextRow();
            for (int j = 0; j < columns_ + 1; ++j) {
                ImGui::TableSetColumnIndex(j);
                ImGui::SetNextItemWidth(-FLT_MIN);
                if (j == 0) {
                    ImGui::TextUnformatted(std::to_string(i).c_str());
                } else {
                    const int col = j - 1;
                    const int cell_idx = i * columns_ + col;
                    std::visit([i, col, cell_idx, &info, this](auto&& arg) {
                        using T = std::decay_t<decltype(arg)>;
                        using Scalar = typename T::Scalar;
                        Scalar cell = arg(i, col);
                        const std::string drag_id = fmt::format("##{},{}", i, col);
                        const bool cell_is_mixed =
                                property_data_model_->IsMultiTarget() &&
                                property_data_model_->HasMixedMatrixCell(i, col);
                        std::uint64_t gesture_id = 0;
                        bool allow_merge = true;
                        const bool changed = DrawMathCellScalarWithMixed(
                                drag_id.c_str(),
                                cell_idx,
                                &cell,
                                0.01f,
                                info,
                                false,
                                cell_is_mixed,
                                &cell_edit_state_,
                                &gesture_id,
                                &allow_merge);
                        if (changed) {
                            arg(i, col) = cell;
                            property_data_model_->SetMatrixCell(
                                    i, col, static_cast<double>(cell), allow_merge, gesture_id);
                        }
                    }, data_);
                }
            }
        }

        ImGui::EndTable();
    }
    ImGui::PopStyleVar();
    ImGui::PopID();
}

///////////////////////////////////////////////////////////////////////////

void EditorPropertyTransform3::OnImGuiContent() {
    const Variant baseline = property_data_model_->GetEditableBaselineValue();
    if (!baseline.is_valid()) {
        cell_edit_state_.Reset();
        return;
    }
    if (type_category_ == TypeCategory::Isometry3f) {
        data_ = baseline.convert<Isometry3f>();
    } else if (type_category_ == TypeCategory::Isometry3d) {
        data_ = baseline.convert<Isometry3d>();
    } else if (type_category_ == TypeCategory::Affine3f) {
        data_ = baseline.convert<Affine3f>();
    } else if (type_category_ == TypeCategory::Affine3d) {
        data_ = baseline.convert<Affine3d>();
    } else if (type_category_ == TypeCategory::Projective3f) {
        data_ = baseline.convert<Projective3f>();
    } else if (type_category_ == TypeCategory::Projective3d) {
        data_ = baseline.convert<Projective3d>();
    }

    ImGui::PushID(GetImGuiID().c_str());
    std::visit([this](auto&& arg) {
        using T = std::decay_t<decltype(arg)>;
        constexpr bool kIsIsometry = std::is_same_v<T, Isometry3f> || std::is_same_v<T, Isometry3d>;
        DrawFixedMatrixGridEditor<3>(
                property_data_model_, arg, 0.01f, kIsIsometry, &cell_edit_state_);
    }, data_);
    ImGui::PopID();
}

}
