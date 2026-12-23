/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * This file is created by Qiqi Wu, 23-3-10
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "imgui.h"
#include "gobot/core/color.hpp"
#include "gobot/core/types.hpp"
#include "gobot/core/rid.hpp"

namespace gobot {

class GOBOT_EXPORT ImGuiUtilities {
public:
    enum Theme
    {
        Black = 0,
        Dark,
        Dracula,
        Grey,
        Light,
        Blue,
        ClassicLight,
        ClassicDark,
        Classic,
        Cherry,
        Cinder
    };


    class ScopedStyle {
    public:
        ScopedStyle(const ScopedStyle&)           = delete;
        ScopedStyle operator=(const ScopedStyle&) = delete;
        template <typename T>
        ScopedStyle(ImGuiStyleVar style_var, T value) { ImGui::PushStyleVar(style_var, value); }
        ~ScopedStyle() { ImGui::PopStyleVar(); }
    };

    class ScopedColor {
    public:
        ScopedColor(const ScopedColor&)           = delete;
        ScopedColor operator=(const ScopedColor&) = delete;
        template <typename T>
        ScopedColor(ImGuiCol color_id, T colour) { ImGui::PushStyleColor(color_id, colour); }
        ~ScopedColor() { ImGui::PopStyleColor(); }
    };

    class ScopedFont {
    public:
        ScopedFont(const ScopedFont&)           = delete;
        ScopedFont operator=(const ScopedFont&) = delete;
        ScopedFont(ImFont* font) { ImGui::PushFont(font); }
        ~ScopedFont() { ImGui::PopFont(); }
    };

    class ScopedID
    {
    public:
        ScopedID(const ScopedID&)           = delete;
        ScopedID operator=(const ScopedID&) = delete;
        template <typename T>
        explicit ScopedID(T id) { ImGui::PushID(id); }
        ~ScopedID() { ImGui::PopID(); }
    };

    static void SetTheme(Theme theme);

    static void DrawItemActivityOutline(float rounding, bool draw_when_inactive, ImColor color_when_active = ImColor(80, 80, 80));

    static Color GetSelectedColor();

    static Color GetIconColor();

    static void Tooltip(const std::string& text);

    static void Tooltip(const char* text);

    // Helper function for passing Texture to ImGui::Image.
    static void Image(ImTextureID texture, const Vector2f & size, const Vector2f& uv0 = {0.0f, 0.0f},
                      const Vector2f& uv1 = {1.0f, 1.0f}, const Color& tintCol = {1.0f, 1.0f, 1.0f, 1.0f},
                      const Color& borderCol = {0.0f, 0.0f, 0.0f, 0.0f});

    struct PropertyLabelLayout {
        float label_width{0.0f};
        float action_x{0.0f};
        bool label_truncated{false};
        bool show_action{false};
    };

    static PropertyLabelLayout ComputePropertyLabelLayout(float available_width,
                                                          float full_label_width,
                                                          float action_width,
                                                          float spacing_x,
                                                          bool has_inline_action);

    struct PropertyGridRowOptions {
        ImVec4 label_color{0.0f, 0.0f, 0.0f, 0.0f};
        bool show_accent_bar{false};
        ImVec4 accent_color{0.0f, 0.0f, 0.0f, 0.0f};
        const char* inline_action_icon{nullptr};
        const char* inline_action_tooltip{nullptr};
        bool inline_action_enabled{true};
        bool* out_inline_action_clicked{nullptr};
        bool* out_label_right_clicked{nullptr};
    };

    static bool BeginPropertyGrid(const char* label, const char* tooltip = nullptr, bool rightAlignNextColumn = true);

    static bool BeginPropertyGrid(const char* label,
                                  const char* tooltip,
                                  bool rightAlignNextColumn,
                                  const PropertyGridRowOptions& options);

    static void EndPropertyGrid();

public:
    static Color s_selected_color;
    static Color s_icon_color;
    static char* s_multiline_buffer;

};

}

static inline ImVec2 operator*(const ImVec2& lhs, const float rhs)
{
    return ImVec2(lhs.x * rhs, lhs.y * rhs);
}
static inline ImVec2 operator/(const ImVec2& lhs, const float rhs)
{
    return ImVec2(lhs.x / rhs, lhs.y / rhs);
}
static inline ImVec2 operator+(const ImVec2& lhs, const ImVec2& rhs)
{
    return ImVec2(lhs.x + rhs.x, lhs.y + rhs.y);
}
static inline ImVec2 operator-(const ImVec2& lhs, const ImVec2& rhs)
{
    return ImVec2(lhs.x - rhs.x, lhs.y - rhs.y);
}
static inline ImVec2 operator*(const ImVec2& lhs, const ImVec2& rhs)
{
    return ImVec2(lhs.x * rhs.x, lhs.y * rhs.y);
}
static inline ImVec2 operator/(const ImVec2& lhs, const ImVec2& rhs)
{
    return ImVec2(lhs.x / rhs.x, lhs.y / rhs.y);
}
static inline ImVec2& operator+=(ImVec2& lhs, const ImVec2& rhs)
{
    lhs.x += rhs.x;
    lhs.y += rhs.y;
    return lhs;
}
static inline ImVec2& operator-=(ImVec2& lhs, const ImVec2& rhs)
{
    lhs.x -= rhs.x;
    lhs.y -= rhs.y;
    return lhs;
}
static inline ImVec2& operator*=(ImVec2& lhs, const float rhs)
{
    lhs.x *= rhs;
    lhs.y *= rhs;
    return lhs;
}
static inline ImVec2& operator/=(ImVec2& lhs, const float rhs)
{
    lhs.x /= rhs;
    lhs.y /= rhs;
    return lhs;
}
static inline ImVec4 operator-(const ImVec4& lhs, const ImVec4& rhs)
{
    return ImVec4(lhs.x - rhs.x, lhs.y - rhs.y, lhs.z - rhs.z, lhs.w - rhs.w);
}
static inline ImVec4 operator+(const ImVec4& lhs, const ImVec4& rhs)
{
    return ImVec4(lhs.x + rhs.x, lhs.y + rhs.y, lhs.z + rhs.z, lhs.w + rhs.w);
}
static inline ImVec4 operator*(const ImVec4& lhs, const float rhs)
{
    return ImVec4(lhs.x * rhs, lhs.y * rhs, lhs.z * rhs, lhs.w * rhs);
}
static inline ImVec4 operator/(const ImVec4& lhs, const float rhs)
{
    return ImVec4(lhs.x / rhs, lhs.y / rhs, lhs.z / rhs, lhs.w / rhs);
}
static inline ImVec4 operator*(const ImVec4& lhs, const ImVec4& rhs)
{
    return ImVec4(lhs.x * rhs.x, lhs.y * rhs.y, lhs.z * rhs.z, lhs.w * rhs.w);
}
static inline ImVec4 operator/(const ImVec4& lhs, const ImVec4& rhs)
{
    return ImVec4(lhs.x / rhs.x, lhs.y / rhs.y, lhs.z / rhs.z, lhs.w / rhs.w);
}
static inline ImVec4& operator+=(ImVec4& lhs, const ImVec4& rhs)
{
    lhs.x += rhs.x;
    lhs.y += rhs.y;
    lhs.z += rhs.z;
    lhs.w += rhs.w;
    return lhs;
}
static inline ImVec4& operator-=(ImVec4& lhs, const ImVec4& rhs)
{
    lhs.x -= rhs.x;
    lhs.y -= rhs.y;
    lhs.z -= rhs.z;
    lhs.w -= rhs.w;
    return lhs;
}
static inline ImVec4& operator*=(ImVec4& lhs, const float rhs)
{
    lhs.x *= rhs;
    lhs.y *= rhs;
    return lhs;
}
static inline ImVec4& operator/=(ImVec4& lhs, const float rhs)
{
    lhs.x /= rhs;
    lhs.y /= rhs;
    return lhs;
}

