/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * This file is created by Qiqi Wu, 23-2-7
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "gobot/core/object.hpp"
#include "gobot/core/os/keycodes.hpp"
#include "gobot/core/os/mouse_button.hpp"
#include "gobot/core/events/event.hpp"
#include "gobot/core/events/key_event.hpp"
#include "gobot/core/events/mouse_event.hpp"
#include "gobot/core/math/matrix.hpp"
#include <gobot_export.h>

#include "Eigen/Dense"

#include <string>
#include <mutex>

namespace gobot {

enum class MouseMode
{
    Visible,
    Hidden,
    Captured
};

enum class MouseClickedState {
    None = 0,
    SingleClicked,
    DoubleClicked
};

class GOBOT_EXPORT Input : public Object {
    GOBCLASS(Input, Object);

public:
    using KeyCodeUInt = std::underlying_type_t<KeyCode>;
    using MouseButtonUInt = std::underlying_type_t<MouseButton>;

    Input();

    ~Input() override;

    void Reset();

    void ResetPressed();

    static Input* GetInstance();

    static Input* GetInstanceOrNull();

    FORCE_INLINE const Eigen::Vector2i& GetMousePosition() const { return mouse_position_; }

    FORCE_INLINE const Vector2i& GetMousePressedPosition(MouseButton mouse_button) const {
        return mouse_pressed_position_[MouseButtonUInt(mouse_button)];
    }

    FORCE_INLINE float GetMouseDragMaxDistanceSqr(MouseButton mouse_button) const {
        return mouse_drag_max_distance_sqr_[MouseButtonUInt(mouse_button)];
    }

    FORCE_INLINE std::uint64_t GetMousePressSeq(MouseButton mouse_button) const {
        return mouse_press_seq_[MouseButtonUInt(mouse_button)];
    }

    FORCE_INLINE MouseClickedState GetMouseClickedState(MouseButton mouse_button) const {
        return mouse_clicked_[MouseButtonUInt(mouse_button)];
    }

    void SetMouseMode(MouseMode mode);

    MouseMode GetMouseMode() const;

    FORCE_INLINE bool GetKeyPressed(KeyCode key_code) const { return key_pressed_[KeyCodeUInt(key_code)]; }

    FORCE_INLINE bool GetKeyHeld(KeyCode key_code) const { return key_held_[KeyCodeUInt(key_code)]; }

    bool IsKeyPressedByName(const std::string& key_name) const;

    bool IsKeyHeldByName(const std::string& key_name) const;

    static bool TryParseKeyName(const std::string& key_name, KeyCode& key_code);

    bool HasControlFocus() const { return control_focus_; }

    void SetControlFocus(bool focused);

    FORCE_INLINE float GetScrollOffset() const { return scroll_offset_; }

    void SetScrollOffset(float offset);

private:
    FORCE_INLINE void SetKeyPressed(KeyCode key, bool pressed);

    FORCE_INLINE void SetKeyHeld(KeyCode key, bool held);

    void SetMouseClicked(MouseButton key, MouseClickedState clicked);

private:
    bool OnKeyPressed(const KeyPressedEvent& e);

    bool OnKeyReleased(const KeyReleasedEvent& e);

    bool OnMousePressed(const MouseButtonPressedEvent& e);

    bool OnMouseReleased(const MouseButtonReleasedEvent& e);

    bool OnMouseScrolled(const MouseScrolledEvent& e);

    bool OnMouseMoved(const MouseMovedEvent& e);

    bool OnMouseEnter(const MouseEnterEvent& e);

    bool OnMouseLeave(const MouseLeaveEvent& e);

private:

    static Input* s_singleton;

    mutable std::mutex mutex_;

    bool key_pressed_[static_cast<KeyCodeUInt>(KeyCode::KeyCodeMaxNum)]{};
    bool key_held_[static_cast<KeyCodeUInt>(KeyCode::KeyCodeMaxNum)]{};

    MouseClickedState mouse_clicked_[static_cast<MouseButtonUInt>(MouseButton::ButtonMaxNum)]{};

    float scroll_offset_{0.0f};

    bool mouse_on_screen_{true};
    MouseMode mouse_mode_{MouseMode::Visible};
    bool control_focus_{false};

    Vector2i mouse_position_{0.0, 0.0};
    Vector2i mouse_pressed_position_[static_cast<MouseButtonUInt>(MouseButton::ButtonMaxNum)]{};
    float mouse_drag_max_distance_sqr_[static_cast<MouseButtonUInt>(MouseButton::ButtonMaxNum)]{};
    std::uint64_t mouse_press_seq_[static_cast<MouseButtonUInt>(MouseButton::ButtonMaxNum)]{};
    std::vector<Event::Connection> event_connections_;
};

}
