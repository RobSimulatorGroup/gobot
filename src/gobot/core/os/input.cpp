/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * This file is created by Qiqi Wu, 23-2-8
 * SPDX-License-Identifier: Apache-2.0
 */

#include "gobot/core/os/input.hpp"
#include "gobot/error_macros.hpp"

#include <algorithm>
#include <cctype>
#include <magic_enum.hpp>
#include <string>
#include <string_view>

namespace gobot {

namespace {

std::string NormalizeKeyName(std::string_view key_name) {
    std::string normalized;
    normalized.reserve(key_name.size());
    for (char c : key_name) {
        if (c == '_' || c == '-' || std::isspace(static_cast<unsigned char>(c))) {
            continue;
        }
        normalized.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
    }
    return normalized;
}

} // namespace

Input *Input::s_singleton = nullptr;

Input::Input()
{
    s_singleton = this;
    Reset();

    event_connections_.push_back(Event::SubscribeScoped(EventType::KeyPressed, [this](const Event& event) {
        this->OnKeyPressed(dynamic_cast<const KeyPressedEvent&>(event));
    }));
    event_connections_.push_back(Event::SubscribeScoped(EventType::KeyReleased, [this](const Event& event) {
        this->OnKeyReleased(dynamic_cast<const KeyReleasedEvent&>(event));
    }));
    event_connections_.push_back(Event::SubscribeScoped(EventType::MouseButtonPressed, [this](const Event& event) {
        this->OnMousePressed(dynamic_cast<const MouseButtonPressedEvent&>(event));
    }));
    event_connections_.push_back(Event::SubscribeScoped(EventType::MouseButtonReleased, [this](const Event& event) {
        this->OnMouseReleased(dynamic_cast<const MouseButtonReleasedEvent&>(event));
    }));
    event_connections_.push_back(Event::SubscribeScoped(EventType::MouseScrolled, [this](const Event& event) {
        this->OnMouseScrolled(dynamic_cast<const MouseScrolledEvent&>(event));
    }));
    event_connections_.push_back(Event::SubscribeScoped(EventType::MouseMoved, [this](const Event& event) {
        this->OnMouseMoved(dynamic_cast<const MouseMovedEvent&>(event));
    }));
    event_connections_.push_back(Event::SubscribeScoped(EventType::MouseEnter, [this](const Event& event) {
        this->OnMouseEnter(dynamic_cast<const MouseEnterEvent&>(event));
    }));
    event_connections_.push_back(Event::SubscribeScoped(EventType::MouseLeave, [this](const Event& event) {
        this->OnMouseLeave(dynamic_cast<const MouseLeaveEvent&>(event));
    }));
}

Input::~Input() {
    event_connections_.clear();
    if (s_singleton == this) {
        s_singleton = nullptr;
    }
}

void Input::Reset()
{
    memset(key_pressed_, 0, static_cast<KeyCodeUInt>(KeyCode::KeyCodeMaxNum));
    memset(key_held_, 0, static_cast<KeyCodeUInt>(KeyCode::KeyCodeMaxNum));

    memset(mouse_clicked_, 0, static_cast<MouseButtonUInt>(MouseButton::ButtonMaxNum));
    for (std::size_t i = 0; i < static_cast<std::size_t>(MouseButton::ButtonMaxNum); ++i) {
        mouse_pressed_position_[i] = Vector2i::Zero();
        mouse_drag_max_distance_sqr_[i] = 0.0f;
        mouse_press_seq_[i] = 0;
    }

    mouse_on_screen_ = true;
    control_focus_ = false;
    scroll_offset_  = 0.0f;
}

void Input::ResetPressed()
{
    memset(key_pressed_, 0, static_cast<KeyCodeUInt>(KeyCode::KeyCodeMaxNum));
    memset(mouse_clicked_, 0, static_cast<MouseButtonUInt>(MouseButton::ButtonMaxNum));
    scroll_offset_ = 0.0f;
}

bool Input::OnKeyPressed(const KeyPressedEvent& e)
{
    if (e.GetKeyCode() == KeyCode::Escape && control_focus_) {
        SetControlFocus(false);
    }
    SetKeyPressed(e.GetKeyCode(), e.GetRepeatCount() < 1);
    SetKeyHeld(e.GetKeyCode(), true);
    return false;
}

bool Input::OnKeyReleased(const KeyReleasedEvent& e)
{
    SetKeyPressed(e.GetKeyCode(), false);
    SetKeyHeld(e.GetKeyCode(), false);
    return false;
}

bool Input::OnMousePressed(const MouseButtonPressedEvent& e)
{
    const auto button_idx = static_cast<MouseButtonUInt>(e.GetMouseButton());
    if (button_idx < static_cast<MouseButtonUInt>(MouseButton::ButtonMaxNum)) {
        mouse_pressed_position_[button_idx] = mouse_position_;
        mouse_drag_max_distance_sqr_[button_idx] = 0.0f;
        ++mouse_press_seq_[button_idx];
    }
    SetMouseClicked(e.GetMouseButton(),
                    e.GetMouseButtonClickMode() == MouseButtonClickMode::Single ? MouseClickedState::SingleClicked :
                                                                                  MouseClickedState::DoubleClicked);
    return false;
}

bool Input::OnMouseReleased(const MouseButtonReleasedEvent& e)
{
    SetMouseClicked(e.GetMouseButton(), MouseClickedState::None);
    return false;
}

bool Input::OnMouseScrolled(const MouseScrolledEvent& e)
{
    SetScrollOffset(GetScrollOffset() + e.GetYOffset());
    return false;
}

bool Input::OnMouseMoved(const MouseMovedEvent& e)
{
    mouse_position_.x() = e.GetX();
    mouse_position_.y() = e.GetY();
    for (std::size_t i = 0; i < static_cast<std::size_t>(MouseButton::ButtonMaxNum); ++i) {
        if (mouse_clicked_[i] != MouseClickedState::None) {
            const float dist_sqr = static_cast<float>((mouse_position_ - mouse_pressed_position_[i]).squaredNorm());
            mouse_drag_max_distance_sqr_[i] = std::max(mouse_drag_max_distance_sqr_[i], dist_sqr);
        }
    }
    return false;
}

bool Input::OnMouseEnter(const MouseEnterEvent& e)
{
    return false;
}

bool Input::OnMouseLeave(const MouseLeaveEvent& e)
{
    return false;
}


Input* Input::GetInstance() {
    ERR_FAIL_COND_V_MSG(s_singleton == nullptr, nullptr, "Must call this after initialize Input");
    return s_singleton;
}

Input* Input::GetInstanceOrNull() {
    return s_singleton;
}

void Input::SetMouseMode(MouseMode p_mode) {
    mouse_mode_ = p_mode;
}

MouseMode Input::GetMouseMode() const {
    return mouse_mode_;
}

bool Input::IsKeyPressedByName(const std::string& key_name) const {
    if (!control_focus_) {
        return false;
    }
    KeyCode key_code = KeyCode::Unknown;
    if (!TryParseKeyName(key_name, key_code)) {
        return false;
    }
    return GetKeyPressed(key_code);
}

bool Input::IsKeyHeldByName(const std::string& key_name) const {
    if (!control_focus_) {
        return false;
    }
    KeyCode key_code = KeyCode::Unknown;
    if (!TryParseKeyName(key_name, key_code)) {
        return false;
    }
    return GetKeyHeld(key_code);
}

bool Input::TryParseKeyName(const std::string& key_name, KeyCode& key_code) {
    const std::string normalized = NormalizeKeyName(key_name);
    for (KeyCode candidate : magic_enum::enum_values<KeyCode>()) {
        if (NormalizeKeyName(magic_enum::enum_name(candidate)) == normalized) {
            key_code = candidate;
            return true;
        }
    }
    return false;
}

void Input::SetControlFocus(bool focused) {
    if (control_focus_ == focused) {
        return;
    }
    control_focus_ = focused;
    ResetPressed();
}

void Input::SetKeyPressed(KeyCode key, bool pressed) {
    key_pressed_[KeyCodeUInt(key)] = pressed;
}

void Input::SetKeyHeld(KeyCode key, bool held) {
    key_held_[KeyCodeUInt(key)] = held;
}

void Input::SetMouseClicked(MouseButton key, MouseClickedState clicked) {
    mouse_clicked_[MouseButtonUInt(key)] = clicked;
}

void Input::SetScrollOffset(float offset) {
    scroll_offset_ = offset;
}



}
