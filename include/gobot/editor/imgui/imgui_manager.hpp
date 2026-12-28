/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * This file is created by Qiqi Wu, 23-3-8
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <filesystem>
#include <string>

#include "gobot/core/object.hpp"
#include "gobot/rendering/imgui_renderer.hpp"

namespace gobot {

class WindowInterface;

class GOBOT_EXPORT ImGuiManager : public Object {
    GOBCLASS(ImGuiManager, Object)
public:
    explicit ImGuiManager(WindowInterface* host_window = nullptr);

    ~ImGuiManager();

    static ImGuiManager* GetInstance();

    void BeginFrame();

    void EndFrame();

    [[nodiscard]] float GetUIScale() const { return ui_scale_; }

    [[nodiscard]] bool IsHeadless() const { return host_window_ == nullptr; }

    [[nodiscard]] bool IsOsFloatingViewportsEnabled() const { return os_floating_viewports_enabled_; }

    void SetOsFloatingViewportsEnabled(bool enabled);

    static void ApplyOsFloatingViewportsConfig(bool enabled);

    static bool IsOsFloatingViewportsEnabledByDefault() { return false; }

    static std::filesystem::path ResolveConfigDirectory();

    static std::string ResolveDefaultImGuiIniPath();

private:
    void SetImGuiStyle();

    void AddIconFont();

    float DetectUIScale() const;

private:
    static ImGuiManager* s_singleton;

    WindowInterface* host_window_{nullptr};
    std::unique_ptr<ImGuiRenderer> imgui_renderer_{nullptr};
    std::string ini_filename_storage_;

    float font_size_;
    float ui_scale_ = 1.0f;
    bool os_floating_viewports_enabled_{false};
};

}
