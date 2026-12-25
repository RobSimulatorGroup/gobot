/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "gobot/physics/physics_types.hpp"
#include "gobot/scene/imgui_window.hpp"

namespace gobot {

class SimulationServer;

class GOBOT_EXPORT PhysicsPanel : public ImGuiWindow {
    GOBCLASS(PhysicsPanel, ImGuiWindow)

public:
    PhysicsPanel();

    ~PhysicsPanel() override = default;

    void OnImGuiContent() override;

    static void DrawDebugVisualizationControls(SimulationServer* simulation);

    [[nodiscard]] PhysicsBackendType GetSelectedBackend() const noexcept { return selected_backend_; }
    [[nodiscard]] PhysicsBackendType GetDisplayedBackend() const noexcept { return displayed_backend_; }
    [[nodiscard]] bool IsFixedTimeStepLocked() const noexcept { return fixed_time_step_locked_; }

private:
    PhysicsBackendType selected_backend_{PhysicsBackendType::MuJoCoCpu};
    PhysicsBackendType displayed_backend_{PhysicsBackendType::MuJoCoCpu};
    bool fixed_time_step_locked_{false};
};

} // namespace gobot
