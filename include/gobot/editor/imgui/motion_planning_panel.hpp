/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "gobot/scene/imgui_window.hpp"

#include <string>

namespace gobot {

class GOBOT_EXPORT MotionPlanningPanel : public ImGuiWindow {
    GOBCLASS(MotionPlanningPanel, ImGuiWindow)
public:
    MotionPlanningPanel();

    void OnImGuiContent() override;

private:
    std::string last_action_note_;
    int curve_channel_ = 0;          // 0=Pos, 1=Vel, 2=Acc, 3=Jerk, 4=Clearance
    int selected_joint_filter_ = -1; // -1=All, >=0 single joint index
};

} // namespace gobot
