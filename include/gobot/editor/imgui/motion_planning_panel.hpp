/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "gobot/editor/trajectory_execution_session.hpp"
#include "gobot/scene/imgui_window.hpp"

#include <string>

namespace gobot {

struct MotionPlanningPanelExecutionUiState {
    bool available = false;
    bool can_execute = false;
    bool can_stop = false;
    bool can_restart = false;
    bool restart_pending = false;
    bool showing_active_execution = false;
    bool showing_telemetry_plot = false;
    std::size_t telemetry_sample_count = 0;
    std::size_t telemetry_plot_stride = 1;
    std::size_t telemetry_saturation_sample_count = 0;
    std::size_t telemetry_contact_sample_count = 0;
    std::size_t telemetry_drawn_saturation_markers = 0;
    std::size_t telemetry_drawn_contact_markers = 0;
    TrajectoryExecutionState observed_state = TrajectoryExecutionState::Idle;
    std::string disabled_execute_reason;
};

class GOBOT_EXPORT MotionPlanningPanel : public ImGuiWindow {
    GOBCLASS(MotionPlanningPanel, ImGuiWindow)
public:
    MotionPlanningPanel();

    void OnImGuiContent() override;

    [[nodiscard]] const MotionPlanningPanelExecutionUiState& GetExecutionUiState() const noexcept {
        return execution_ui_state_;
    }

    void SetExecutionTelemetryChannel(int channel) noexcept { exec_telemetry_channel_ = channel; }
    [[nodiscard]] int GetExecutionTelemetryChannel() const noexcept { return exec_telemetry_channel_; }
    void SetExecutionTelemetryJointIndex(int index) noexcept { exec_telemetry_joint_idx_ = index; }
    [[nodiscard]] int GetExecutionTelemetryJointIndex() const noexcept { return exec_telemetry_joint_idx_; }

private:
    std::string last_action_note_;
    int curve_channel_ = 0;            // 0=Pos, 1=Vel, 2=Acc, 3=Jerk, 4=Clearance
    int selected_joint_filter_ = -1;   // -1=All, >=0 single joint index
    int exec_telemetry_channel_ = 0;   // 0=Joint Err, 1=EE Err, 2=Joint Track, 3=Effort
    int exec_telemetry_joint_idx_ = 0; // joint index for Joint Track / Effort
    MotionPlanningPanelExecutionUiState execution_ui_state_;
};

} // namespace gobot
