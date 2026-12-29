/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "gobot/editor/imgui/physics_panel.hpp"

#include <algorithm>
#include <cmath>
#include <string>
#include <map>
#include <vector>

#include "gobot/core/registration.hpp"
#include "gobot/editor/editor.hpp"
#include "gobot/editor/trajectory_execution_session.hpp"
#include "gobot/physics/physics_server.hpp"
#include "gobot/scene/node_3d.hpp"
#include "gobot/simulation/simulation_server.hpp"
#include "imgui.h"
#include "imgui_extension/icon_fonts/icons_material_design_icons.h"

namespace gobot {
namespace {

const char* BackendTypeLabel(PhysicsBackendType backend_type) {
    switch (backend_type) {
        case PhysicsBackendType::Null:
            return "Null";
        case PhysicsBackendType::MuJoCoCpu:
            return "MuJoCo CPU";
    }
    return "Unknown";
}

std::vector<PhysicsBackendInfo> GetBackendInfos() {
    if (PhysicsServer::HasInstance()) {
        return PhysicsServer::GetInstance()->GetBackendInfos();
    }
    return PhysicsServer::GetBackendInfos();
}

PhysicsBackendInfo GetBackendInfo(PhysicsBackendType backend_type) {
    if (PhysicsServer::HasInstance()) {
        return PhysicsServer::GetInstance()->GetBackendInfo(backend_type);
    }
    return PhysicsServer::GetBackendInfo(backend_type);
}

void DrawStatusText(bool ok, const char* available_text, const char* unavailable_text) {
    const ImVec4 color = ok ? ImVec4(0.35f, 0.85f, 0.35f, 1.0f)
                            : ImVec4(0.95f, 0.35f, 0.35f, 1.0f);
    ImGui::TextColored(color, "%s", ok ? available_text : unavailable_text);
}

float CalcButtonWidth(const char* label) {
    return ImGui::CalcTextSize(label, nullptr, true).x + ImGui::GetStyle().FramePadding.x * 2.0f;
}

float EffectivePhysicsPanelUIScale() {
    if (const Editor* editor = Editor::GetInstanceOrNull(); editor != nullptr) {
        return editor->GetEffectiveUIScale();
    }
    return std::clamp(ImGui::GetFontSize() / 18.0f, 0.75f, 4.0f);
}

bool ShouldStackLabeledControl(const char* label, float min_input_dp, float* out_inline_input_w) {
    const float ui_scale = EffectivePhysicsPanelUIScale();
    const ImGuiStyle& style = ImGui::GetStyle();
    const float avail_w = std::max(1.0f, ImGui::GetContentRegionAvail().x);
    const float label_w = ImGui::CalcTextSize(label, nullptr, true).x;
    const float scrollbar_pad = 6.0f * ui_scale;
    const float inline_w = avail_w - label_w - style.ItemInnerSpacing.x - scrollbar_pad;
    if (inline_w >= min_input_dp * ui_scale) {
        if (out_inline_input_w != nullptr) {
            *out_inline_input_w = inline_w;
        }
        return false;
    }
    return true;
}

bool DrawResponsiveInputDouble(const char* label,
                               const char* hidden_id,
                               double* value,
                               double step,
                               double step_fast,
                               const char* format) {
    float inline_w = 0.0f;
    if (ShouldStackLabeledControl(label, 124.0f, &inline_w)) {
        ImGui::TextUnformatted(label);
        ImGui::SetNextItemWidth(-1.0f);
        return ImGui::InputDouble(hidden_id, value, step, step_fast, format);
    }
    ImGui::SetNextItemWidth(inline_w);
    return ImGui::InputDouble(label, value, step, step_fast, format);
}

bool DrawResponsiveInputInt(const char* label,
                            const char* hidden_id,
                            int* value,
                            int step,
                            int step_fast) {
    float inline_w = 0.0f;
    if (ShouldStackLabeledControl(label, 112.0f, &inline_w)) {
        ImGui::TextUnformatted(label);
        ImGui::SetNextItemWidth(-1.0f);
        return ImGui::InputInt(hidden_id, value, step, step_fast);
    }
    ImGui::SetNextItemWidth(inline_w);
    return ImGui::InputInt(label, value, step, step_fast);
}

void SameLineIfFitsScreen(float row_start_screen_x, float row_right_screen_x, float next_item_w) {
    const float spacing_x = ImGui::GetStyle().ItemSpacing.x;
    const float cur_right = ImGui::GetItemRectMax().x;
    if (cur_right > row_start_screen_x && cur_right + spacing_x + next_item_w <= row_right_screen_x) {
        ImGui::SameLine();
    }
}

void DrawTimingControls(SimulationServer* simulation,
                        bool lock_provider_timing,
                        bool lock_trajectory_fixed_dt) {
    const bool lock_fixed_dt = lock_provider_timing || lock_trajectory_fixed_dt;
    if (lock_fixed_dt) {
        ImGui::BeginDisabled();
    }
    const RealType fixed_time_step = simulation->GetFixedTimeStep();
    double physics_hz = fixed_time_step > 0.0 ? 1.0 / static_cast<double>(fixed_time_step) : 0.0;
    physics_hz = std::clamp(physics_hz, 1.0, 2000.0);
    if (DrawResponsiveInputDouble("Physics Hz", "##PhysicsHz", &physics_hz, 1.0, 10.0, "%.3f")) {
        if (physics_hz > 0.0 && std::isfinite(physics_hz)) {
            simulation->SetFixedTimeStep(static_cast<RealType>(1.0 / physics_hz));
        }
    }
    if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)) {
        ImGui::SetTooltip(lock_provider_timing
                                  ? "Physics Hz is owned by the active external provider"
                                  : (lock_trajectory_fixed_dt
                                             ? "Physics Hz is locked while trajectory execution is active"
                                             : "Fixed physics tick rate. Higher values run more simulation ticks per second."));
    }

    double fixed_dt = static_cast<double>(simulation->GetFixedTimeStep());
    if (DrawResponsiveInputDouble("Fixed dt", "##FixedDt", &fixed_dt, 0.0001, 0.001, "%.6f")) {
        if (fixed_dt > 0.0 && std::isfinite(fixed_dt)) {
            simulation->SetFixedTimeStep(static_cast<RealType>(fixed_dt));
        }
    }
    if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)) {
        ImGui::SetTooltip(lock_provider_timing
                                  ? "Fixed dt is owned by the active external provider"
                                  : (lock_trajectory_fixed_dt
                                             ? "Fixed dt is locked while trajectory execution is active"
                                             : "Seconds per physics tick. This is the inverse of Physics Hz."));
    }
    if (lock_fixed_dt) {
        ImGui::EndDisabled();
    }

    double time_scale = static_cast<double>(simulation->GetTimeScale());
    if (DrawResponsiveInputDouble("Time scale", "##TimeScale", &time_scale, 0.05, 0.25, "%.3f")) {
        if (time_scale >= 0.0 && std::isfinite(time_scale)) {
            simulation->SetTimeScale(static_cast<RealType>(time_scale));
        }
    }

    if (lock_provider_timing) {
        ImGui::BeginDisabled();
    }
    int max_sub_steps = simulation->GetMaxSubSteps();
    if (DrawResponsiveInputInt("Max substeps", "##MaxSubsteps", &max_sub_steps, 1, 4)) {
        simulation->SetMaxSubSteps(std::max(1, max_sub_steps));
    }
    if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)) {
        ImGui::SetTooltip(lock_provider_timing
                                  ? "Max substeps is owned by the active external provider"
                                  : "Maximum physics ticks allowed during one editor frame.");
    }
    if (lock_provider_timing) {
        ImGui::EndDisabled();
    }

    const float render_fps = ImGui::GetIO().Framerate;
    const double expected_ticks_per_render =
            render_fps > 0.0f && simulation->GetFixedTimeStep() > 0.0
                    ? static_cast<double>(simulation->GetTimeScale()) /
                              (static_cast<double>(render_fps) * static_cast<double>(simulation->GetFixedTimeStep()))
                    : 0.0;
    ImGui::Text("Render FPS: %.1f", static_cast<double>(render_fps));
    ImGui::TextWrapped("Physics ticks / render: last %d, expected %.2f",
                       simulation->GetLastStepCount(),
                       expected_ticks_per_render);
    ImGui::Text("Accumulator: %.6f", static_cast<double>(simulation->GetAccumulator()));
}

const char* JointControlModeLabel(PhysicsJointControlMode mode) {
    switch (mode) {
        case PhysicsJointControlMode::Passive:
            return "Passive";
        case PhysicsJointControlMode::Position:
            return "Position";
        case PhysicsJointControlMode::Velocity:
            return "Velocity";
        case PhysicsJointControlMode::Effort:
            return "Effort";
    }
    return "Unknown";
}

} // namespace

PhysicsPanel::PhysicsPanel() {
    SetName("PhysicsPanel");
    SetImGuiWindow(ICON_MDI_COGS " Physics", "physics");
}

void PhysicsPanel::DrawDebugVisualizationControls(SimulationServer* simulation) {
    if (simulation == nullptr) {
        return;
    }
    const PhysicsWorldSettings& settings = simulation->GetConfiguredPhysicsSettings();
    bool draw_contacts = settings.debug_draw_contacts;
    bool draw_contact_forces = settings.debug_draw_contact_forces;
    double force_scale = static_cast<double>(settings.debug_contact_force_scale);
    double max_force_length = static_cast<double>(settings.debug_contact_force_max_length);
    bool changed = false;

    if (ImGui::Checkbox(ICON_MDI_CROSSHAIRS " Contact points / normals", &draw_contacts)) {
        changed = true;
    }
    if (ImGui::IsItemHovered()) {
        ImGui::SetTooltip("Draw contact crosses and blue normal directions. Normals are geometric directions, not force magnitudes.");
    }

    if (ImGui::Checkbox(ICON_MDI_AXIS_ARROW " Contact force arrows", &draw_contact_forces)) {
        changed = true;
    }
    if (ImGui::IsItemHovered()) {
        ImGui::SetTooltip("Draw red solver force arrows. Force arrows encode direction and magnitude, including friction components when available.");
    }

    double next_force_scale = force_scale;
    if (DrawResponsiveInputDouble("Force scale", "##ForceScale", &next_force_scale, 0.005, 0.02, "%.4f")) {
        if (next_force_scale >= 0.0 && std::isfinite(next_force_scale)) {
            force_scale = next_force_scale;
            changed = true;
        }
    }
    if (ImGui::IsItemHovered()) {
        ImGui::SetTooltip("Scales the red contact force arrows only; it does not change simulation forces.");
    }

    double next_max_force_length = max_force_length;
    if (DrawResponsiveInputDouble("Max force length", "##MaxForceLength", &next_max_force_length, 0.05, 0.2, "%.3f")) {
        if (next_max_force_length >= 0.0 && std::isfinite(next_max_force_length)) {
            max_force_length = next_max_force_length;
            changed = true;
        }
    }
    if (ImGui::IsItemHovered()) {
        ImGui::SetTooltip("Caps the red contact force arrow length so large impulses remain readable.");
    }

    if (changed) {
        simulation->SetDebugVisualizationSettings(
                draw_contacts,
                draw_contact_forces,
                static_cast<RealType>(force_scale),
                static_cast<RealType>(max_force_length));
    }
}

void PhysicsPanel::OnImGuiContent() {
    SimulationServer* simulation = SimulationServer::HasInstance()
                                           ? SimulationServer::GetInstance()
                                           : nullptr;
    if (simulation == nullptr) {
        ImGui::TextColored(ImVec4(0.95f, 0.35f, 0.35f, 1.0f),
                           "SimulationServer is not initialized.");
        return;
    }

    const bool has_active_session = simulation->HasActiveSession();
    const bool external_session = simulation->HasExternalSession();
    Editor* editor = Editor::GetInstanceOrNull();
    const bool reset_pending =
            editor != nullptr &&
            (editor->HasPendingDeferredPlayReset() || editor->IsTrajectoryExecutionRestartPending());
    const bool script_session_running = editor != nullptr && editor->IsPlayActiveOrResetPending();
    const TrajectoryExecutionSession* trajectory_execution =
            editor != nullptr ? editor->GetTrajectoryExecutionSession() : nullptr;
    const bool trajectory_execution_active =
            trajectory_execution != nullptr && trajectory_execution->IsActive();
    fixed_time_step_locked_ = external_session || trajectory_execution_active;
    const PhysicsBackendType active_backend = simulation->GetBackendType();
    if (!has_active_session && !script_session_running) {
        // Keep the idle UI selection aligned read-only with SimulationServer; passive redraws
        // never mutate SimulationServer::SetBackendType().
        selected_backend_ = active_backend;
    }
    displayed_backend_ =
            (has_active_session || script_session_running) ? active_backend : selected_backend_;

    const std::vector<PhysicsBackendInfo> backend_infos = GetBackendInfos();
    const PhysicsBackendInfo displayed_info = GetBackendInfo(displayed_backend_);
    const PhysicsBackendInfo selected_info = GetBackendInfo(selected_backend_);
    const ExternalSessionDiagnostics& external = simulation->GetExternalSessionDiagnostics();
    const char* backend_label =
            external_session && !external.provider_name.empty()
                    ? external.provider_name.c_str()
                    : BackendTypeLabel(displayed_backend_);

    const float backend_row_start_x = ImGui::GetCursorScreenPos().x;
    const float backend_row_right_x = backend_row_start_x + std::max(1.0f, ImGui::GetContentRegionAvail().x);
    float backend_inline_w = 0.0f;
    const bool stack_backend_label = ShouldStackLabeledControl("Backend", 104.0f, &backend_inline_w);
    if (script_session_running) {
        ImGui::BeginDisabled();
    }
    if (stack_backend_label) {
        ImGui::TextUnformatted("Backend");
        ImGui::SetNextItemWidth(-1.0f);
    } else {
        ImGui::SetNextItemWidth(backend_inline_w);
    }
    if (ImGui::BeginCombo(stack_backend_label ? "##BackendCombo" : "Backend", backend_label)) {
        for (const PhysicsBackendInfo& info : backend_infos) {
            const bool selected = info.type == displayed_backend_;
            std::string label = info.name;
            if (!info.available) {
                label += " (Unavailable)";
            }

            if (ImGui::Selectable(label.c_str(), selected)) {
                if (editor != nullptr) {
                    editor->StopScenePlaySession();
                }
                selected_backend_ = info.type;
                displayed_backend_ = info.type;
                simulation->SetBackendType(selected_backend_);
                simulation->ClearWorld();
            }

            if (selected) {
                ImGui::SetItemDefaultFocus();
            }
        }
        ImGui::EndCombo();
    }
    if (script_session_running) {
        ImGui::EndDisabled();
        if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)) {
            ImGui::SetTooltip("Stop scene playback before changing physics backend");
        }
    }

    const bool backend_ok = external_session || displayed_info.available;
    SameLineIfFitsScreen(backend_row_start_x,
                         backend_row_right_x,
                         ImGui::CalcTextSize(backend_ok ? "Available" : "Unavailable").x);
    DrawStatusText(backend_ok, "Available", "Unavailable");

    if (external_session) {
        ImGui::TextWrapped("%s", external.status.empty() ? "External provider active" : external.status.c_str());
    } else {
        ImGui::TextWrapped("%s", displayed_info.status.c_str());
    }
    ImGui::Separator();

    const bool has_world = simulation->HasWorld();
    DrawStatusText(external_session || simulation->IsWorldReady(),
                   simulation->HasExternalSession() ? "External provider active" : "World built",
                   simulation->IsFaulted() ? "Simulation failed" :
                   simulation->IsWorkerRetiring() ? "Stopping simulation" :
                   has_world ? "Building physics world" : "No simulation session");
    if (external_session) {
        ImGui::Text("Provider: %s", external.provider_name.empty() ? "External" : external.provider_name.c_str());
        ImGui::Text("Device: %s", external.device.empty() ? "-" : external.device.c_str());
        ImGui::Text("Environments: %zu", external.environment_count);
        ImGui::Text("Controlled joints: %zu", external.controlled_joint_count);
        ImGui::TextWrapped("Capacities: %s", external.capacities.empty() ? "{}" : external.capacities.c_str());
        ImGui::TextWrapped("CUDA graph: %s", external.graph_status.empty() ? "Unknown" : external.graph_status.c_str());
        ImGui::TextWrapped("Step latency: %.3f ms last, %.3f ms average",
                           external.last_step_latency_ms,
                           external.average_step_latency_ms);
    }
    if (simulation->IsFaulted()) {
        ImGui::SameLine();
        ImGui::TextColored(ImVec4(0.95f, 0.35f, 0.35f, 1.0f), "Reset required");
    }

    ImGui::Text("Time: %.6f", static_cast<double>(simulation->GetSimulationTime()));
    ImGui::Text("Frame: %llu", static_cast<unsigned long long>(simulation->GetFrameCount()));
    if (ImGui::CollapsingHeader("Timing", ImGuiTreeNodeFlags_DefaultOpen)) {
        DrawTimingControls(simulation, external_session, trajectory_execution_active);
    }
    const Vector3& gravity = simulation->GetPhysicsWorldSettings().gravity;
    ImGui::TextWrapped("Gravity: %.3f, %.3f, %.3f m/s^2",
                       static_cast<double>(gravity.x()),
                       static_cast<double>(gravity.y()),
                       static_cast<double>(gravity.z()));
    const auto physics_frame = simulation->CaptureStateFrame();
    if (ImGui::CollapsingHeader("Debug Visualization")) {
        DrawDebugVisualizationControls(simulation);
        const PhysicsWorldSettings& debug_settings = simulation->GetPhysicsWorldSettings();
        if (simulation->HasExternalSession() && simulation->IsSessionReady() && !physics_frame &&
            (debug_settings.debug_draw_contacts || debug_settings.debug_draw_contact_forces)) {
            ImGui::PushTextWrapPos(0.0f);
            ImGui::TextDisabled("Active external provider does not publish contact snapshots");
            ImGui::PopTextWrapPos();
        }
    }

    if (physics_frame && ImGui::CollapsingHeader("Contact Forces (N)", ImGuiTreeNodeFlags_DefaultOpen)) {
        struct LinkForce { std::size_t contacts{0}; Vector3 force{Vector3::Zero()}; };
        std::map<std::pair<std::string, std::string>, LinkForce> forces;
        for (const auto& contact : physics_frame->state.contacts) {
            auto& value = forces[{contact.robot_name, contact.link_name}];
            ++value.contacts;
            value.force += contact.force;
        }
        ImGui::TextWrapped("Contact entries: %zu | sample %.3f s", physics_frame->state.contacts.size(),
                           static_cast<double>(physics_frame->simulation_time));
        if (forces.empty()) ImGui::TextDisabled("No contacts in this sample");
        for (const auto& [name, value] : forces) {
            ImGui::TextWrapped("%s / %s (%zu)", name.first.c_str(), name.second.c_str(), value.contacts);
            ImGui::TextWrapped("Fx %.1f  Fy %.1f  Fz %.1f | |F| %.1f N",
                               static_cast<double>(value.force.x()), static_cast<double>(value.force.y()),
                               static_cast<double>(value.force.z()), static_cast<double>(value.force.norm()));
        }
    }

    Node* edited_scene_root = editor != nullptr ? editor->GetEditedSceneRoot() : nullptr;
    Node* scene_root = editor != nullptr ? editor->GetActiveSceneRoot() : nullptr;
    const float action_row_start_x = ImGui::GetCursorScreenPos().x;
    const float action_row_right_x = action_row_start_x + std::max(1.0f, ImGui::GetContentRegionAvail().x);
    const bool can_build = scene_root != nullptr && selected_info.available;
    if (!can_build || script_session_running) {
        ImGui::BeginDisabled();
    }
    if (ImGui::Button(ICON_MDI_CUBE_SCAN " Build World")) {
        if (editor != nullptr) {
            editor->StopScene();
            scene_root = editor->GetEditedSceneRoot();
        } else {
            simulation->SetPaused(true);
        }
        simulation->SetBackendType(selected_backend_);
        simulation->BuildWorldFromScene(scene_root);
    }
    if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)) {
        ImGui::SetTooltip("Build a physics world from the active scene");
    }
    if (!can_build || script_session_running) {
        ImGui::EndDisabled();
    }

    const bool traj_blocks_play =
            trajectory_execution_active &&
            (trajectory_execution->IsInitializing() ||
             trajectory_execution->GetState() == TrajectoryExecutionState::Aborted ||
             trajectory_execution->GetState() == TrajectoryExecutionState::Faulted);
    const bool show_play_button = simulation->IsPaused() && !reset_pending;
    const bool can_play_or_stop =
            reset_pending ||
            (scene_root != nullptr && !simulation->IsFaulted() &&
             (!show_play_button || (!simulation->IsWorkerRetiring() && !traj_blocks_play)) &&
             (editor != nullptr || has_active_session || selected_info.available));
    const char* play_or_stop_label = show_play_button ? (ICON_MDI_PLAY " Play") : (ICON_MDI_STOP " Stop");
    SameLineIfFitsScreen(action_row_start_x, action_row_right_x, CalcButtonWidth(play_or_stop_label));
    if (!can_play_or_stop) {
        ImGui::BeginDisabled();
    }
    if (show_play_button) {
        if (ImGui::Button(play_or_stop_label)) {
            if (!simulation->HasActiveSession() &&
                (editor == nullptr || !editor->IsPlayActiveOrResetPending())) {
                simulation->SetBackendType(selected_backend_);
            }
            if (editor != nullptr) {
                editor->PlayScene();
            } else if (scene_root != nullptr) {
                if (!simulation->HasActiveSession()) {
                    simulation->BuildWorldFromScene(scene_root);
                }
                simulation->SetPaused(!simulation->HasActiveSession());
            }
        }
    } else {
        if (ImGui::Button(play_or_stop_label)) {
            if (editor != nullptr) {
                editor->StopScene();
            } else {
                simulation->SetPaused(true);
            }
        }
    }
    if (!can_play_or_stop) {
        ImGui::EndDisabled();
    }

    const char* reset_label = ICON_MDI_RESTART " Reset";
    SameLineIfFitsScreen(action_row_start_x, action_row_right_x, CalcButtonWidth(reset_label));
    const bool can_reset = editor != nullptr
                                   ? editor->GetPlayToolbarState().can_reset
                                   : (has_active_session && !reset_pending);
    if (!can_reset) {
        ImGui::BeginDisabled();
    }
    if (ImGui::Button(reset_label)) {
        if (editor != nullptr) {
            editor->ResetScene();
        } else {
            simulation->Reset();
        }
    }
    if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)) {
        ImGui::SetTooltip("Reset the current physics world or scene playback session");
    }
    if (!can_reset) {
        ImGui::EndDisabled();
    }
    const char* clear_label = ICON_MDI_DELETE " Clear";
    SameLineIfFitsScreen(action_row_start_x, action_row_right_x, CalcButtonWidth(clear_label));
    const bool can_clear = has_active_session || script_session_running;
    if (!can_clear) {
        ImGui::BeginDisabled();
    }
    if (ImGui::Button(clear_label)) {
        if (editor != nullptr) {
            editor->StopScene();
        } else {
            simulation->ClearWorld();
        }
    }
    if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)) {
        ImGui::SetTooltip("Stop playback and remove the current physics world");
    }
    if (!can_clear) {
        ImGui::EndDisabled();
    }

    if (edited_scene_root == nullptr) {
        ImGui::TextColored(ImVec4(0.95f, 0.65f, 0.25f, 1.0f), "No edited scene root.");
    }

    if (editor != nullptr) {
        ImGui::Separator();
        DrawStatusText(script_session_running,
                       reset_pending ? "Scene session resetting" : "Scene session running",
                       "Scene session stopped");
        ImGui::Text("Active scripts: %zu", editor->GetActiveSceneScriptCount());
        if (trajectory_execution_active) {
            ImGui::TextWrapped("Backend, world build, and fixed time step controls are locked while trajectory execution is active.");
        } else if (script_session_running) {
            ImGui::TextWrapped("Backend and world build controls are locked while scripts are driving the runtime scene.");
        }
        const std::string session_error = editor->GetScenePlaySessionLastError();
        if (!session_error.empty()) {
            ImGui::TextColored(ImVec4(0.95f, 0.35f, 0.35f, 1.0f), "Script error:");
            ImGui::TextWrapped("%s", session_error.c_str());
        }
    }

    if (has_world && simulation->GetWorld().IsValid()) {
        const PhysicsSceneState& scene_state = simulation->GetWorld()->GetSceneState();
        ImGui::Separator();
        ImGui::Text("Robots: %zu", scene_state.robots.size());
        ImGui::Text("Links: %zu", scene_state.total_link_count);
        ImGui::Text("Joints: %zu", scene_state.total_joint_count);

        const float ui_scale = EffectivePhysicsPanelUIScale();
        const float cell_pad = ImGui::GetStyle().CellPadding.x * 2.0f + 8.0f * ui_scale;
        const float table_height = std::max(180.0f * ui_scale, ImGui::GetContentRegionAvail().y);
        if (ImGui::BeginTable("PhysicsJointStateTable",
                              6,
                              ImGuiTableFlags_Borders |
                                      ImGuiTableFlags_RowBg |
                                      ImGuiTableFlags_Resizable |
                                      ImGuiTableFlags_ScrollX |
                                      ImGuiTableFlags_ScrollY |
                                      ImGuiTableFlags_SizingFixedFit |
                                      ImGuiTableFlags_NoSavedSettings,
                              ImVec2(0.0f, table_height))) {
            ImGui::TableSetupScrollFreeze(0, 1);
            ImGui::TableSetupColumn("Robot", ImGuiTableColumnFlags_WidthFixed,
                                    std::max(64.0f * ui_scale, ImGui::CalcTextSize("Robot").x + cell_pad));
            ImGui::TableSetupColumn("Joint", ImGuiTableColumnFlags_WidthFixed,
                                    std::max(108.0f * ui_scale, ImGui::CalcTextSize("joint_name_00").x + cell_pad));
            ImGui::TableSetupColumn("Position", ImGuiTableColumnFlags_WidthFixed,
                                    std::max(84.0f * ui_scale, ImGui::CalcTextSize("-0.000000").x + cell_pad));
            ImGui::TableSetupColumn("Velocity", ImGuiTableColumnFlags_WidthFixed,
                                    std::max(84.0f * ui_scale, ImGui::CalcTextSize("-0.000000").x + cell_pad));
            ImGui::TableSetupColumn("Control", ImGuiTableColumnFlags_WidthFixed,
                                    std::max(72.0f * ui_scale, ImGui::CalcTextSize("Position").x + cell_pad));
            ImGui::TableSetupColumn("Target", ImGuiTableColumnFlags_WidthFixed,
                                    std::max(84.0f * ui_scale, ImGui::CalcTextSize("-0.000000").x + cell_pad));
            ImGui::TableHeadersRow();

            for (const PhysicsRobotState& robot_state : scene_state.robots) {
                for (const PhysicsJointState& joint_state : robot_state.joints) {
                    ImGui::TableNextRow();
                    ImGui::TableSetColumnIndex(0);
                    ImGui::TextUnformatted(robot_state.name.c_str());
                    ImGui::TableSetColumnIndex(1);
                    ImGui::TextUnformatted(joint_state.joint_name.c_str());
                    ImGui::TableSetColumnIndex(2);
                    ImGui::Text("%.6f", static_cast<double>(joint_state.position));
                    ImGui::TableSetColumnIndex(3);
                    ImGui::Text("%.6f", static_cast<double>(joint_state.velocity));
                    ImGui::TableSetColumnIndex(4);
                    ImGui::TextUnformatted(JointControlModeLabel(joint_state.control_mode));
                    ImGui::TableSetColumnIndex(5);
                    switch (joint_state.control_mode) {
                        case PhysicsJointControlMode::Position:
                            ImGui::Text("%.6f", static_cast<double>(joint_state.target_position));
                            break;
                        case PhysicsJointControlMode::Velocity:
                            ImGui::Text("%.6f", static_cast<double>(joint_state.target_velocity));
                            break;
                        case PhysicsJointControlMode::Effort:
                            ImGui::Text("%.6f", static_cast<double>(joint_state.target_effort));
                            break;
                        case PhysicsJointControlMode::Passive:
                            ImGui::TextUnformatted("-");
                            break;
                    }
                }
            }

            ImGui::EndTable();
        }
    }

    const std::string& last_error = simulation->GetLastError();
    if (!last_error.empty()) {
        ImGui::Separator();
        ImGui::TextColored(ImVec4(0.95f, 0.35f, 0.35f, 1.0f), "Last error:");
        ImGui::TextWrapped("%s", last_error.c_str());
    }
}

} // namespace gobot

GOBOT_REGISTRATION {
    Class_<PhysicsPanel>("PhysicsPanel")
            .constructor()(CtorAsRawPtr);
}
