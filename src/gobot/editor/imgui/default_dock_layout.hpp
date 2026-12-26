/* SPDX-License-Identifier: Apache-2.0 */
#pragma once

#include <initializer_list>
#include "imgui_internal.h"

namespace gobot {

// Editor-only docking policy, shared by first startup and Reset Layout.
inline void BuildDefaultEditorDockLayout(ImGuiID dockspace_id, ImVec2 size) {
    ImGui::DockBuilderRemoveNode(dockspace_id);
    ImGui::DockBuilderAddNode(dockspace_id);
    ImGui::DockBuilderSetNodeSize(dockspace_id, size);

    ImGuiID main = dockspace_id;
    ImGuiID left = ImGui::DockBuilderSplitNode(main, ImGuiDir_Left, 0.19f, nullptr, &main);
    ImGuiID right = ImGui::DockBuilderSplitNode(main, ImGuiDir_Right, 0.35f, nullptr, &main);
    ImGuiID resources = ImGui::DockBuilderSplitNode(left, ImGuiDir_Down, 0.36f, nullptr, &left);
    ImGuiID simulation = ImGui::DockBuilderSplitNode(right, ImGuiDir_Down, 0.52f, nullptr, &right);
    ImGuiID bottom = ImGui::DockBuilderSplitNode(main, ImGuiDir_Down, 0.24f, nullptr, &main);

    ImGui::DockBuilderDockWindow("###scene_view3d", main);
    ImGui::DockBuilderDockWindow("###console", bottom);
    ImGui::DockBuilderDockWindow("###python", bottom);
    ImGui::DockBuilderDockWindow("###scene_bundle", bottom);
    ImGui::DockBuilderDockWindow("###asset_browser", bottom);
    ImGui::DockBuilderDockWindow("###inspector", right);
    ImGui::DockBuilderDockWindow("###physics", simulation);
    ImGui::DockBuilderDockWindow("###tactile", simulation);
    ImGui::DockBuilderDockWindow("###motion_planning", simulation);
    ImGui::DockBuilderDockWindow("###resources", resources);
    ImGui::DockBuilderDockWindow("###scene_editor", left);

    const auto set_tab_order = [](const char* name, short order) {
        if (ImGuiWindow* window = ImGui::FindWindowByName(name)) window->DockOrder = order;
        if (ImGuiWindowSettings* settings = ImGui::FindWindowSettingsByID(ImHashStr(name))) {
            settings->DockOrder = order;
        }
    };
    set_tab_order("###physics", 0);
    set_tab_order("###tactile", 1);
    set_tab_order("###motion_planning", 2);
    ImGui::DockBuilderGetNode(simulation)->SelectedTabId = ImHashStr("###physics");

    set_tab_order("###console", 0);
    set_tab_order("###python", 1);
    set_tab_order("###scene_bundle", 2);
    set_tab_order("###asset_browser", 3);
    ImGui::DockBuilderGetNode(bottom)->SelectedTabId = ImHashStr("###console");

    ImGui::DockBuilderFinish(dockspace_id);
}

// When loading an older persisted imgui.ini that predates a newly added panel, dock the new panel
// alongside its intended sibling dock node so it never spawns floating over the 3D viewport.
// Does nothing if the panel already has saved window settings (preserving user layout customization).
inline bool EnsureEditorPanelDockedWithPeers(const char* panel_name,
                                             std::initializer_list<const char*> peer_names,
                                             short dock_order) {
    if (panel_name == nullptr || *panel_name == '\0') {
        return false;
    }
    const ImGuiID panel_id = ImHashStr(panel_name);
    if (ImGui::FindWindowSettingsByID(panel_id) != nullptr ||
        ImGui::FindWindowByName(panel_name) != nullptr) {
        return false;
    }
    ImGuiID target_dock_id = 0;
    for (const char* peer : peer_names) {
        if (peer == nullptr || *peer == '\0') {
            continue;
        }
        if (ImGuiWindowSettings* peer_settings = ImGui::FindWindowSettingsByID(ImHashStr(peer))) {
            if (peer_settings->DockId != 0 && ImGui::DockBuilderGetNode(peer_settings->DockId) != nullptr) {
                target_dock_id = peer_settings->DockId;
                break;
            }
        }
        if (ImGuiWindow* peer_window = ImGui::FindWindowByName(peer)) {
            if (peer_window->DockId != 0 && ImGui::DockBuilderGetNode(peer_window->DockId) != nullptr) {
                target_dock_id = peer_window->DockId;
                break;
            }
        }
    }
    if (target_dock_id == 0) {
        return false;
    }
    ImGui::DockBuilderDockWindow(panel_name, target_dock_id);
    if (ImGuiWindow* window = ImGui::FindWindowByName(panel_name)) {
        window->DockOrder = dock_order;
    }
    if (ImGuiWindowSettings* settings = ImGui::FindWindowSettingsByID(panel_id)) {
        settings->DockOrder = dock_order;
    }
    return true;
}

} // namespace gobot
