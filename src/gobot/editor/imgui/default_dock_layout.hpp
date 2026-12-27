/* SPDX-License-Identifier: Apache-2.0 */
#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <initializer_list>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "gobot/editor/imgui/editor_layout_types.hpp"
#include "imgui_internal.h"

namespace gobot {

struct EditorPanelDescriptor {
    const char* id;            // Canonical ImGui dock ID, e.g. "###scene_view3d"
    const char* slug;          // Stable key saved in INI/JSON, e.g. "scene_view3d"
    const char* display_name;  // Clean display label for View menu / diagnostics
    EditorPanelCategory category;
    bool closable;
    EditorDockSlot fallback_slot;
    short default_dock_order;
    ImVec2 min_size_dp;
};

struct EditorWorkspaceLayoutSpec {
    EditorWorkspacePreset preset;
    const char* id;
    const char* display_name;
    const char* short_label;
    float min_viewport_width_ratio;
    float min_viewport_height_ratio;
    float min_viewport_width_dp;
    float min_viewport_height_dp;
};

struct EditorWorkspacePanelState {
    const char* id;
    bool default_open;
    EditorDockSlot slot;
    short dock_order;
    bool selected_tab;
};

inline constexpr std::size_t kEditorPanelCount = 11;
inline constexpr std::size_t kEditorWorkspacePresetCount = 5;

// Matches ImGui::GetID("gobot_dockspace_v2") inside "GobotDockspace###gobot_dockspace_v2".
inline ImGuiID ComputeEditorDockspaceId() {
    return ImHashStr("gobot_dockspace_v2", 0, ImHashStr("###gobot_dockspace_v2"));
}

inline const std::array<EditorPanelDescriptor, kEditorPanelCount>& GetEditorPanelRegistry() {
    static const std::array<EditorPanelDescriptor, kEditorPanelCount> kRegistry = {{
            {"###scene_view3d", "scene_view3d", "3D Viewport", EditorPanelCategory::Core, false,
             EditorDockSlot::CenterViewport, 0, ImVec2(360.0f, 280.0f)},
            {"###scene_editor", "scene_editor", "SceneTree", EditorPanelCategory::Core, true,
             EditorDockSlot::LeftPrimary, 0, ImVec2(220.0f, 200.0f)},
            {"###resources", "resources", "Resources", EditorPanelCategory::Core, true,
             EditorDockSlot::LeftPrimary, 1, ImVec2(220.0f, 200.0f)},
            {"###inspector", "inspector", "Inspector", EditorPanelCategory::Core, true,
             EditorDockSlot::RightPrimary, 0, ImVec2(320.0f, 240.0f)},
            {"###asset_browser", "asset_browser", "Asset Browser", EditorPanelCategory::Core, true,
             EditorDockSlot::BottomPrimary, 0, ImVec2(320.0f, 180.0f)},
            {"###console", "console", "Console", EditorPanelCategory::Core, true,
             EditorDockSlot::BottomPrimary, 1, ImVec2(320.0f, 150.0f)},
            {"###physics", "physics", "Physics", EditorPanelCategory::Simulation, true,
             EditorDockSlot::RightPrimary, 1, ImVec2(320.0f, 220.0f)},
            {"###tactile", "tactile", "Tactile", EditorPanelCategory::Simulation, true,
             EditorDockSlot::RightPrimary, 2, ImVec2(300.0f, 200.0f)},
            {"###motion_planning", "motion_planning", "Motion Planning", EditorPanelCategory::Simulation, true,
             EditorDockSlot::RightPrimary, 3, ImVec2(320.0f, 240.0f)},
            {"###scene_bundle", "scene_bundle", "Scene Bundle", EditorPanelCategory::Tools, true,
             EditorDockSlot::BottomPrimary, 2, ImVec2(360.0f, 180.0f)},
            {"###python", "python", "Python", EditorPanelCategory::Tools, true,
             EditorDockSlot::BottomPrimary, 3, ImVec2(360.0f, 200.0f)},
    }};
    return kRegistry;
}

inline std::string_view ExtractEditorPanelSlug(std::string_view window_name) {
    const std::size_t marker = window_name.rfind("###");
    if (marker != std::string_view::npos) {
        return window_name.substr(marker + 3);
    }
    return window_name;
}

inline const EditorPanelDescriptor* FindEditorPanelDescriptor(std::string_view id_or_slug) {
    if (id_or_slug.empty()) {
        return nullptr;
    }
    const std::string_view slug = ExtractEditorPanelSlug(id_or_slug);
    for (const auto& entry : GetEditorPanelRegistry()) {
        if (id_or_slug == entry.id || slug == entry.slug) {
            return &entry;
        }
    }
    return nullptr;
}

inline bool IsRegisteredEditorPanelWindowName(std::string_view window_name) {
    return FindEditorPanelDescriptor(window_name) != nullptr;
}

inline const std::array<EditorWorkspaceLayoutSpec, kEditorWorkspacePresetCount>&
GetAllEditorWorkspaceLayoutSpecs() {
    static const std::array<EditorWorkspaceLayoutSpec, kEditorWorkspacePresetCount> kSpecs = {{
            {EditorWorkspacePreset::Default, "default", "Default", "Default",
             0.42f, 0.48f, 480.0f, 360.0f},
            {EditorWorkspacePreset::AssetAuthoring, "asset_authoring", "Asset Authoring", "Authoring",
             0.40f, 0.44f, 460.0f, 320.0f},
            {EditorWorkspacePreset::Simulation, "simulation", "Simulation", "Simulation",
             0.42f, 0.48f, 480.0f, 360.0f},
            {EditorWorkspacePreset::MotionPlanning, "motion_planning", "Motion Planning", "Planning",
             0.42f, 0.48f, 480.0f, 360.0f},
            {EditorWorkspacePreset::Scripting, "scripting", "Scripting", "Scripting",
             0.30f, 0.40f, 360.0f, 280.0f},
    }};
    return kSpecs;
}

inline const EditorWorkspaceLayoutSpec& GetEditorWorkspaceLayoutSpec(EditorWorkspacePreset preset) {
    const auto& specs = GetAllEditorWorkspaceLayoutSpecs();
    for (const auto& spec : specs) {
        if (spec.preset == preset) {
            return spec;
        }
    }
    return specs[0];
}

inline std::optional<EditorWorkspacePreset> FindEditorWorkspacePresetById(std::string_view id) {
    for (const auto& spec : GetAllEditorWorkspaceLayoutSpecs()) {
        if (id == spec.id || id == spec.display_name || id == spec.short_label) {
            return spec.preset;
        }
    }
    return std::nullopt;
}

inline const std::array<EditorWorkspacePanelState, kEditorPanelCount>&
GetEditorWorkspacePresetPanelStates(EditorWorkspacePreset preset) {
    static const std::array<EditorWorkspacePanelState, kEditorPanelCount> kDefaultStates = {{
            {"###scene_view3d",   true,  EditorDockSlot::CenterViewport, 0, true},
            {"###scene_editor",   true,  EditorDockSlot::LeftPrimary,    0, true},
            {"###resources",      true,  EditorDockSlot::LeftPrimary,    1, false},
            {"###inspector",      true,  EditorDockSlot::RightPrimary,   0, true},
            {"###physics",        true,  EditorDockSlot::RightPrimary,   1, false},
            {"###tactile",        false, EditorDockSlot::RightPrimary,   2, false},
            {"###motion_planning",false, EditorDockSlot::RightPrimary,   3, false},
            {"###asset_browser",  true,  EditorDockSlot::BottomPrimary,  0, true},
            {"###console",        true,  EditorDockSlot::BottomPrimary,  1, false},
            {"###scene_bundle",   false, EditorDockSlot::BottomPrimary,  2, false},
            {"###python",         false, EditorDockSlot::BottomPrimary,  3, false},
    }};

    static const std::array<EditorWorkspacePanelState, kEditorPanelCount> kAuthoringStates = {{
            {"###scene_view3d",   true,  EditorDockSlot::CenterViewport, 0, true},
            {"###scene_editor",   true,  EditorDockSlot::LeftPrimary,    0, true},
            {"###resources",      true,  EditorDockSlot::LeftPrimary,    1, false},
            {"###inspector",      true,  EditorDockSlot::RightPrimary,   0, true},
            {"###physics",        false, EditorDockSlot::RightPrimary,   1, false},
            {"###tactile",        false, EditorDockSlot::RightPrimary,   2, false},
            {"###motion_planning",false, EditorDockSlot::RightPrimary,   3, false},
            {"###asset_browser",  true,  EditorDockSlot::BottomPrimary,  0, true},
            {"###scene_bundle",   true,  EditorDockSlot::BottomPrimary,  1, false},
            {"###console",        true,  EditorDockSlot::BottomPrimary,  2, false},
            {"###python",         false, EditorDockSlot::BottomPrimary,  3, false},
    }};

    static const std::array<EditorWorkspacePanelState, kEditorPanelCount> kSimulationStates = {{
            {"###scene_view3d",   true,  EditorDockSlot::CenterViewport, 0, true},
            {"###scene_editor",   true,  EditorDockSlot::LeftPrimary,    0, true},
            {"###resources",      false, EditorDockSlot::LeftPrimary,    1, false},
            {"###physics",        true,  EditorDockSlot::RightPrimary,   0, true},
            {"###tactile",        true,  EditorDockSlot::RightPrimary,   1, false},
            {"###motion_planning",false, EditorDockSlot::RightPrimary,   2, false},
            {"###inspector",      true,  EditorDockSlot::RightSecondary, 0, true},
            {"###console",        true,  EditorDockSlot::BottomPrimary,  0, true},
            {"###python",         true,  EditorDockSlot::BottomPrimary,  1, false},
            {"###asset_browser",  false, EditorDockSlot::BottomPrimary,  2, false},
            {"###scene_bundle",   false, EditorDockSlot::BottomPrimary,  3, false},
    }};

    static const std::array<EditorWorkspacePanelState, kEditorPanelCount> kPlanningStates = {{
            {"###scene_view3d",   true,  EditorDockSlot::CenterViewport, 0, true},
            {"###scene_editor",   true,  EditorDockSlot::LeftPrimary,    0, true},
            {"###resources",      false, EditorDockSlot::LeftPrimary,    1, false},
            {"###motion_planning",true,  EditorDockSlot::RightPrimary,   0, true},
            {"###tactile",        false, EditorDockSlot::RightPrimary,   1, false},
            {"###inspector",      true,  EditorDockSlot::RightSecondary, 0, true},
            {"###physics",        true,  EditorDockSlot::RightSecondary, 1, false},
            {"###console",        true,  EditorDockSlot::BottomPrimary,  0, true},
            {"###python",         false, EditorDockSlot::BottomPrimary,  1, false},
            {"###asset_browser",  false, EditorDockSlot::BottomPrimary,  2, false},
            {"###scene_bundle",   false, EditorDockSlot::BottomPrimary,  3, false},
    }};

    static const std::array<EditorWorkspacePanelState, kEditorPanelCount> kScriptingStates = {{
            {"###resources",      true,  EditorDockSlot::LeftPrimary,     0, true},
            {"###scene_editor",   true,  EditorDockSlot::LeftPrimary,     1, false},
            {"###python",         true,  EditorDockSlot::CenterPrimary,   0, true},
            {"###console",        true,  EditorDockSlot::CenterSecondary, 0, true},
            {"###asset_browser",  false, EditorDockSlot::CenterSecondary, 1, false},
            {"###scene_bundle",   false, EditorDockSlot::CenterSecondary, 2, false},
            {"###scene_view3d",   true,  EditorDockSlot::CenterViewport,  0, true},
            {"###inspector",      true,  EditorDockSlot::RightSecondary,  0, true},
            {"###physics",        true,  EditorDockSlot::RightSecondary,  1, false},
            {"###tactile",        false, EditorDockSlot::RightSecondary,  2, false},
            {"###motion_planning",false, EditorDockSlot::RightSecondary,  3, false},
    }};

    switch (preset) {
        case EditorWorkspacePreset::AssetAuthoring:
            return kAuthoringStates;
        case EditorWorkspacePreset::Simulation:
            return kSimulationStates;
        case EditorWorkspacePreset::MotionPlanning:
            return kPlanningStates;
        case EditorWorkspacePreset::Scripting:
            return kScriptingStates;
        case EditorWorkspacePreset::Default:
        default:
            return kDefaultStates;
    }
}

namespace detail {

inline float ClampSplitRatio(float ratio) {
    return std::clamp(ratio, 0.08f, 0.92f);
}

inline void SetPanelDockOrder(const char* name, short order) {
    if (name == nullptr || *name == '\0') {
        return;
    }
    if (::ImGuiWindow* window = ImGui::FindWindowByName(name)) {
        window->DockOrder = order;
    }
    if (ImGuiWindowSettings* settings = ImGui::FindWindowSettingsByID(ImHashStr(name))) {
        settings->DockOrder = order;
    }
}

// Compute Dear ImGui's tab item ID for a docked window (window->TabId = ImHashStr("#TAB", 4, window->ID)).
// ImGuiDockNode::SelectedTabId matches window->TabId, not raw ImHashStr(window_name).
inline ImGuiID ComputeEditorPanelTabId(const char* panel_name) {
    if (panel_name == nullptr || *panel_name == '\0') {
        return 0;
    }
    return ImHashStr("#TAB", 4, ImHashStr(panel_name));
}

inline void SetDockNodeSelectedTab(ImGuiID node_id, const char* panel_name) {
    if (node_id == 0 || panel_name == nullptr || *panel_name == '\0') {
        return;
    }
    if (ImGuiDockNode* node = ImGui::DockBuilderGetNode(node_id)) {
        const ImGuiID tab_id = ComputeEditorPanelTabId(panel_name);
        node->SelectedTabId = tab_id;
        if (node->TabBar != nullptr) {
            node->TabBar->SelectedTabId = tab_id;
            node->TabBar->NextSelectedTabId = tab_id;
        }
    }
}

inline void SolveLShapedDimensions(float total_w,
                                   float total_h,
                                   float scale,
                                   float target_left_ratio,
                                   float left_min_dp,
                                   float left_max_dp,
                                   float target_right_ratio,
                                   float right_min_dp,
                                   float right_max_dp,
                                   float target_bottom_ratio,
                                   float bottom_min_dp,
                                   float bottom_max_dp,
                                   const EditorWorkspaceLayoutSpec& spec,
                                   float* out_left_w,
                                   float* out_right_w,
                                   float* out_bottom_h) {
    const float dp = std::clamp(scale, 0.75f, 4.0f);
    const float splitter_guard = 6.0f * dp;

    float right_w = std::clamp(total_w * target_right_ratio, right_min_dp * dp, right_max_dp * dp);
    float left_w = std::clamp(total_w * target_left_ratio, left_min_dp * dp, left_max_dp * dp);

    // Honor per-workspace 3D viewport minimum width floor (both ratio and dp guardrail).
    const float min_vp_w_ratio = total_w * spec.min_viewport_width_ratio;
    const float min_vp_w = std::min(total_w * 0.80f,
                                    std::max(min_vp_w_ratio, spec.min_viewport_width_dp * dp));
    const float max_side_budget = std::max(0.0f, total_w - min_vp_w - splitter_guard);

    if (left_w + right_w > max_side_budget) {
        // Compress left column first down to a floor, then right column, then proportional scale.
        const float hard_left_min = std::min(left_w, 160.0f * dp);
        const float left_cut = std::min(left_w - hard_left_min, (left_w + right_w) - max_side_budget);
        left_w -= std::max(0.0f, left_cut);

        if (left_w + right_w > max_side_budget) {
            const float hard_right_min = std::min(right_w, 220.0f * dp);
            const float right_cut = std::min(right_w - hard_right_min, (left_w + right_w) - max_side_budget);
            right_w -= std::max(0.0f, right_cut);
        }
        if (left_w + right_w > max_side_budget && (left_w + right_w) > 1.0f) {
            const float scale_down = max_side_budget / (left_w + right_w);
            left_w *= scale_down;
            right_w *= scale_down;
        }
    }

    float bottom_h = std::clamp(total_h * target_bottom_ratio, bottom_min_dp * dp, bottom_max_dp * dp);
    const float min_vp_h_ratio = total_h * spec.min_viewport_height_ratio;
    const float min_vp_h = std::min(total_h * 0.80f,
                                    std::max(min_vp_h_ratio, spec.min_viewport_height_dp * dp));
    const float max_bottom_h = std::max(0.0f, total_h - min_vp_h - splitter_guard);
    if (bottom_h > max_bottom_h) {
        bottom_h = max_bottom_h;
    }

    *out_left_w = left_w;
    *out_right_w = right_w;
    *out_bottom_h = bottom_h;
}

inline bool IsDockNodeInDockspace(ImGuiDockNode* node, ImGuiID dockspace_id) {
    if (node == nullptr || dockspace_id == 0) {
        return false;
    }
    ImGuiDockNode* root = ImGui::DockNodeGetRootNode(node);
    return root != nullptr && root->ID == dockspace_id;
}

inline ImGuiID FindLiveDockNodeForPanel(const char* panel_name, ImGuiID required_dockspace_id = 0) {
    if (panel_name == nullptr || *panel_name == '\0') {
        return 0;
    }
    const auto matches_scope = [required_dockspace_id](ImGuiID dock_id) -> bool {
        if (dock_id == 0) {
            return false;
        }
        ImGuiDockNode* node = ImGui::DockBuilderGetNode(dock_id);
        if (node == nullptr) {
            return false;
        }
        return required_dockspace_id == 0 || IsDockNodeInDockspace(node, required_dockspace_id);
    };
    if (::ImGuiWindow* window = ImGui::FindWindowByName(panel_name)) {
        if (matches_scope(window->DockId)) {
            return window->DockId;
        }
    }
    if (ImGuiWindowSettings* settings = ImGui::FindWindowSettingsByID(ImHashStr(panel_name))) {
        if (matches_scope(settings->DockId)) {
            return settings->DockId;
        }
    }
    return 0;
}

inline ImGuiID FindFallbackDockNodeForSlot(ImGuiID dockspace_id, EditorDockSlot slot) {
    const auto first_live = [dockspace_id](std::initializer_list<const char*> candidates) -> ImGuiID {
        for (const char* name : candidates) {
            if (ImGuiID dock_id = FindLiveDockNodeForPanel(name, dockspace_id); dock_id != 0) {
                return dock_id;
            }
        }
        return 0;
    };

    ImGuiID target = 0;
    switch (slot) {
        case EditorDockSlot::CenterViewport:
            target = first_live({"###scene_view3d"});
            break;
        case EditorDockSlot::LeftPrimary:
            target = first_live({"###scene_editor", "###resources"});
            break;
        case EditorDockSlot::RightPrimary:
            target = first_live({"###inspector", "###physics", "###motion_planning", "###tactile"});
            break;
        case EditorDockSlot::RightSecondary:
            target = first_live({"###inspector", "###physics", "###tactile", "###motion_planning"});
            break;
        case EditorDockSlot::BottomPrimary:
            target = first_live({"###asset_browser", "###console", "###scene_bundle", "###python"});
            break;
        case EditorDockSlot::CenterPrimary:
            target = first_live({"###python", "###console", "###scene_view3d"});
            break;
        case EditorDockSlot::CenterSecondary:
            target = first_live({"###console", "###asset_browser", "###scene_bundle", "###python"});
            break;
    }
    if (target != 0) {
        return target;
    }

    if (ImGuiDockNode* central = ImGui::DockBuilderGetCentralNode(dockspace_id)) {
        return central->ID;
    }
    if (ImGuiDockNode* root = ImGui::DockBuilderGetNode(dockspace_id)) {
        ImGuiDockNode* leaf = root;
        while (leaf != nullptr && leaf->IsSplitNode()) {
            leaf = leaf->ChildNodes[0] != nullptr ? leaf->ChildNodes[0] : leaf->ChildNodes[1];
        }
        if (leaf != nullptr) {
            return leaf->ID;
        }
        return root->ID;
    }
    return 0;
}

inline ImGuiID CreateFreshDockspaceRoot(ImGuiID dockspace_id, ImVec2 size) {
    ImGui::DockBuilderRemoveNode(dockspace_id);
    const bool has_current_window =
            ImGui::GetCurrentContext() != nullptr && ImGui::GetCurrentContext()->CurrentWindow != nullptr;
    const ImGuiDockNodeFlags add_flags =
            has_current_window ? static_cast<ImGuiDockNodeFlags>(ImGuiDockNodeFlags_DockSpace)
                               : static_cast<ImGuiDockNodeFlags>(ImGuiDockNodeFlags_None);
    ImGui::DockBuilderAddNode(dockspace_id, add_flags);
    if (!has_current_window) {
        if (ImGuiDockNode* created = ImGui::DockBuilderGetNode(dockspace_id)) {
            created->SetLocalFlags(created->LocalFlags | ImGuiDockNodeFlags_DockSpace);
        }
    }
    ImGui::DockBuilderSetNodeSize(dockspace_id, size);
    return dockspace_id;
}

inline void ApplyPresetPanelsToSlotNodes(
        EditorWorkspacePreset preset,
        ImGuiID center_viewport,
        ImGuiID left_primary,
        ImGuiID right_primary,
        ImGuiID right_secondary,
        ImGuiID bottom_primary,
        ImGuiID center_primary = 0,
        ImGuiID center_secondary = 0) {
    const auto resolve_slot = [&](EditorDockSlot slot) -> ImGuiID {
        switch (slot) {
            case EditorDockSlot::CenterViewport:  return center_viewport;
            case EditorDockSlot::LeftPrimary:     return left_primary;
            case EditorDockSlot::RightPrimary:    return right_primary;
            case EditorDockSlot::RightSecondary:  return right_secondary != 0 ? right_secondary : right_primary;
            case EditorDockSlot::BottomPrimary:   return bottom_primary;
            case EditorDockSlot::CenterPrimary:   return center_primary != 0 ? center_primary : center_viewport;
            case EditorDockSlot::CenterSecondary: return center_secondary != 0 ? center_secondary : bottom_primary;
        }
        return center_viewport;
    };

    const auto& states = GetEditorWorkspacePresetPanelStates(preset);
    for (const auto& st : states) {
        const ImGuiID node_id = resolve_slot(st.slot);
        ImGui::DockBuilderDockWindow(st.id, node_id);
        SetPanelDockOrder(st.id, st.dock_order);
        if (st.selected_tab) {
            SetDockNodeSelectedTab(node_id, st.id);
        }
    }
}

} // namespace detail

// Build one of the 5 built-in Editor workspace dock layouts using real DockSpace work-area
// dimensions, DPI scale guardrails, and per-workspace 3D viewport minimum floors.
inline void BuildEditorWorkspaceDockLayout(ImGuiID dockspace_id,
                                           ImVec2 size,
                                           EditorWorkspacePreset preset = EditorWorkspacePreset::Default,
                                           float ui_scale = 1.0f) {
    const float W = std::max(size.x, 320.0f);
    const float H = std::max(size.y, 240.0f);
    const float scale = std::clamp(ui_scale, 0.75f, 4.0f);
    const EditorWorkspaceLayoutSpec& spec = GetEditorWorkspaceLayoutSpec(preset);

    ImGuiID main = detail::CreateFreshDockspaceRoot(dockspace_id, ImVec2(W, H));

    if (preset == EditorWorkspacePreset::Scripting) {
        const float splitter_guard = 6.0f * scale;
        float left_w = std::clamp(W * 0.17f, 220.0f * scale, 360.0f * scale);
        const float min_vp_w = std::min(W * 0.50f,
                                        std::max(W * spec.min_viewport_width_ratio,
                                                 spec.min_viewport_width_dp * scale));
        float right_w = std::clamp(W * 0.38f, min_vp_w + splitter_guard, W * 0.50f);
        const float min_code_w = std::min(W * 0.36f, 340.0f * scale);
        if (W - left_w - right_w < min_code_w) {
            left_w = std::max(160.0f * scale, W - right_w - min_code_w);
            if (W - left_w - right_w < min_code_w) {
                right_w = std::max(min_vp_w + splitter_guard, W - left_w - min_code_w);
            }
        }

        const float left_ratio = detail::ClampSplitRatio(left_w / W);
        ImGuiID left = ImGui::DockBuilderSplitNode(main, ImGuiDir_Left, left_ratio, nullptr, &main);
        const float remaining_w = std::max(1.0f, W - left_w);
        const float right_ratio = detail::ClampSplitRatio(right_w / remaining_w);
        ImGuiID right = ImGui::DockBuilderSplitNode(main, ImGuiDir_Right, right_ratio, nullptr, &main);

        ImGuiID center_bottom = ImGui::DockBuilderSplitNode(main, ImGuiDir_Down, 0.28f, nullptr, &main);
        ImGuiID right_bottom = ImGui::DockBuilderSplitNode(right, ImGuiDir_Down, 0.42f, nullptr, &right);

        detail::ApplyPresetPanelsToSlotNodes(
                preset,
                /*center_viewport=*/right,
                /*left_primary=*/left,
                /*right_primary=*/right_bottom,
                /*right_secondary=*/right_bottom,
                /*bottom_primary=*/center_bottom,
                /*center_primary=*/main,
                /*center_secondary=*/center_bottom);
        ImGui::DockBuilderFinish(dockspace_id);
        return;
    }

    // L-shaped 3-column presets: full-height Right column + wide Bottom drawer spanning Left+Center.
    float target_left_ratio = 0.19f;
    float left_min_dp = 240.0f;
    float left_max_dp = 400.0f;
    float target_right_ratio = 0.25f;
    float right_min_dp = 340.0f;
    float right_max_dp = 560.0f;
    float target_bottom_ratio = 0.27f;
    float bottom_min_dp = 180.0f;
    float bottom_max_dp = 360.0f;
    float right_bottom_split_ratio = 0.0f;  // 0 => single full-height right slot

    if (preset == EditorWorkspacePreset::AssetAuthoring) {
        target_left_ratio = 0.19f;
        target_right_ratio = 0.26f;
        target_bottom_ratio = 0.40f;
        bottom_min_dp = 240.0f;
        bottom_max_dp = 480.0f;
    } else if (preset == EditorWorkspacePreset::Simulation) {
        target_left_ratio = 0.17f;
        left_min_dp = 220.0f;
        left_max_dp = 360.0f;
        target_right_ratio = 0.28f;
        right_min_dp = 360.0f;
        right_max_dp = 600.0f;
        target_bottom_ratio = 0.24f;
        bottom_min_dp = 160.0f;
        bottom_max_dp = 320.0f;
        right_bottom_split_ratio = 0.46f;  // Top 54% Physics|Tactile, Bottom 46% Inspector
    } else if (preset == EditorWorkspacePreset::MotionPlanning) {
        target_left_ratio = 0.17f;
        left_min_dp = 220.0f;
        left_max_dp = 360.0f;
        target_right_ratio = 0.29f;
        right_min_dp = 380.0f;
        right_max_dp = 620.0f;
        target_bottom_ratio = 0.22f;
        bottom_min_dp = 150.0f;
        bottom_max_dp = 300.0f;
        right_bottom_split_ratio = 0.38f;  // Top 62% Motion Planning, Bottom 38% Inspector|Physics
    }

    float left_w = 0.0f;
    float right_w = 0.0f;
    float bottom_h = 0.0f;
    detail::SolveLShapedDimensions(
            W, H, scale,
            target_left_ratio, left_min_dp, left_max_dp,
            target_right_ratio, right_min_dp, right_max_dp,
            target_bottom_ratio, bottom_min_dp, bottom_max_dp,
            spec,
            &left_w, &right_w, &bottom_h);

    // 1. Split full-height Right column first (L-shape anchor).
    const float right_ratio = detail::ClampSplitRatio(right_w / W);
    ImGuiID right_primary = ImGui::DockBuilderSplitNode(main, ImGuiDir_Right, right_ratio, nullptr, &main);
    ImGuiID right_secondary = 0;
    if (right_bottom_split_ratio > 0.0f) {
        right_secondary = ImGui::DockBuilderSplitNode(
                right_primary, ImGuiDir_Down, detail::ClampSplitRatio(right_bottom_split_ratio),
                nullptr, &right_primary);
    }

    // 2. Split wide Bottom drawer across remaining Left+Center (~75% total width).
    const float bottom_ratio = detail::ClampSplitRatio(bottom_h / H);
    ImGuiID bottom_primary = ImGui::DockBuilderSplitNode(main, ImGuiDir_Down, bottom_ratio, nullptr, &main);

    // 3. Split Left column from upper Left+Center so 3D Viewport keeps the center.
    const float upper_remaining_w = std::max(1.0f, W - right_w);
    const float left_ratio = detail::ClampSplitRatio(left_w / upper_remaining_w);
    ImGuiID left_primary = ImGui::DockBuilderSplitNode(main, ImGuiDir_Left, left_ratio, nullptr, &main);

    detail::ApplyPresetPanelsToSlotNodes(
            preset,
            /*center_viewport=*/main,
            /*left_primary=*/left_primary,
            /*right_primary=*/right_primary,
            /*right_secondary=*/right_secondary,
            /*bottom_primary=*/bottom_primary);

    ImGui::DockBuilderFinish(dockspace_id);
}

// Editor-only docking policy, shared by first startup and Reset Layout.
inline void BuildDefaultEditorDockLayout(ImGuiID dockspace_id, ImVec2 size, float ui_scale = 1.0f) {
    BuildEditorWorkspaceDockLayout(dockspace_id, size, EditorWorkspacePreset::Default, ui_scale);
}

// Legacy compatibility helper: dock a missing panel alongside its first live peer without overriding
// existing saved settings.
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
        if (ImGuiID peer_dock = detail::FindLiveDockNodeForPanel(peer); peer_dock != 0) {
            target_dock_id = peer_dock;
            break;
        }
    }
    if (target_dock_id == 0) {
        return false;
    }
    ImGui::DockBuilderDockWindow(panel_name, target_dock_id);
    detail::SetPanelDockOrder(panel_name, dock_order);
    return true;
}

namespace detail {

inline bool ClampRectToWorkArea(float& x,
                                float& y,
                                float& w,
                                float& h,
                                ImVec2 work_pos,
                                ImVec2 work_size) {
    if (work_size.x <= 64.0f || work_size.y <= 64.0f) {
        return false;
    }
    const float margin = 24.0f;
    const float max_w = std::max(120.0f, work_size.x - margin);
    const float max_h = std::max(120.0f, work_size.y - margin);
    const float orig_x = x;
    const float orig_y = y;
    const float orig_w = w;
    const float orig_h = h;

    if (w > max_w) {
        w = max_w;
    }
    if (h > max_h) {
        h = max_h;
    }
    const float min_x = work_pos.x;
    const float min_y = work_pos.y;
    const float max_x = std::max(min_x, work_pos.x + work_size.x - std::max(w, 80.0f));
    const float max_y = std::max(min_y, work_pos.y + work_size.y - std::max(h, 60.0f));
    // Only relocate when outside or nearly off-screen relative to the visible work area.
    const bool out_of_bounds =
            (x + std::max(w, 40.0f) < work_pos.x + margin) ||
            (x > work_pos.x + work_size.x - margin) ||
            (y + std::max(h, 30.0f) < work_pos.y + margin) ||
            (y > work_pos.y + work_size.y - margin) ||
            (x < work_pos.x) || (y < work_pos.y);
    if (out_of_bounds) {
        x = std::clamp(x, min_x, max_x);
        y = std::clamp(y, min_y, max_y);
    }
    return x != orig_x || y != orig_y || w != orig_w || h != orig_h;
}

inline void UpdateClampedDockSubtreeGeometry(ImGuiDockNode* node,
                                             ImVec2 old_root_pos,
                                             ImVec2 new_root_pos,
                                             float scale_x,
                                             float scale_y) {
    if (node == nullptr) {
        return;
    }
    if (node->ParentNode != nullptr) {
        if (node->Size.x > 0.0f && node->Size.y > 0.0f) {
            const float rel_x = node->Pos.x - old_root_pos.x;
            const float rel_y = node->Pos.y - old_root_pos.y;
            node->Pos = ImVec2(new_root_pos.x + rel_x * scale_x,
                               new_root_pos.y + rel_y * scale_y);
            node->Size = ImVec2(std::max(1.0f, node->Size.x * scale_x),
                                std::max(1.0f, node->Size.y * scale_y));
        } else {
            node->Pos = new_root_pos;
        }
        if (scale_x != 1.0f && node->SizeRef.x > 0.0f) {
            node->SizeRef.x = std::max(1.0f, node->SizeRef.x * scale_x);
        }
        if (scale_y != 1.0f && node->SizeRef.y > 0.0f) {
            node->SizeRef.y = std::max(1.0f, node->SizeRef.y * scale_y);
        }
    }
    for (::ImGuiWindow* win : node->Windows) {
        if (win != nullptr) {
            win->Pos = node->Pos;
            if (node->Size.x > 0.0f && node->Size.y > 0.0f) {
                win->Size = win->SizeFull = node->Size;
            }
        }
    }
    if (node->ChildNodes[0] != nullptr) {
        UpdateClampedDockSubtreeGeometry(node->ChildNodes[0], old_root_pos, new_root_pos, scale_x, scale_y);
    }
    if (node->ChildNodes[1] != nullptr) {
        UpdateClampedDockSubtreeGeometry(node->ChildNodes[1], old_root_pos, new_root_pos, scale_x, scale_y);
    }
}

inline bool DockSubtreeHasAnyMember(ImGuiID root_id) {
    ImGuiContext* ctx = ImGui::GetCurrentContext();
    if (ctx == nullptr || root_id == 0) {
        return false;
    }
    for (::ImGuiWindow* win : ctx->Windows) {
        if (win == nullptr || win->DockId == 0) {
            continue;
        }
        if (ImGuiDockNode* n = ImGui::DockBuilderGetNode(win->DockId)) {
            if (ImGui::DockNodeGetRootNode(n)->ID == root_id) {
                return true;
            }
        }
    }
    for (ImGuiWindowSettings* s = ctx->SettingsWindows.begin();
         s != nullptr;
         s = ctx->SettingsWindows.next_chunk(s)) {
        if (s->DockId == 0) {
            continue;
        }
        if (ImGuiDockNode* n = ImGui::DockBuilderGetNode(s->DockId)) {
            if (ImGui::DockNodeGetRootNode(n)->ID == root_id) {
                return true;
            }
        }
    }
    return false;
}

} // namespace detail

// Clamp a floating window or window-settings rect back into the visible work area (e.g. after a
// secondary monitor is disconnected or screen resolution shrinks).
inline bool ClampFloatingPanelSettingsToWorkArea(ImGuiWindowSettings* settings,
                                                 ::ImGuiWindow* live_window,
                                                 ImVec2 work_pos,
                                                 ImVec2 work_size) {
    if (work_size.x <= 64.0f || work_size.y <= 64.0f) {
        return false;
    }
    bool clamped = false;

    if (settings != nullptr) {
        float x = static_cast<float>(settings->Pos.x);
        float y = static_cast<float>(settings->Pos.y);
        float w = static_cast<float>(settings->Size.x);
        float h = static_cast<float>(settings->Size.y);
        if (detail::ClampRectToWorkArea(x, y, w, h, work_pos, work_size)) {
            settings->Pos = ImVec2ih(static_cast<short>(x), static_cast<short>(y));
            settings->Size = ImVec2ih(static_cast<short>(w), static_cast<short>(h));
            clamped = true;
        }
    }
    if (live_window != nullptr && !live_window->DockIsActive) {
        float x = live_window->Pos.x;
        float y = live_window->Pos.y;
        float w = live_window->Size.x;
        float h = live_window->Size.y;
        if (detail::ClampRectToWorkArea(x, y, w, h, work_pos, work_size)) {
            live_window->Pos = ImVec2(x, y);
            live_window->Size = ImVec2(w, h);
            clamped = true;
        }
    }
    if (clamped) {
        ImGui::MarkIniSettingsDirty();
    }
    return clamped;
}

// Clamp an external floating dock group (floating tab group or floating split tree) back into
// the visible work area while preserving its internal tab and split relationships.
inline bool ClampFloatingDockNodeGroupToWorkArea(ImGuiDockNode* floating_root,
                                                 ImVec2 work_pos,
                                                 ImVec2 work_size) {
    if (floating_root == nullptr || work_size.x <= 64.0f || work_size.y <= 64.0f) {
        return false;
    }
    floating_root = ImGui::DockNodeGetRootNode(floating_root);
    if (floating_root == nullptr || floating_root->IsDockSpace()) {
        return false;
    }

    ImVec2 cur_pos = floating_root->Pos;
    ImVec2 cur_size = floating_root->Size;
    if (floating_root->HostWindow != nullptr &&
        floating_root->AuthorityForPos != ImGuiDataAuthority_DockNode) {
        cur_pos = floating_root->HostWindow->Pos;
    } else if (floating_root->AuthorityForPos == ImGuiDataAuthority_Window &&
               floating_root->Windows.Size > 0 && floating_root->Windows[0] != nullptr) {
        cur_pos = floating_root->Windows[0]->Pos;
    }
    if (floating_root->HostWindow != nullptr &&
        floating_root->AuthorityForSize != ImGuiDataAuthority_DockNode) {
        cur_size = floating_root->HostWindow->Size;
    } else if (floating_root->AuthorityForSize == ImGuiDataAuthority_Window &&
               floating_root->Windows.Size > 0 && floating_root->Windows[0] != nullptr) {
        cur_size = floating_root->Windows[0]->SizeFull;
    }

    float x = cur_pos.x;
    float y = cur_pos.y;
    float w = cur_size.x;
    float h = cur_size.y;
    if (!detail::ClampRectToWorkArea(x, y, w, h, work_pos, work_size)) {
        return false;
    }

    const float scale_x = (cur_size.x > 1.0f && w > 1.0f) ? (w / cur_size.x) : 1.0f;
    const float scale_y = (cur_size.y > 1.0f && h > 1.0f) ? (h / cur_size.y) : 1.0f;

    ImGui::DockBuilderSetNodePos(floating_root->ID, ImVec2(x, y));
    if (w > 0.0f && h > 0.0f) {
        ImGui::DockBuilderSetNodeSize(floating_root->ID, ImVec2(w, h));
    }
    floating_root->RefViewportId = 0;

    if (floating_root->HostWindow != nullptr) {
        floating_root->HostWindow->Pos = ImVec2(x, y);
        if (w > 0.0f && h > 0.0f) {
            floating_root->HostWindow->Size = floating_root->HostWindow->SizeFull = ImVec2(w, h);
        }
    }

    detail::UpdateClampedDockSubtreeGeometry(floating_root, cur_pos, ImVec2(x, y), scale_x, scale_y);

    // Keep persisted ImGuiWindowSettings in sync for every window attached to this floating group.
    if (ImGuiContext* ctx = ImGui::GetCurrentContext()) {
        for (ImGuiWindowSettings* s = ctx->SettingsWindows.begin();
             s != nullptr;
             s = ctx->SettingsWindows.next_chunk(s)) {
            if (s->DockId == 0) {
                continue;
            }
            if (ImGuiDockNode* leaf = ImGui::DockBuilderGetNode(s->DockId)) {
                if (ImGui::DockNodeGetRootNode(leaf)->ID == floating_root->ID) {
                    const ImVec2 target_pos = (leaf->Size.x > 0.0f && leaf->Size.y > 0.0f)
                                                      ? leaf->Pos
                                                      : ImVec2(x, y);
                    s->Pos = ImVec2ih(static_cast<short>(target_pos.x),
                                      static_cast<short>(target_pos.y));
                    if (leaf->Size.x > 0.0f && leaf->Size.y > 0.0f) {
                        s->Size = ImVec2ih(static_cast<short>(leaf->Size.x),
                                           static_cast<short>(leaf->Size.y));
                    } else if (w > 0.0f && h > 0.0f) {
                        s->Size = ImVec2ih(static_cast<short>(w), static_cast<short>(h));
                    }
                }
            }
        }
    }

    ImGui::MarkIniSettingsDirty();
    return true;
}

// One-shot startup / layout-load sanitizer covering all registered Editor panels:
// - Rebuilds the fallback preset if the dockspace root is missing.
// - Always recovers panels missing from loaded settings or pointing at stale/non-existent dock nodes.
// - In Default/Locked modes, recovers both single orphan floating panels (DockId == 0) and external
//   floating dock groups (floating tab groups / split trees whose root != dockspace_id) back into
//   their registered fallback slots inside the main dockspace without clobbering existing active tabs.
// - In Custom mode, preserves intentional in-bounds floating panels and floating dock groups (keeping
//   their internal tabs/splits intact) and clamps off-screen ones back into the visible work area.
// Never call this unconditionally every frame; run once on startup, layout load, or explicit recovery.
inline EditorDockSanitizeReport SanitizeAndRecoverEditorDockLayout(
        ImGuiID dockspace_id,
        ImVec2 work_pos,
        ImVec2 work_size,
        EditorWorkspacePreset fallback_preset = EditorWorkspacePreset::Default,
        float ui_scale = 1.0f,
        EditorDockSanitizeMode mode = EditorDockSanitizeMode::Default) {
    EditorDockSanitizeReport report;
    if (ImGui::DockBuilderGetNode(dockspace_id) == nullptr) {
        BuildEditorWorkspaceDockLayout(dockspace_id, work_size, fallback_preset, ui_scale);
        report.rebuilt_dockspace = true;
        return report;
    }

    std::vector<ImGuiID> clamped_floating_roots;
    std::vector<ImGuiID> evacuated_floating_roots;

    for (const auto& panel : GetEditorPanelRegistry()) {
        const ImGuiID panel_id = ImHashStr(panel.id);
        ImGuiWindowSettings* settings = ImGui::FindWindowSettingsByID(panel_id);
        ::ImGuiWindow* live_window = ImGui::FindWindowByName(panel.id);

        const ImGuiID active_dock_id =
                (live_window != nullptr && live_window->DockId != 0)
                        ? live_window->DockId
                        : (settings != nullptr ? settings->DockId : 0);
        ImGuiDockNode* active_dock_node =
                (active_dock_id != 0) ? ImGui::DockBuilderGetNode(active_dock_id) : nullptr;
        ImGuiDockNode* active_dock_root =
                (active_dock_node != nullptr) ? ImGui::DockNodeGetRootNode(active_dock_node) : nullptr;
        const bool docked_in_main_dockspace =
                (active_dock_root != nullptr && active_dock_root->ID == dockspace_id);
        if (docked_in_main_dockspace) {
            continue;
        }

        const bool is_missing = (settings == nullptr && live_window == nullptr);
        const bool has_stale_dock_ref = (active_dock_id != 0 && active_dock_node == nullptr);
        const bool is_in_external_floating_group =
                (active_dock_root != nullptr && active_dock_root->ID != dockspace_id);
        const bool must_redock =
                is_missing || has_stale_dock_ref || !panel.closable ||
                (mode != EditorDockSanitizeMode::Custom);

        if (must_redock) {
            if (is_in_external_floating_group &&
                std::find(evacuated_floating_roots.begin(), evacuated_floating_roots.end(),
                          active_dock_root->ID) == evacuated_floating_roots.end()) {
                evacuated_floating_roots.push_back(active_dock_root->ID);
            }
            const ImGuiID target_dock =
                    detail::FindFallbackDockNodeForSlot(dockspace_id, panel.fallback_slot);
            if (target_dock != 0) {
                ImGuiDockNode* target_node = ImGui::DockBuilderGetNode(target_dock);
                const ImGuiID prev_selected = target_node != nullptr ? target_node->SelectedTabId : 0;
                ImGui::DockBuilderDockWindow(panel.id, target_dock);
                if (ImGuiWindowSettings* updated_settings = ImGui::FindWindowSettingsByID(panel_id)) {
                    updated_settings->DockId = target_dock;
                    if (target_node != nullptr && target_node->Size.x > 0.0f && target_node->Size.y > 0.0f) {
                        updated_settings->Pos = ImVec2ih(static_cast<short>(target_node->Pos.x),
                                                         static_cast<short>(target_node->Pos.y));
                    }
                }
                if (live_window != nullptr && target_node != nullptr &&
                    target_node->Size.x > 0.0f && target_node->Size.y > 0.0f) {
                    live_window->Pos = target_node->Pos;
                }
                detail::SetPanelDockOrder(panel.id, panel.default_dock_order);
                if (target_node != nullptr && prev_selected != 0) {
                    target_node->SelectedTabId = prev_selected;
                }
                if (is_missing) {
                    ++report.recovered_missing_count;
                } else {
                    ++report.recovered_orphan_count;
                }
                report.recovered_panels.emplace_back(panel.id);
            }
        } else if (is_in_external_floating_group) {
            // Custom mode: preserve intentional floating tab/split group and clamp the whole group
            // back into the visible work area at most once per floating root node.
            if (std::find(clamped_floating_roots.begin(), clamped_floating_roots.end(),
                          active_dock_root->ID) == clamped_floating_roots.end()) {
                clamped_floating_roots.push_back(active_dock_root->ID);
                if (ClampFloatingDockNodeGroupToWorkArea(active_dock_root, work_pos, work_size)) {
                    ++report.clamped_floating_count;
                }
            }
        } else {
            // Custom mode: preserve intentional single floating window, but keep it reachable on screen.
            if (ClampFloatingPanelSettingsToWorkArea(settings, live_window, work_pos, work_size)) {
                ++report.clamped_floating_count;
            }
        }
    }

    // Remove now-empty external floating dock node trees after evacuating panels in Default/Locked modes.
    for (ImGuiID external_root_id : evacuated_floating_roots) {
        if (ImGui::DockBuilderGetNode(external_root_id) != nullptr &&
            !detail::DockSubtreeHasAnyMember(external_root_id)) {
            ImGui::DockBuilderRemoveNode(external_root_id);
        }
    }

    return report;
}

// Dock a single registered panel into its fallback slot if it currently has no valid dock node
// inside the main dockspace (used when opening a secondary panel via menu/script/workflow action
// in non-Custom mode).
inline bool EnsureRegisteredEditorPanelDocked(const char* panel_id,
                                              ImGuiID dockspace_id,
                                              EditorDockSanitizeMode mode = EditorDockSanitizeMode::Default) {
    const EditorPanelDescriptor* desc = FindEditorPanelDescriptor(panel_id != nullptr ? panel_id : "");
    if (desc == nullptr || dockspace_id == 0 || ImGui::DockBuilderGetNode(dockspace_id) == nullptr) {
        return false;
    }
    if (detail::FindLiveDockNodeForPanel(desc->id, dockspace_id) != 0) {
        return false;
    }
    const ImGuiID hashed = ImHashStr(desc->id);
    const bool is_missing = (ImGui::FindWindowSettingsByID(hashed) == nullptr &&
                             ImGui::FindWindowByName(desc->id) == nullptr);
    if (!is_missing && mode == EditorDockSanitizeMode::Custom && desc->closable) {
        return false;
    }
    const ImGuiID target_dock = detail::FindFallbackDockNodeForSlot(dockspace_id, desc->fallback_slot);
    if (target_dock == 0) {
        return false;
    }
    ImGui::DockBuilderDockWindow(desc->id, target_dock);
    detail::SetPanelDockOrder(desc->id, desc->default_dock_order);
    return true;
}

// Build a temporary single-panel maximized dock layout filling 100% of the dockspace work area.
// Never persisted to workspace files; callers must snapshot and restore the pre-maximize INI.
inline void BuildMaximizedSinglePanelDockLayout(ImGuiID dockspace_id,
                                                ImVec2 size,
                                                const char* panel_id) {
    if (dockspace_id == 0 || panel_id == nullptr || *panel_id == '\0') {
        return;
    }
    const float W = std::max(size.x, 320.0f);
    const float H = std::max(size.y, 240.0f);
    ImGuiID root = detail::CreateFreshDockspaceRoot(dockspace_id, ImVec2(W, H));
    ImGui::DockBuilderDockWindow(panel_id, root);
    detail::SetPanelDockOrder(panel_id, 0);
    detail::SetDockNodeSelectedTab(root, panel_id);
    ImGui::DockBuilderFinish(dockspace_id);
}

namespace detail {

inline void CollectDockSubtreeIds(const ImGuiDockNode* node,
                                  ImGuiID excluded_a,
                                  ImGuiID excluded_b,
                                  std::vector<ImGuiID>* out_ids) {
    if (node == nullptr || out_ids == nullptr) {
        return;
    }
    if (node->ID != 0 && node->ID != excluded_a && node->ID != excluded_b) {
        if (std::find(out_ids->begin(), out_ids->end(), node->ID) == out_ids->end()) {
            out_ids->push_back(node->ID);
        }
    }
    if (node->ChildNodes[0] != nullptr) {
        CollectDockSubtreeIds(node->ChildNodes[0], excluded_a, excluded_b, out_ids);
    }
    if (node->ChildNodes[1] != nullptr) {
        CollectDockSubtreeIds(node->ChildNodes[1], excluded_a, excluded_b, out_ids);
    }
}

inline bool HasBottomSplitAncestor(ImGuiID start_node_id, ImGuiID dockspace_id) {
    ImGuiDockNode* cur = ImGui::DockBuilderGetNode(start_node_id);
    while (cur != nullptr && cur->ParentNode != nullptr) {
        ImGuiDockNode* parent = cur->ParentNode;
        if (parent->SplitAxis == ImGuiAxis_Y &&
            parent->ChildNodes[0] == cur &&
            parent->ChildNodes[1] != nullptr) {
            return true;
        }
        if (parent->ID == dockspace_id) {
            break;
        }
        cur = parent;
    }
    return false;
}

} // namespace detail

// Inspect the actual live ImGui DockNode tree rooted at `dockspace_id` to identify all dock nodes
// located in the collapsible bottom drawer region beneath the primary workspace pane.
// Does NOT depend on a hardcoded panel-name allowlist, so redocked panels and custom workspaces
// preserve exact user layout semantics (S2.4.7c P2).
inline std::vector<ImGuiID> CollectBottomDrawerDockNodeIds(
        ImGuiID dockspace_id,
        EditorWorkspacePreset preset = EditorWorkspacePreset::Default) {
    std::vector<ImGuiID> bottom_ids;
    if (dockspace_id == 0) {
        return bottom_ids;
    }

    const ImGuiID viewport_dock_id = detail::FindLiveDockNodeForPanel("###scene_view3d", dockspace_id);
    ImGuiID anchor_dock_id = viewport_dock_id;

    // In Scripting, Python is the primary center pane above the collapsible console/asset strip,
    // while the right column stacks 3D Viewport above Inspector. Prefer Python as anchor when it
    // actually sits above a Y-split inside this dockspace; otherwise anchor on the 3D viewport.
    if (preset == EditorWorkspacePreset::Scripting) {
        const ImGuiID python_dock_id = detail::FindLiveDockNodeForPanel("###python", dockspace_id);
        if (python_dock_id != 0 && detail::HasBottomSplitAncestor(python_dock_id, dockspace_id)) {
            anchor_dock_id = python_dock_id;
        }
    }
    if (anchor_dock_id == 0) {
        if (ImGuiDockNode* central = ImGui::DockBuilderGetCentralNode(dockspace_id)) {
            anchor_dock_id = central->ID;
        }
    }
    if (anchor_dock_id == 0) {
        return bottom_ids;
    }

    ImGuiDockNode* cur = ImGui::DockBuilderGetNode(anchor_dock_id);
    while (cur != nullptr && cur->ParentNode != nullptr) {
        ImGuiDockNode* parent = cur->ParentNode;
        if (parent->SplitAxis == ImGuiAxis_Y &&
            parent->ChildNodes[0] == cur &&
            parent->ChildNodes[1] != nullptr) {
            detail::CollectDockSubtreeIds(
                    parent->ChildNodes[1], anchor_dock_id, viewport_dock_id, &bottom_ids);
        }
        if (parent->ID == dockspace_id) {
            break;
        }
        cur = parent;
    }
    return bottom_ids;
}

// Return whether `canonical_id` is currently docked inside the live bottom-drawer dock subtree.
// Always returns false for the non-collapsible 3D Viewport or any panel docked in Left/Right/floating.
inline bool IsPanelDockedInBottomDrawer(ImGuiID dockspace_id,
                                        EditorWorkspacePreset preset,
                                        std::string_view canonical_id) {
    const EditorPanelDescriptor* desc = FindEditorPanelDescriptor(canonical_id);
    if (desc == nullptr || !desc->closable) {
        return false;
    }
    const ImGuiID panel_dock_id = detail::FindLiveDockNodeForPanel(desc->id, dockspace_id);
    if (panel_dock_id == 0) {
        return false;
    }
    const std::vector<ImGuiID> bottom_ids = CollectBottomDrawerDockNodeIds(dockspace_id, preset);
    return std::find(bottom_ids.begin(), bottom_ids.end(), panel_dock_id) != bottom_ids.end();
}

namespace detail {

inline void ScaleDockSubtreeSizeRef(ImGuiDockNode* node,
                                    float sx,
                                    float sy,
                                    bool is_root,
                                    std::size_t* out_scaled_count) {
    if (node == nullptr) {
        return;
    }
    if (!is_root) {
        bool touched = false;
        if (sx != 1.0f) {
            const float base_x = node->SizeRef.x > 0.0f ? node->SizeRef.x : node->Size.x;
            if (base_x > 0.0f) {
                node->SizeRef.x = std::max(32.0f, base_x * sx);
                touched = true;
            }
            if (node->Size.x > 0.0f) {
                node->Size.x = std::max(32.0f, node->Size.x * sx);
            }
        }
        if (sy != 1.0f) {
            const float base_y = node->SizeRef.y > 0.0f ? node->SizeRef.y : node->Size.y;
            if (base_y > 0.0f) {
                node->SizeRef.y = std::max(32.0f, base_y * sy);
                touched = true;
            }
            if (node->Size.y > 0.0f) {
                node->Size.y = std::max(32.0f, node->Size.y * sy);
            }
        }
        if (touched && out_scaled_count != nullptr) {
            ++(*out_scaled_count);
        }
    }
    if (node->ChildNodes[0] != nullptr) {
        ScaleDockSubtreeSizeRef(node->ChildNodes[0], sx, sy, false, out_scaled_count);
    }
    if (node->ChildNodes[1] != nullptr) {
        ScaleDockSubtreeSizeRef(node->ChildNodes[1], sx, sy, false, out_scaled_count);
    }
}

inline float NodeEffectiveExtent(const ImGuiDockNode* node, ImGuiAxis axis) {
    if (node == nullptr) {
        return 0.0f;
    }
    const float ref_v = (axis == ImGuiAxis_X) ? node->SizeRef.x : node->SizeRef.y;
    const float cur_v = (axis == ImGuiAxis_X) ? node->Size.x : node->Size.y;
    return ref_v > 0.0f ? ref_v : cur_v;
}

} // namespace detail

// Proportionally rescale a live dockspace tree when the window resolution or DPI scale changes
// significantly (>=15% size delta or >=0.10 UI scale delta), enforce per-workspace 3D viewport
// minimum width/height floors (P2-1), and clamp floating windows/groups back into the work area.
inline EditorDockRescaleReport RescaleEditorDockLayoutForViewportChange(
        ImGuiID dockspace_id,
        ImVec2 work_pos,
        ImVec2 prev_size,
        ImVec2 new_size,
        float prev_scale,
        float new_scale,
        EditorWorkspacePreset preset = EditorWorkspacePreset::Default,
        bool force_rescale = false) {
    EditorDockRescaleReport report;
    if (dockspace_id == 0 || prev_size.x <= 64.0f || prev_size.y <= 64.0f ||
        new_size.x <= 64.0f || new_size.y <= 64.0f) {
        return report;
    }
    ImGuiDockNode* root = ImGui::DockBuilderGetNode(dockspace_id);
    if (root == nullptr) {
        return report;
    }

    const float clamped_prev_scale = std::clamp(prev_scale, 0.75f, 4.0f);
    const float clamped_new_scale = std::clamp(new_scale, 0.75f, 4.0f);
    const float rel_dx = std::abs(new_size.x - prev_size.x) / prev_size.x;
    const float rel_dy = std::abs(new_size.y - prev_size.y) / prev_size.y;
    const float rel_ds = std::abs(clamped_new_scale - clamped_prev_scale);

    const EditorWorkspaceLayoutSpec& spec = GetEditorWorkspaceLayoutSpec(preset);
    const float min_vp_w = std::min(new_size.x * 0.78f,
                                    std::max(new_size.x * spec.min_viewport_width_ratio,
                                             spec.min_viewport_width_dp * clamped_new_scale));
    const float min_vp_h = std::min(new_size.y * 0.78f,
                                    std::max(new_size.y * spec.min_viewport_height_ratio,
                                             spec.min_viewport_height_dp * clamped_new_scale));

    const ImGuiID vp_dock_id = detail::FindLiveDockNodeForPanel("###scene_view3d", dockspace_id);
    ImGuiDockNode* vp_node = vp_dock_id != 0 ? ImGui::DockBuilderGetNode(vp_dock_id) : nullptr;
    auto compute_axis_sibling_sum = [&](ImGuiAxis axis, std::vector<ImGuiDockNode*>* out_siblings) -> float {
        float sum = 0.0f;
        if (vp_node == nullptr) {
            return sum;
        }
        ImGuiDockNode* cur = vp_node;
        while (cur != nullptr && cur->ParentNode != nullptr && cur->ID != dockspace_id) {
            ImGuiDockNode* parent = cur->ParentNode;
            if (parent->IsSplitNode() && parent->SplitAxis == axis) {
                ImGuiDockNode* sibling =
                        (parent->ChildNodes[0] == cur) ? parent->ChildNodes[1] : parent->ChildNodes[0];
                if (sibling != nullptr) {
                    const float ext = detail::NodeEffectiveExtent(sibling, axis);
                    if (ext > 0.0f) {
                        sum += ext;
                        if (out_siblings != nullptr) {
                            out_siblings->push_back(sibling);
                        }
                    }
                }
            }
            cur = parent;
        }
        return sum;
    };

    const float pre_sib_w = compute_axis_sibling_sum(ImGuiAxis_X, nullptr);
    const float pre_sib_h = compute_axis_sibling_sum(ImGuiAxis_Y, nullptr);
    const float splitter_guard = 6.0f * clamped_new_scale;
    const bool viewport_violates_floor =
            vp_node != nullptr &&
            (((new_size.x - pre_sib_w) + 1.0f < min_vp_w && pre_sib_w > 1.0f) ||
             ((new_size.y - pre_sib_h) + 1.0f < min_vp_h && pre_sib_h > 1.0f));

    if (!force_rescale && rel_dx < 0.15f && rel_dy < 0.15f && rel_ds < 0.10f &&
        !viewport_violates_floor) {
        return report;
    }

    const float sx = new_size.x / prev_size.x;
    const float sy = new_size.y / prev_size.y;
    report.scale_x = sx;
    report.scale_y = sy;

    if (rel_dx >= 0.01f || rel_dy >= 0.01f || force_rescale) {
        detail::ScaleDockSubtreeSizeRef(root, sx, sy, true, &report.scaled_node_count);
        root->Size = new_size;
        root->SizeRef = new_size;
        report.rescaled = true;
    }

    // Enforce per-workspace 3D viewport minimum width and height floors (P2-1) by proportionally
    // compressing sidebar/drawer sibling subtrees along the viewport ancestor chain when needed.
    if (vp_node != nullptr) {
        std::vector<ImGuiDockNode*> x_siblings;
        const float cur_sib_w = compute_axis_sibling_sum(ImGuiAxis_X, &x_siblings);
        const float max_sib_w = std::max(0.0f, new_size.x - min_vp_w - splitter_guard);
        if (cur_sib_w > max_sib_w + 1.0f && cur_sib_w > 1.0f && !x_siblings.empty()) {
            const float factor_x = std::clamp(max_sib_w / cur_sib_w, 0.15f, 1.0f);
            for (ImGuiDockNode* sib : x_siblings) {
                detail::ScaleDockSubtreeSizeRef(sib, factor_x, 1.0f, false, &report.scaled_node_count);
            }
            // Update ancestor container widths on the viewport side so SizeRef sums stay consistent.
            ImGuiDockNode* cur = vp_node;
            while (cur != nullptr && cur->ParentNode != nullptr && cur->ID != dockspace_id) {
                ImGuiDockNode* parent = cur->ParentNode;
                if (parent->IsSplitNode() && parent->SplitAxis == ImGuiAxis_X) {
                    ImGuiDockNode* sib =
                            (parent->ChildNodes[0] == cur) ? parent->ChildNodes[1] : parent->ChildNodes[0];
                    const float p_w = detail::NodeEffectiveExtent(parent, ImGuiAxis_X);
                    const float s_w = detail::NodeEffectiveExtent(sib, ImGuiAxis_X);
                    if (p_w > s_w + 32.0f) {
                        cur->SizeRef.x = p_w - s_w;
                        cur->Size.x = p_w - s_w;
                    }
                }
                cur = parent;
            }
            report.viewport_floor_enforced = true;
            report.rescaled = true;
        }

        std::vector<ImGuiDockNode*> y_siblings;
        const float cur_sib_h = compute_axis_sibling_sum(ImGuiAxis_Y, &y_siblings);
        const float max_sib_h = std::max(0.0f, new_size.y - min_vp_h - splitter_guard);
        if (cur_sib_h > max_sib_h + 1.0f && cur_sib_h > 1.0f && !y_siblings.empty()) {
            const float factor_y = std::clamp(max_sib_h / cur_sib_h, 0.15f, 1.0f);
            for (ImGuiDockNode* sib : y_siblings) {
                detail::ScaleDockSubtreeSizeRef(sib, 1.0f, factor_y, false, &report.scaled_node_count);
            }
            ImGuiDockNode* cur = vp_node;
            while (cur != nullptr && cur->ParentNode != nullptr && cur->ID != dockspace_id) {
                ImGuiDockNode* parent = cur->ParentNode;
                if (parent->IsSplitNode() && parent->SplitAxis == ImGuiAxis_Y) {
                    ImGuiDockNode* sib =
                            (parent->ChildNodes[0] == cur) ? parent->ChildNodes[1] : parent->ChildNodes[0];
                    const float p_h = detail::NodeEffectiveExtent(parent, ImGuiAxis_Y);
                    const float s_h = detail::NodeEffectiveExtent(sib, ImGuiAxis_Y);
                    if (p_h > s_h + 32.0f) {
                        cur->SizeRef.y = p_h - s_h;
                        cur->Size.y = p_h - s_h;
                    }
                }
                cur = parent;
            }
            report.viewport_floor_enforced = true;
            report.rescaled = true;
        }
    }

    // Also clamp any floating panels or floating dock groups back into the new visible work area.
    std::vector<ImGuiID> clamped_roots;
    for (const auto& panel : GetEditorPanelRegistry()) {
        const ImGuiID panel_id = ImHashStr(panel.id);
        ImGuiWindowSettings* settings = ImGui::FindWindowSettingsByID(panel_id);
        ::ImGuiWindow* live_window = ImGui::FindWindowByName(panel.id);
        const ImGuiID active_dock_id =
                (live_window != nullptr && live_window->DockId != 0)
                        ? live_window->DockId
                        : (settings != nullptr ? settings->DockId : 0);
        ImGuiDockNode* active_node = active_dock_id != 0 ? ImGui::DockBuilderGetNode(active_dock_id) : nullptr;
        ImGuiDockNode* active_root = active_node != nullptr ? ImGui::DockNodeGetRootNode(active_node) : nullptr;
        if (active_root != nullptr && active_root->ID == dockspace_id) {
            continue;
        }
        if (active_root != nullptr && active_root->ID != dockspace_id) {
            if (std::find(clamped_roots.begin(), clamped_roots.end(), active_root->ID) ==
                clamped_roots.end()) {
                clamped_roots.push_back(active_root->ID);
                if (ClampFloatingDockNodeGroupToWorkArea(active_root, work_pos, new_size)) {
                    ++report.clamped_floating_count;
                }
            }
        } else if (settings != nullptr || live_window != nullptr) {
            if (ClampFloatingPanelSettingsToWorkArea(settings, live_window, work_pos, new_size)) {
                ++report.clamped_floating_count;
            }
        }
    }

    if (report.rescaled || report.clamped_floating_count > 0) {
        ImGui::MarkIniSettingsDirty();
    }
    return report;
}

// Whitelist sanitizer for ImGui INI content: retains only [Docking][Data] and [Window][<panel>]
// entries matching GetEditorPanelRegistry(), discarding leaked [Table], transient modals,
// FileBrowser pointer popups, dockspace host windows, and headless test windows.
inline std::string SanitizeEditorIniSettings(std::string_view raw_ini,
                                             EditorIniSanitizeStats* out_stats = nullptr) {
    EditorIniSanitizeStats stats;
    std::string out;
    out.reserve(std::min<std::size_t>(raw_ini.size(), 8192u));

    bool keep_current_section = false;
    std::size_t pos = 0;
    while (pos < raw_ini.size()) {
        std::size_t line_end = raw_ini.find('\n', pos);
        const bool has_nl = (line_end != std::string_view::npos);
        if (!has_nl) {
            line_end = raw_ini.size();
        }
        std::string_view line = raw_ini.substr(pos, line_end - pos);
        if (!line.empty() && line.back() == '\r') {
            line.remove_suffix(1);
        }
        pos = has_nl ? (line_end + 1) : raw_ini.size();

        if (line.size() >= 4 && line.front() == '[' && line.back() == ']') {
            const std::size_t mid = line.find("][");
            if (mid != std::string_view::npos) {
                const std::string_view sec_type = line.substr(1, mid - 1);
                const std::string_view sec_name = line.substr(mid + 2, line.size() - mid - 3);
                if (sec_type == "Docking" && sec_name == "Data") {
                    keep_current_section = true;
                    ++stats.kept_docking_sections;
                } else if (sec_type == "Window") {
                    if (IsRegisteredEditorPanelWindowName(sec_name)) {
                        keep_current_section = true;
                        ++stats.kept_window_sections;
                    } else {
                        keep_current_section = false;
                        ++stats.removed_window_sections;
                    }
                } else if (sec_type == "Table") {
                    keep_current_section = false;
                    ++stats.removed_table_sections;
                } else {
                    keep_current_section = false;
                    ++stats.removed_other_sections;
                }
            } else {
                keep_current_section = false;
                ++stats.removed_other_sections;
            }
            if (keep_current_section) {
                if (!out.empty() && out.back() != '\n') {
                    out.push_back('\n');
                }
                if (!out.empty()) {
                    out.push_back('\n');
                }
                out.append(line.data(), line.size());
                out.push_back('\n');
            }
            continue;
        }

        if (keep_current_section) {
            if (line.empty()) {
                continue;
            }
            out.append(line.data(), line.size());
            out.push_back('\n');
        }
    }

    if (out_stats != nullptr) {
        *out_stats = stats;
    }
    return out;
}

} // namespace gobot
