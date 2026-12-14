/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * This file is created by Qiqi Wu, 23-3-20
 * SPDX-License-Identifier: Apache-2.0
 */

#include "gobot/editor/imgui/inspector_panel.hpp"
#include "gobot/editor/editor.hpp"
#include "gobot/editor/imgui/scene_editor_panel.hpp"
#include "gobot/editor/property_inspector/editor_inspector.hpp"
#include "gobot/editor/imgui/type_icons.hpp"
#include "gobot/scene/node_3d.hpp"
#include "imgui_extension/icon_fonts/icons_material_design_icons.h"

#include "imgui.h"
#include "imgui_stdlib.h"

#include <algorithm>

namespace gobot {
namespace {

void DrawHoverTooltip(const char* text) {
    if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayNormal | ImGuiHoveredFlags_NoSharedDelay)) {
        ImGui::SetTooltip("%s", text);
    }
}

} // namespace

InspectorPanel::InspectorPanel() {
    SetName("InspectorPanel");
    SetImGuiWindow(ICON_MDI_INFORMATION " Inspector", "inspector");

    filter_ = new ImGuiTextFilter();
}

InspectorPanel::~InspectorPanel() {
    delete filter_;
}

void InspectorPanel::RebuildInspector(Node* selected) {
    ObjectID selected_id{};
    if (selected != nullptr) {
        selected_id = selected->GetInstanceId();
    }

    if (selected == inspected_node_ &&
        selected_id == inspected_node_id_ &&
        (selected == nullptr || editor_inspector_->GetVariantCache().type == selected->GetType())) {
        return;
    }

    if (editor_inspector_) {
        Object::Delete(editor_inspector_);
        editor_inspector_ = nullptr;
    }

    inspected_node_ = selected;
    inspected_node_id_ = selected_id;
    if (!inspected_node_) {
        return;
    }

    Variant variant(inspected_node_);
    editor_inspector_ = Object::New<EditorInspector>(variant);
    if (filter_ != nullptr) {
        editor_inspector_->SetPropertyFilter(filter_->InputBuf);
    }
    AddChild(editor_inspector_);
}

void InspectorPanel::OnImGuiContent() {
    RebuildInspector(Editor::GetInstance()->GetSelected());

    const float frame_height = ImGui::GetFrameHeight();
    const float content_right = ImGui::GetCursorScreenPos().x + ImGui::GetContentRegionAvail().x;
    const float icon_button_width = frame_height;

    if (!editor_inspector_) {
        ImGui::TextUnformatted("No node selected");
        return;
    }

    auto& cache = editor_inspector_->GetVariantCache();
    auto* property_name = editor_inspector_->GetNameProperty();
    auto* inspected_node = Object::PointerCastTo<Node>(cache.object);
    const bool runtime_node = Editor::GetInstance()->IsRuntimeNode(inspected_node);

    const float icon_size = ImGui::GetTextLineHeight();
    DrawEditorIcon(GetTypeEditorIcon(cache.type), {icon_size, icon_size});
    if (ImGui::IsItemHovered()) {
        ImGui::BeginTooltip();
        ImGui::Text("Selected type: %s", cache.type.get_name().data());
        ImGui::TextUnformatted("Properties are grouped by inheritance below.");
        ImGui::EndTooltip();
    }


    if (property_name) {
        ImGui::SameLine();
        auto str = property_name->GetValue().to_string();
        const float name_input_width = std::max(48.0f, content_right - ImGui::GetCursorScreenPos().x);
        ImGui::SetNextItemWidth(name_input_width);
        const bool name_read_only = runtime_node || property_name->IsPropertyReadOnly();
        if (name_read_only) {
            ImGui::BeginDisabled();
        }
        const bool name_changed = ImGui::InputText(fmt::format("##{}", property_name->GetPropertyName()).c_str(), &str);
        if (name_read_only) {
            ImGui::EndDisabled();
        }
        if (!name_read_only && name_changed) {
            property_name->SetValue(str);
        }
        if (runtime_node) {
            DrawHoverTooltip("Runtime node name. Rename is disabled while Play Mode is active.");
        } else if (property_name->IsPropertyReadOnly()) {
            DrawHoverTooltip("Inherited node name is read-only inside a scene instance. Edit the source scene to rename it.");
        } else {
            DrawHoverTooltip("Selected node name. Editing this renames the node in SceneTree.");
        }
    }

    if (runtime_node) {
        ImGui::TextDisabled("Runtime state");
        DrawHoverTooltip("Showing the active Play Mode clone. Inspector edits are temporary and are not saved to the edited scene.");
    } else if (inspected_node != nullptr) {
        const SceneTreeNodeDisplayInfo display_info = SceneEditorPanel::DescribeNode(
                inspected_node, Editor::GetInstance()->GetEditedSceneRoot());
        if (display_info.is_outermost_instance_root) {
            if (!display_info.source_scene_path.empty()) {
                ImGui::TextDisabled("Scene Instance: %s", display_info.source_scene_path.c_str());
            } else {
                ImGui::TextDisabled("Scene Instance");
            }
        } else if (display_info.is_inherited) {
            if (!display_info.source_scene_path.empty()) {
                ImGui::TextDisabled("Inherited (%s)  [%s]",
                                    display_info.relative_override_path.c_str(),
                                    display_info.source_scene_path.c_str());
            } else {
                ImGui::TextDisabled("Inherited (%s)", display_info.relative_override_path.c_str());
            }
            DrawHoverTooltip("Structure is read-only. Property edits are stored as overrides on the outermost scene instance.");
        }
    }

    filter_->Draw("###PropertyFilter", ImGui::GetContentRegionAvail().x);
    DrawHoverTooltip("Filter visible properties by name");
    editor_inspector_->SetPropertyFilter(filter_->InputBuf);

    if(!filter_->IsActive()) {
        ImGui::SameLine();
        ImGui::SetCursorPosX(ImGui::GetFontSize() * 0.5f);
        ImGui::TextUnformatted("Filter Properties");
        ImGui::SameLine();
        ImGui::SetCursorPosX(ImGui::GetContentRegionMax().x - icon_button_width);
        ImGui::TextUnformatted(ICON_MDI_MAGNIFY);
    }

}

}
