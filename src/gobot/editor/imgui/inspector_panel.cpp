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

void InspectorPanel::ClearInspectedNodes() {
    if (editor_inspector_ != nullptr) {
        Object::Delete(editor_inspector_);
        editor_inspector_ = nullptr;
    }
    inspected_node_ids_.clear();
    inspected_node_types_.clear();
}

void InspectorPanel::SyncSelection(const std::vector<Node*>& selected_nodes) {
    RebuildInspector(selected_nodes);
}

void InspectorPanel::RebuildInspector(const std::vector<Node*>& selected_nodes) {
    std::vector<Node*> live_nodes;
    std::vector<ObjectID> next_ids;
    std::vector<Type> next_types;
    live_nodes.reserve(selected_nodes.size());
    next_ids.reserve(selected_nodes.size());
    next_types.reserve(selected_nodes.size());
    for (Node* node : selected_nodes) {
        if (node != nullptr && !node->IsDeletedInUndo()) {
            live_nodes.push_back(node);
            next_ids.push_back(node->GetInstanceId());
            next_types.push_back(node->GetType());
        }
    }

    if (next_ids == inspected_node_ids_ && next_types == inspected_node_types_) {
        return;
    }

    ClearInspectedNodes();

    inspected_node_ids_ = std::move(next_ids);
    inspected_node_types_ = std::move(next_types);
    if (inspected_node_ids_.empty()) {
        return;
    }

    if (live_nodes.size() == 1) {
        Variant variant(live_nodes.front());
        editor_inspector_ = Object::New<EditorInspector>(variant);
    } else {
        std::vector<Variant> variants;
        variants.reserve(live_nodes.size());
        for (Node* node : live_nodes) {
            variants.emplace_back(node);
        }
        editor_inspector_ = Object::New<EditorInspector>(std::move(variants));
    }

    if (filter_ != nullptr) {
        editor_inspector_->SetPropertyFilter(filter_->InputBuf);
    }
    AddChild(editor_inspector_);
}

void InspectorPanel::OnImGuiContent() {
    const std::vector<Node*> selected_nodes = Editor::GetInstance()->GetSelectedNodes();
    RebuildInspector(selected_nodes);

    const float frame_height = ImGui::GetFrameHeight();
    const float content_right = ImGui::GetCursorScreenPos().x + ImGui::GetContentRegionAvail().x;
    const float icon_button_width = frame_height;

    if (!editor_inspector_) {
        ImGui::TextUnformatted("No node selected");
        return;
    }

    if (editor_inspector_->IsMultiTarget()) {
        const std::size_t count = selected_nodes.size();
        bool same_type = !inspected_node_types_.empty();
        for (std::size_t i = 1; i < inspected_node_types_.size(); ++i) {
            if (inspected_node_types_[i] != inspected_node_types_.front()) {
                same_type = false;
                break;
            }
        }
        if (same_type) {
            const float icon_size = ImGui::GetTextLineHeight();
            DrawEditorIcon(GetTypeEditorIcon(inspected_node_types_.front()), {icon_size, icon_size});
            ImGui::SameLine();
            ImGui::Text("%zu %s selected", count, inspected_node_types_.front().get_name().data());
        } else {
            ImGui::Text("%zu nodes selected (mixed types)", count);
        }
        bool any_runtime = false;
        for (Node* node : selected_nodes) {
            if (Editor::GetInstance()->IsRuntimeNode(node)) {
                any_runtime = true;
                break;
            }
        }
        if (any_runtime) {
            ImGui::TextDisabled("Runtime state (multi-selection)");
        } else {
            ImGui::TextDisabled("Editing common properties across selected nodes");
        }
    } else {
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
            if (display_info.is_local_child && display_info.is_outermost_instance_root) {
                if (!display_info.source_scene_path.empty()) {
                    ImGui::TextDisabled("Local Scene Instance: %s", display_info.source_scene_path.c_str());
                } else {
                    ImGui::TextDisabled("Local Scene Instance");
                }
                DrawHoverTooltip("Local nested scene instance authored inside an enclosing scene instance. Owns its own property overrides.");
            } else if (display_info.is_outermost_instance_root) {
                if (!display_info.source_scene_path.empty()) {
                    ImGui::TextDisabled("Scene Instance: %s", display_info.source_scene_path.c_str());
                } else {
                    ImGui::TextDisabled("Scene Instance");
                }
            } else if (display_info.is_local_child) {
                if (!display_info.enclosing_instance_name.empty()) {
                    ImGui::TextDisabled("Local Child (inside %s)", display_info.enclosing_instance_name.c_str());
                } else {
                    ImGui::TextDisabled("Local Child");
                }
                DrawHoverTooltip("Local child authored in this scene. Property edits apply directly to this node.");
            } else if (display_info.is_inherited) {
                if (!display_info.source_scene_path.empty()) {
                    ImGui::TextDisabled("Inherited (%s)  [%s]",
                                        display_info.relative_override_path.c_str(),
                                        display_info.source_scene_path.c_str());
                } else {
                    ImGui::TextDisabled("Inherited (%s)", display_info.relative_override_path.c_str());
                }
                DrawHoverTooltip("Structure is read-only. Property edits are stored as overrides on the owning scene instance.");
            }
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
