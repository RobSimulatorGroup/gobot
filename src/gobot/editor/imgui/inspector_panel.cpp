/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * This file is created by Qiqi Wu, 23-3-20
 * SPDX-License-Identifier: Apache-2.0
 */

#include "gobot/editor/imgui/inspector_panel.hpp"
#include "gobot/editor/editor.hpp"
#include "gobot/editor/imgui/imgui_utilities.hpp"
#include "gobot/editor/imgui/scene_editor_panel.hpp"
#include "gobot/editor/property_inspector/editor_inspector.hpp"
#include "gobot/editor/imgui/type_icons.hpp"
#include "gobot/scene/node_3d.hpp"
#include "imgui_extension/icon_fonts/icons_material_design_icons.h"

#include "imgui.h"
#include "imgui_internal.h"
#include "imgui_stdlib.h"

#include <algorithm>
#include <string>

namespace gobot {
namespace {

void DrawHoverTooltip(const char* text) {
    if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayNormal | ImGuiHoveredFlags_NoSharedDelay)) {
        ImGui::SetTooltip("%s", text);
    }
}

std::string ExtractPathFilename(const std::string& path) {
    const std::size_t slash = path.find_last_of("/\\");
    if (slash == std::string::npos || slash + 1 >= path.size()) {
        return path;
    }
    return path.substr(slash + 1);
}

void DrawElidedProvenanceRow(const std::string& summary_text,
                             const std::string& tooltip_text,
                             const std::string& open_source_scene_path,
                             std::string* out_pending_open_path) {
    const ImGuiStyle& style = ImGui::GetStyle();
    const float row_start_x = ImGui::GetCursorPosX();
    const float avail_x = ImGui::GetContentRegionAvail().x;
    const bool has_open_button = !open_source_scene_path.empty() && out_pending_open_path != nullptr;
    const float open_button_width = has_open_button
            ? (ImGui::CalcTextSize(ICON_MDI_OPEN_IN_NEW).x + style.FramePadding.x * 2.0f)
            : 0.0f;

    const char* text_begin = summary_text.c_str();
    const char* text_end = text_begin + summary_text.size();
    const ImVec2 text_size = ImGui::CalcTextSize(text_begin, text_end, false, 0.0f);
    const ImGuiUtilities::PropertyLabelLayout layout = ImGuiUtilities::ComputePropertyLabelLayout(
            avail_x, text_size.x, open_button_width, style.ItemInnerSpacing.x, has_open_button);

    bool text_hovered = false;
    ::ImGuiWindow* window = ImGui::GetCurrentWindow();
    ImGui::PushStyleColor(ImGuiCol_Text, ImGui::GetStyleColorVec4(ImGuiCol_TextDisabled));
    if (!window->SkipItems) {
        const ImVec2 text_pos(window->DC.CursorPos.x,
                              window->DC.CursorPos.y + window->DC.CurrLineTextBaseOffset);
        const ImRect bb(text_pos, ImVec2(text_pos.x + layout.label_width, text_pos.y + text_size.y));
        ImGui::ItemSize(ImVec2(layout.label_width, text_size.y), 0.0f);
        if (ImGui::ItemAdd(bb, 0) && layout.label_width > 0.0f && !summary_text.empty()) {
            if (layout.label_truncated) {
                ImGui::RenderTextEllipsis(window->DrawList,
                                          bb.Min,
                                          bb.Max,
                                          bb.Max.x,
                                          text_begin,
                                          text_end,
                                          &text_size);
            } else {
                ImGui::RenderTextClippedEx(window->DrawList,
                                           bb.Min,
                                           ImVec2(bb.Max.x + 1.0f, bb.Max.y),
                                           text_begin,
                                           text_end,
                                           &text_size,
                                           ImVec2(0.0f, 0.0f));
            }
            const ImGuiHoveredFlags hover_flags =
                    (layout.label_truncated ? ImGuiHoveredFlags_DelayShort
                                            : ImGuiHoveredFlags_DelayNormal) |
                    ImGuiHoveredFlags_NoSharedDelay;
            text_hovered = ImGui::IsItemHovered(hover_flags);
        }
    }
    ImGui::PopStyleColor();

    if (text_hovered && (!tooltip_text.empty() || layout.label_truncated)) {
        ImGui::BeginTooltip();
        if (!tooltip_text.empty()) {
            ImGui::TextUnformatted(tooltip_text.c_str());
        } else {
            ImGui::TextUnformatted(summary_text.c_str());
        }
        ImGui::EndTooltip();
    }

    if (layout.show_action) {
        ImGui::SameLine(0.0f, 0.0f);
        ImGui::SetCursorPosX(row_start_x + layout.action_x);
        ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.0f, 0.0f, 0.0f, 0.0f));
        ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ImGui::GetStyleColorVec4(ImGuiCol_HeaderHovered));
        ImGui::PushStyleColor(ImGuiCol_ButtonActive, ImGui::GetStyleColorVec4(ImGuiCol_HeaderActive));
        if (ImGui::SmallButton(ICON_MDI_OPEN_IN_NEW "##InspectorOpenSourceScene")) {
            *out_pending_open_path = open_source_scene_path;
        }
        ImGui::PopStyleColor(3);
        if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayShort | ImGuiHoveredFlags_NoSharedDelay)) {
            ImGui::BeginTooltip();
            ImGui::TextUnformatted("Open source scene");
            ImGui::Separator();
            ImGui::TextUnformatted(open_source_scene_path.c_str());
            ImGui::EndTooltip();
        }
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
                const std::string summary = !display_info.source_scene_path.empty()
                        ? ("Local Scene Instance: " + ExtractPathFilename(display_info.source_scene_path))
                        : std::string("Local Scene Instance");
                std::string tooltip;
                if (!display_info.source_scene_path.empty()) {
                    tooltip = "Source Scene: " + display_info.source_scene_path + "\n";
                }
                tooltip += "Local nested scene instance authored inside an enclosing scene instance. Owns its own property overrides.";
                DrawElidedProvenanceRow(summary, tooltip, display_info.source_scene_path, &pending_open_source_scene_path_);
            } else if (display_info.is_outermost_instance_root) {
                const std::string summary = !display_info.source_scene_path.empty()
                        ? ("Scene Instance: " + ExtractPathFilename(display_info.source_scene_path))
                        : std::string("Scene Instance");
                std::string tooltip;
                if (!display_info.source_scene_path.empty()) {
                    tooltip = "Source Scene: " + display_info.source_scene_path + "\n";
                }
                tooltip += "Scene instance root. Property edits on descendants are stored as overrides on this instance.";
                DrawElidedProvenanceRow(summary, tooltip, display_info.source_scene_path, &pending_open_source_scene_path_);
            } else if (display_info.is_local_child) {
                const std::string summary = !display_info.enclosing_instance_name.empty()
                        ? ("Local Child (inside " + display_info.enclosing_instance_name + ")")
                        : std::string("Local Child");
                const std::string tooltip =
                        summary + "\nLocal child authored in this scene. Property edits apply directly to this node.";
                DrawElidedProvenanceRow(summary, tooltip, {}, nullptr);
            } else if (display_info.is_inherited) {
                std::string summary;
                if (!display_info.source_scene_path.empty()) {
                    summary = "Inherited [" + ExtractPathFilename(display_info.source_scene_path) + "] " +
                              display_info.relative_override_path;
                } else {
                    summary = "Inherited (" + display_info.relative_override_path + ")";
                }
                std::string tooltip;
                if (!display_info.source_scene_path.empty()) {
                    tooltip += "Source Scene: " + display_info.source_scene_path + "\n";
                }
                if (!display_info.relative_override_path.empty()) {
                    tooltip += "Override Path: " + display_info.relative_override_path + "\n";
                }
                tooltip += "Structure is read-only. Property edits are stored as overrides on the owning scene instance.";
                DrawElidedProvenanceRow(summary, tooltip, display_info.source_scene_path, &pending_open_source_scene_path_);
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

void InspectorPanel::End() {
    ImGuiWindow::End();
    if (!pending_open_source_scene_path_.empty()) {
        std::string path = std::move(pending_open_source_scene_path_);
        pending_open_source_scene_path_.clear();
        if (auto* editor = Editor::GetInstanceOrNull(); editor != nullptr) {
            editor->RequestOpenSceneFromPath(path);
        }
    }
}

}
