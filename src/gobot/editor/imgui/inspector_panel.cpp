/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * This file is created by Qiqi Wu, 23-3-20
 * SPDX-License-Identifier: Apache-2.0
 */

#include "gobot/editor/imgui/inspector_panel.hpp"
#include "gobot/editor/editor.hpp"
#include "gobot/main/engine_context.hpp"
#include "gobot/editor/imgui/imgui_utilities.hpp"
#include "gobot/editor/imgui/scene_editor_panel.hpp"
#include "gobot/editor/property_inspector/editor_inspector.hpp"
#include "gobot/editor/scene_authoring.hpp"
#include "gobot/editor/imgui/type_icons.hpp"
#include "gobot/scene/joint_3d.hpp"
#include "gobot/scene/node_3d.hpp"
#include "gobot/scene/robot_3d.hpp"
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

bool ContainsCaseInsensitiveInspector(const std::string& text, const std::string& query) {
    if (query.empty()) {
        return true;
    }
    auto lower = [](std::string s) {
        std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) {
            return static_cast<char>(std::tolower(c));
        });
        return s;
    };
    return lower(text).find(lower(query)) != std::string::npos;
}

void DrawElidedProvenanceRow(const std::string& summary_text,
                             const std::string& tooltip_text,
                             const std::string& open_source_scene_path,
                             std::string* out_pending_open_path,
                             bool show_replace_button,
                             bool replace_enabled,
                             const std::string& replace_disabled_reason,
                             bool* out_replace_clicked,
                             Node* drop_replace_target,
                             ObjectID* out_drop_replace_node_id,
                             std::string* out_drop_replace_path,
                             ImRect* out_drop_rect = nullptr) {
    const ImGuiStyle& style = ImGui::GetStyle();
    const float row_start_x = ImGui::GetCursorPosX();
    const float avail_x = ImGui::GetContentRegionAvail().x;
    const bool has_open_button = !open_source_scene_path.empty() && out_pending_open_path != nullptr;
    const bool has_replace_button = show_replace_button && out_replace_clicked != nullptr;
    const float open_button_width = has_open_button
            ? (ImGui::CalcTextSize(ICON_MDI_OPEN_IN_NEW).x + style.FramePadding.x * 2.0f)
            : 0.0f;
    const float replace_button_width = has_replace_button
            ? (ImGui::CalcTextSize(ICON_MDI_SWAP_HORIZONTAL).x + style.FramePadding.x * 2.0f)
            : 0.0f;
    const bool has_any_action = has_open_button || has_replace_button;
    const float total_action_width =
            replace_button_width +
            open_button_width +
            ((has_open_button && has_replace_button) ? style.ItemInnerSpacing.x : 0.0f);

    const char* text_begin = summary_text.c_str();
    const char* text_end = text_begin + summary_text.size();
    const ImVec2 text_size = ImGui::CalcTextSize(text_begin, text_end, false, 0.0f);
    const ImGuiUtilities::PropertyLabelLayout layout = ImGuiUtilities::ComputePropertyLabelLayout(
            avail_x, text_size.x, total_action_width, style.ItemInnerSpacing.x, has_any_action);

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

            // Allow dropping a .jscn anywhere along an editable instance's provenance row to replace it.
            const float drop_right_x = has_any_action
                    ? (window->Pos.x - window->Scroll.x + row_start_x + layout.action_x - style.ItemInnerSpacing.x)
                    : (window->Pos.x - window->Scroll.x + row_start_x + avail_x);
            const ImRect drop_rect(
                    ImVec2(bb.Min.x, std::min(bb.Min.y, window->DC.CursorPos.y - style.FramePadding.y)),
                    ImVec2(std::max(bb.Max.x, drop_right_x), bb.Max.y + style.FramePadding.y));
            if (out_drop_rect != nullptr && drop_replace_target != nullptr) {
                *out_drop_rect = drop_rect;
            }
            if (drop_replace_target != nullptr && out_drop_replace_node_id != nullptr &&
                out_drop_replace_path != nullptr &&
                ImGui::BeginDragDropTargetCustom(drop_rect, window->GetID("##InspectorProvenanceDropTarget"))) {
                const ImGuiPayload* peek = ImGui::AcceptDragDropPayload(
                        "GobotSceneResource",
                        ImGuiDragDropFlags_AcceptPeekOnly | ImGuiDragDropFlags_AcceptNoDrawDefaultRect);
                if (peek != nullptr && peek->Data != nullptr && peek->DataSize > 0) {
                    const std::string candidate_path(static_cast<const char*>(peek->Data));
                    auto* editor = Editor::GetInstanceOrNull();
                    const std::string owner_path =
                            (editor != nullptr && editor->GetEngineContext() != nullptr &&
                             !editor->GetEngineContext()->GetSceneSourcePath().empty())
                                    ? editor->GetEngineContext()->GetSceneSourcePath()
                                    : (editor != nullptr ? editor->GetCurrentScenePath() : std::string());
                    const ReplaceSceneInstancePreview preview = SceneAuthoring::InspectReplaceSceneInstance(
                            drop_replace_target,
                            candidate_path,
                            editor != nullptr ? editor->GetEditedSceneRoot() : nullptr,
                            owner_path,
                            editor == nullptr || editor->IsSceneTreeReadOnly());
                    const ImU32 border_col = !preview.valid
                            ? IM_COL32(245, 76, 76, 240)
                            : (preview.HasPotentialDataLoss()
                                       ? IM_COL32(245, 188, 66, 240)
                                       : IM_COL32(48, 224, 148, 240));
                    window->DrawList->AddRect(drop_rect.Min, drop_rect.Max, border_col, 2.0f, 0, 1.8f);
                    ImGui::BeginTooltip();
                    if (preview.valid) {
                        ImGui::TextColored({0.35f, 0.92f, 0.58f, 1.0f},
                                           "%s Replace '%s' with '%s'",
                                           ICON_MDI_SWAP_HORIZONTAL,
                                           drop_replace_target->GetName().c_str(),
                                           preview.replacement_asset.file_name.c_str());
                        if (preview.HasPotentialDataLoss()) {
                            ImGui::TextColored({0.96f, 0.74f, 0.26f, 1.0f},
                                               "%s Confirmation required: %zu incompatible override(s), %zu local child(ren).",
                                               ICON_MDI_ALERT,
                                               preview.incompatible_overrides.size(),
                                               preview.local_child_count);
                        }
                    } else {
                        ImGui::TextColored({0.96f, 0.36f, 0.36f, 1.0f},
                                           "%s %s",
                                           ICON_MDI_ALERT_CIRCLE,
                                           preview.reason.c_str());
                    }
                    ImGui::EndTooltip();

                    const ImGuiPayload* delivered = ImGui::AcceptDragDropPayload(
                            "GobotSceneResource", ImGuiDragDropFlags_AcceptNoDrawDefaultRect);
                    if (delivered != nullptr && delivered->IsDelivery()) {
                        if (preview.valid) {
                            *out_drop_replace_node_id = drop_replace_target->GetInstanceId();
                            *out_drop_replace_path = candidate_path;
                        } else if (editor != nullptr && !preview.reason.empty()) {
                            editor->SetAuthoringStatusNotice(true, preview.reason);
                        }
                    }
                }
                ImGui::EndDragDropTarget();
            }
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
        if (has_replace_button) {
            if (!replace_enabled) {
                ImGui::BeginDisabled();
            }
            if (ImGui::SmallButton(ICON_MDI_SWAP_HORIZONTAL "##InspectorReplaceSceneInstance") && replace_enabled) {
                *out_replace_clicked = true;
            }
            if (!replace_enabled) {
                ImGui::EndDisabled();
            }
            if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled |
                                     ImGuiHoveredFlags_DelayShort |
                                     ImGuiHoveredFlags_NoSharedDelay)) {
                ImGui::BeginTooltip();
                if (replace_enabled) {
                    ImGui::TextUnformatted("Replace Scene Instance / Tool...");
                    ImGui::TextDisabled("Tip: You can also drag a .jscn file directly onto this row.");
                } else {
                    ImGui::TextUnformatted("Replace Scene Instance / Tool (Locked)");
                    if (!replace_disabled_reason.empty()) {
                        ImGui::Separator();
                        ImGui::PushTextWrapPos(ImGui::GetFontSize() * 26.0f);
                        ImGui::TextUnformatted(replace_disabled_reason.c_str());
                        ImGui::PopTextWrapPos();
                    }
                }
                ImGui::EndTooltip();
            }
            if (has_open_button) {
                ImGui::SameLine(0.0f, style.ItemInnerSpacing.x);
            }
        }
        if (has_open_button) {
            if (ImGui::SmallButton(ICON_MDI_OPEN_IN_NEW "##InspectorOpenSourceScene")) {
                *out_pending_open_path = open_source_scene_path;
            }
            if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayShort | ImGuiHoveredFlags_NoSharedDelay)) {
                ImGui::BeginTooltip();
                ImGui::TextUnformatted("Open source scene");
                ImGui::Separator();
                ImGui::TextUnformatted(open_source_scene_path.c_str());
                ImGui::EndTooltip();
            }
        }
        ImGui::PopStyleColor(3);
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
    has_last_provenance_drop_rect_ = false;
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
            auto* editor = Editor::GetInstance();
            const Node* edited_root = editor->GetEditedSceneRoot();
            const SceneTreeNodeDisplayInfo display_info = SceneEditorPanel::DescribeNode(
                    inspected_node, edited_root);
            const bool show_replace_instance =
                    !editor->IsSceneTreeReadOnly() &&
                    display_info.is_outermost_instance_root &&
                    inspected_node != edited_root &&
                    inspected_node->GetParent() != nullptr;
            std::string replace_lock_reason;
            const bool can_replace_instance =
                    show_replace_instance &&
                    inspected_node->GetParent()->CanEditChildren(inspected_node, &replace_lock_reason);
            bool replace_clicked = false;
            if (display_info.is_local_child && display_info.is_outermost_instance_root) {
                const std::string summary = !display_info.source_scene_path.empty()
                        ? ("Local Scene Instance: " + ExtractPathFilename(display_info.source_scene_path))
                        : std::string("Local Scene Instance");
                std::string tooltip;
                if (!display_info.source_scene_path.empty()) {
                    tooltip = "Source Scene: " + display_info.source_scene_path + "\n";
                }
                tooltip += "Local nested scene instance authored inside an enclosing scene instance. Owns its own property overrides.";
                ImRect recorded_drop_rect{};
                DrawElidedProvenanceRow(summary,
                                        tooltip,
                                        display_info.source_scene_path,
                                        &pending_open_source_scene_path_,
                                        show_replace_instance,
                                        can_replace_instance,
                                        replace_lock_reason,
                                        &replace_clicked,
                                        can_replace_instance ? inspected_node : nullptr,
                                        &pending_replace_instance_node_id_,
                                        &pending_replace_scene_path_,
                                        &recorded_drop_rect);
                if (can_replace_instance && recorded_drop_rect.GetWidth() > 0.0f && recorded_drop_rect.GetHeight() > 0.0f) {
                    has_last_provenance_drop_rect_ = true;
                    last_provenance_drop_min_x_ = recorded_drop_rect.Min.x;
                    last_provenance_drop_min_y_ = recorded_drop_rect.Min.y;
                    last_provenance_drop_max_x_ = recorded_drop_rect.Max.x;
                    last_provenance_drop_max_y_ = recorded_drop_rect.Max.y;
                }
            } else if (display_info.is_outermost_instance_root) {
                const std::string summary = !display_info.source_scene_path.empty()
                        ? ("Scene Instance: " + ExtractPathFilename(display_info.source_scene_path))
                        : std::string("Scene Instance");
                std::string tooltip;
                if (!display_info.source_scene_path.empty()) {
                    tooltip = "Source Scene: " + display_info.source_scene_path + "\n";
                }
                tooltip += "Scene instance root. Property edits on descendants are stored as overrides on this instance.";
                ImRect recorded_drop_rect{};
                DrawElidedProvenanceRow(summary,
                                        tooltip,
                                        display_info.source_scene_path,
                                        &pending_open_source_scene_path_,
                                        show_replace_instance,
                                        can_replace_instance,
                                        replace_lock_reason,
                                        &replace_clicked,
                                        can_replace_instance ? inspected_node : nullptr,
                                        &pending_replace_instance_node_id_,
                                        &pending_replace_scene_path_,
                                        &recorded_drop_rect);
                if (can_replace_instance && recorded_drop_rect.GetWidth() > 0.0f && recorded_drop_rect.GetHeight() > 0.0f) {
                    has_last_provenance_drop_rect_ = true;
                    last_provenance_drop_min_x_ = recorded_drop_rect.Min.x;
                    last_provenance_drop_min_y_ = recorded_drop_rect.Min.y;
                    last_provenance_drop_max_x_ = recorded_drop_rect.Max.x;
                    last_provenance_drop_max_y_ = recorded_drop_rect.Max.y;
                }
            } else if (display_info.is_local_child) {
                const std::string summary = !display_info.enclosing_instance_name.empty()
                        ? ("Local Child (inside " + display_info.enclosing_instance_name + ")")
                        : std::string("Local Child");
                const std::string tooltip =
                        summary + "\nLocal child authored in this scene. Property edits apply directly to this node.";
                DrawElidedProvenanceRow(summary, tooltip, {}, nullptr, false, false, {}, nullptr, nullptr, nullptr, nullptr);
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
                DrawElidedProvenanceRow(summary,
                                        tooltip,
                                        display_info.source_scene_path,
                                        &pending_open_source_scene_path_,
                                        false,
                                        false,
                                        {},
                                        nullptr,
                                        nullptr,
                                        nullptr,
                                        nullptr);
            }
            if (replace_clicked) {
                RequestOpenReplaceInstanceDialog(inspected_node);
            }
        }
    }

    const float filter_avail_w = std::max(40.0f, ImGui::GetContentRegionAvail().x);
    const bool has_filter_text = filter_->InputBuf[0] != '\0';
    const float clear_btn_w = has_filter_text
            ? (ImGui::GetFrameHeight() + ImGui::GetStyle().ItemInnerSpacing.x)
            : 0.0f;
    ImGui::SetNextItemWidth(std::max(40.0f, filter_avail_w - clear_btn_w));
    const char* filter_hint = (filter_avail_w >= 175.0f)
            ? (ICON_MDI_MAGNIFY " Filter Properties...")
            : (ICON_MDI_MAGNIFY " Filter...");
    if (ImGui::InputTextWithHint("###PropertyFilter",
                                 filter_hint,
                                 filter_->InputBuf,
                                 IM_ARRAYSIZE(filter_->InputBuf))) {
        filter_->Build();
    }
    DrawHoverTooltip("Filter visible properties by name");
    if (has_filter_text) {
        ImGui::SameLine(0.0f, ImGui::GetStyle().ItemInnerSpacing.x);
        if (ImGui::Button(ICON_MDI_CLOSE "##ClearPropertyFilter",
                          ImVec2(ImGui::GetFrameHeight(), ImGui::GetFrameHeight()))) {
            filter_->Clear();
        }
        DrawHoverTooltip("Clear property filter");
    }
    editor_inspector_->SetPropertyFilter(filter_->InputBuf);
}

void InspectorPanel::RequestOpenReplaceInstanceDialog(Node* node) {
    if (node == nullptr) {
        return;
    }
    auto* editor = Editor::GetInstanceOrNull();
    if (editor == nullptr || editor->IsSceneTreeReadOnly()) {
        return;
    }
    replace_dialog_node_id_ = node->GetInstanceId();
    replace_dialog_search_.clear();
    replace_dialog_candidates_ = SceneAuthoring::FindProjectSceneFiles();
    // When replacing a mounted sub-robot on a Joint3D, prioritize Robot3D assets at the top of the list.
    const bool mounted_on_joint = Object::PointerCastTo<Joint3D>(node->GetParent()) != nullptr &&
                                  Object::PointerCastTo<Robot3D>(node) != nullptr;
    if (mounted_on_joint) {
        std::stable_sort(replace_dialog_candidates_.begin(),
                         replace_dialog_candidates_.end(),
                         [](const std::string& a, const std::string& b) {
                             const auto sa = SceneAuthoring::InspectSceneAsset(a);
                             const auto sb = SceneAuthoring::InspectSceneAsset(b);
                             const bool a_tool = sa.valid && sa.root_is_robot3d && sa.root_physical_link_count == 1;
                             const bool b_tool = sb.valid && sb.root_is_robot3d && sb.root_physical_link_count == 1;
                             return a_tool && !b_tool;
                         });
    }
    replace_dialog_selected_path_ =
            node->GetSceneInstance().IsValid() ? node->GetSceneInstance()->GetPath() : std::string();
    open_replace_dialog_ = true;
}

void InspectorPanel::DrawReplaceInstanceDialog() {
    if (open_replace_dialog_) {
        ImGui::OpenPopup("Replace Scene Instance##Inspector");
        open_replace_dialog_ = false;
    }

    const ImGuiViewport* viewport = ImGui::GetMainViewport();
    ImGui::SetNextWindowPos(viewport->GetCenter(), ImGuiCond_Appearing, {0.5f, 0.5f});
    ImGui::SetNextWindowSize({680.0f, 480.0f}, ImGuiCond_Appearing);

    if (!ImGui::BeginPopupModal("Replace Scene Instance##Inspector",
                                nullptr,
                                ImGuiWindowFlags_NoCollapse | ImGuiWindowFlags_NoSavedSettings)) {
        return;
    }

    auto* editor = Editor::GetInstanceOrNull();
    Node* edited_root = editor != nullptr ? editor->GetEditedSceneRoot() : nullptr;
    const bool read_only = editor == nullptr || editor->IsSceneTreeReadOnly();
    Node* target = Object::PointerCastTo<Node>(ObjectDB::GetInstance(replace_dialog_node_id_));
    if (target == nullptr || target->IsDeletedInUndo() || edited_root == nullptr ||
        (target != edited_root && !edited_root->IsAncestorOf(target)) ||
        read_only || !target->GetSceneInstance().IsValid()) {
        replace_dialog_node_id_ = ObjectID{};
        ImGui::CloseCurrentPopup();
        ImGui::EndPopup();
        return;
    }

    const std::string current_path = target->GetSceneInstance()->GetPath();
    ImGui::Text("Instance: %s", target->GetName().c_str());
    if (!current_path.empty()) {
        ImGui::TextDisabled("Current source: %s", current_path.c_str());
    }
    ImGui::Separator();

    ImGui::SetNextItemWidth(-96.0f);
    if (ImGui::IsWindowAppearing()) {
        ImGui::SetKeyboardFocusHere();
    }
    ImGui::InputTextWithHint("##InspectorReplaceFilter", "Filter project .jscn assets...", &replace_dialog_search_);
    ImGui::SameLine();
    if (ImGui::Button(ICON_MDI_REFRESH " Refresh")) {
        replace_dialog_candidates_ = SceneAuthoring::FindProjectSceneFiles();
    }

    const float footer_height = 108.0f;
    ImGui::BeginChild("InspectorReplaceSceneList", {0.0f, -footer_height}, true);
    bool showed_any = false;
    for (const std::string& candidate : replace_dialog_candidates_) {
        if (!ContainsCaseInsensitiveInspector(candidate, replace_dialog_search_)) {
            continue;
        }
        showed_any = true;
        const bool selected = (candidate == replace_dialog_selected_path_);
        const bool is_current = (candidate == current_path);
        const std::string label = is_current
                ? (std::string(ICON_MDI_CUBE_OUTLINE "  ") + candidate + "  (current)")
                : (std::string(ICON_MDI_CUBE_OUTLINE "  ") + candidate);
        if (ImGui::Selectable(label.c_str(), selected)) {
            replace_dialog_selected_path_ = candidate;
        }
    }
    if (!showed_any) {
        ImGui::TextDisabled("No .jscn scene assets found in this project.");
    }
    ImGui::EndChild();

    const std::string owner_path =
            (editor->GetEngineContext() != nullptr && !editor->GetEngineContext()->GetSceneSourcePath().empty())
                    ? editor->GetEngineContext()->GetSceneSourcePath()
                    : editor->GetCurrentScenePath();
    ReplaceSceneInstancePreview preview;
    const bool has_selection = !replace_dialog_selected_path_.empty();
    if (has_selection) {
        preview = SceneAuthoring::InspectReplaceSceneInstance(
                target, replace_dialog_selected_path_, edited_root, owner_path, read_only);
    }

    ImGui::BeginChild("InspectorReplacePreview", {0.0f, 58.0f}, true);
    if (!has_selection) {
        ImGui::TextDisabled("Select a .jscn asset above to preview replacement compatibility.");
    } else if (!preview.valid) {
        ImGui::TextColored({0.96f, 0.36f, 0.36f, 1.0f}, "%s %s", ICON_MDI_ALERT_CIRCLE, preview.reason.c_str());
    } else {
        ImGui::TextColored({0.35f, 0.92f, 0.58f, 1.0f},
                           "%s Compatible (%s): %zu override(s) preserved, %zu dropped.",
                           ICON_MDI_CHECK_CIRCLE,
                           preview.replacement_asset.root_type_name.c_str(),
                           preview.compatible_override_count,
                           preview.incompatible_overrides.size());
        if (preview.local_child_count > 0) {
            ImGui::TextColored({0.96f, 0.74f, 0.26f, 1.0f},
                               "%s %zu local child attachment(s) on the old instance will be detached (Undo restores all).",
                               ICON_MDI_ALERT,
                               preview.local_child_count);
        }
    }
    ImGui::EndChild();

    const bool can_apply = has_selection && preview.valid && replace_dialog_selected_path_ != current_path;
    const char* apply_label = (can_apply && preview.HasPotentialDataLoss())
            ? (ICON_MDI_SWAP_HORIZONTAL " Replace...")
            : (ICON_MDI_SWAP_HORIZONTAL " Replace");
    if (!can_apply) {
        ImGui::BeginDisabled();
    }
    if (ImGui::Button(apply_label, {140.0f, 0.0f})) {
        pending_replace_instance_node_id_ = target->GetInstanceId();
        pending_replace_scene_path_ = replace_dialog_selected_path_;
        replace_dialog_node_id_ = ObjectID{};
        ImGui::CloseCurrentPopup();
    }
    if (!can_apply) {
        ImGui::EndDisabled();
    }
    ImGui::SameLine();
    if (ImGui::Button("Cancel", {100.0f, 0.0f})) {
        replace_dialog_node_id_ = ObjectID{};
        ImGui::CloseCurrentPopup();
    }
    ImGui::EndPopup();
}

void InspectorPanel::End() {
    DrawReplaceInstanceDialog();
    ImGuiWindow::End();
    if (pending_replace_instance_node_id_.IsValid() && !pending_replace_scene_path_.empty()) {
        const ObjectID target_id = pending_replace_instance_node_id_;
        std::string path = std::move(pending_replace_scene_path_);
        pending_replace_instance_node_id_ = ObjectID{};
        pending_replace_scene_path_.clear();
        if (auto* editor = Editor::GetInstanceOrNull(); editor != nullptr) {
            if (auto* target = Object::PointerCastTo<Node>(ObjectDB::GetInstance(target_id));
                target != nullptr && !target->IsDeletedInUndo()) {
                editor->RequestReplaceSceneInstance(target, path);
            }
        }
    }
    if (!pending_open_source_scene_path_.empty()) {
        std::string path = std::move(pending_open_source_scene_path_);
        pending_open_source_scene_path_.clear();
        if (auto* editor = Editor::GetInstanceOrNull(); editor != nullptr) {
            editor->RequestOpenSceneFromPath(path);
        }
    }
}

bool InspectorPanel::TryGetLastProvenanceDropRect(float* out_min_x,
                                                  float* out_min_y,
                                                  float* out_max_x,
                                                  float* out_max_y) const {
    if (!has_last_provenance_drop_rect_) {
        return false;
    }
    if (out_min_x != nullptr) {
        *out_min_x = last_provenance_drop_min_x_;
    }
    if (out_min_y != nullptr) {
        *out_min_y = last_provenance_drop_min_y_;
    }
    if (out_max_x != nullptr) {
        *out_max_x = last_provenance_drop_max_x_;
    }
    if (out_max_y != nullptr) {
        *out_max_y = last_provenance_drop_max_y_;
    }
    return true;
}

}
