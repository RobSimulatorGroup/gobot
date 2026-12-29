/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * This file is created by Qiqi Wu, 23-3-20
 * SPDX-License-Identifier: Apache-2.0
 */

#include "gobot/editor/imgui/scene_editor_panel.hpp"

#include <algorithm>
#include <cctype>
#include <cstring>
#include <filesystem>
#include <functional>
#include <fstream>
#include <unordered_map>
#include <vector>

#include "gobot/core/io/python_script.hpp"
#include "gobot/core/io/resource_loader.hpp"
#include "gobot/core/os/input.hpp"
#include "gobot/core/os/main_loop.hpp"
#include "gobot/core/config/project_setting.hpp"
#include "gobot/core/string_utils.hpp"
#include "gobot/editor/imgui/imgui_utilities.hpp"
#include "gobot/editor/imgui/type_icons.hpp"
#include "gobot/editor/editor.hpp"
#include "gobot/editor/node3d_editor.hpp"
#include "gobot/editor/property_inspector/editor_inspector.hpp"
#include "gobot/editor/scene_authoring.hpp"
#include "gobot/editor/python_script_template.hpp"
#include "gobot/main/engine_context.hpp"
#include "gobot/scene/joint_3d.hpp"
#include "gobot/scene/mesh_instance_3d.hpp"
#include "gobot/scene/node_3d.hpp"
#include "gobot/scene/node_creation_registry.hpp"
#include "gobot/scene/resources/packed_scene.hpp"
#include "gobot/scene/robot_3d.hpp"
#include "gobot/scene/scene_command.hpp"
#include "gobot/scene/scene_tree.hpp"
#include "imgui_extension/icon_fonts/icons_material_design_icons.h"
#include "imgui_stdlib.h"
#include "imgui.h"
#include "imgui_internal.h"

namespace gobot {

namespace {

std::string_view TrimAsciiWhitespace(std::string_view text) {
    while (!text.empty() &&
           (text.front() == ' ' || text.front() == '\t' ||
            text.front() == '\r' || text.front() == '\n')) {
        text.remove_prefix(1);
    }
    while (!text.empty() &&
           (text.back() == ' ' || text.back() == '\t' ||
            text.back() == '\r' || text.back() == '\n')) {
        text.remove_suffix(1);
    }
    return text;
}

bool StartsWithCaseInsensitive(std::string_view text, std::string_view prefix) {
    if (text.size() < prefix.size()) {
        return false;
    }
    for (std::size_t i = 0; i < prefix.size(); ++i) {
        const unsigned char lhs = static_cast<unsigned char>(text[i]);
        const unsigned char rhs = static_cast<unsigned char>(prefix[i]);
        if (std::tolower(lhs) != std::tolower(rhs)) {
            return false;
        }
    }
    return true;
}

bool ContainsCaseInsensitive(const std::string& text, const std::string& query) {
    if (query.empty()) {
        return true;
    }

    auto to_lower = [](std::string value) {
        std::transform(value.begin(), value.end(), value.begin(), [](unsigned char c) {
            return static_cast<char>(std::tolower(c));
        });
        return value;
    };

    return to_lower(text).find(to_lower(query)) != std::string::npos;
}

struct AddNodeTreeItem {
    const NodeCreationEntry* entry = nullptr;
    std::vector<std::size_t> children;
};

struct AddNodeTree {
    std::vector<AddNodeTreeItem> items;
    std::vector<std::size_t> roots;
};

AddNodeTree BuildAddNodeTree(const std::vector<NodeCreationEntry>& entries) {
    AddNodeTree tree;
    std::unordered_map<std::string, std::size_t> index_by_id;

    tree.items.reserve(entries.size());
    for (const auto& entry : entries) {
        index_by_id[entry.id] = tree.items.size();
        tree.items.push_back({&entry, {}});
    }

    for (std::size_t i = 0; i < tree.items.size(); ++i) {
        const auto* entry = tree.items[i].entry;
        const auto parent_iter = index_by_id.find(entry->parent_id);
        if (entry->parent_id.empty() || parent_iter == index_by_id.end()) {
            tree.roots.push_back(i);
        } else {
            tree.items[parent_iter->second].children.push_back(i);
        }
    }

    auto sort_indices = [&tree](std::vector<std::size_t>& indices) {
        std::sort(indices.begin(), indices.end(), [&tree](std::size_t lhs, std::size_t rhs) {
            return tree.items[lhs].entry->display_name < tree.items[rhs].entry->display_name;
        });
    };

    sort_indices(tree.roots);
    for (auto& item : tree.items) {
        sort_indices(item.children);
    }

    return tree;
}

bool AddNodeTreeItemMatches(const AddNodeTree& tree,
                            std::size_t item_index,
                            const std::string& search) {
    const auto* entry = tree.items[item_index].entry;
    if (ContainsCaseInsensitive(entry->display_name, search) ||
        ContainsCaseInsensitive(entry->id, search)) {
        return true;
    }

    for (const auto child_index : tree.items[item_index].children) {
        if (AddNodeTreeItemMatches(tree, child_index, search)) {
            return true;
        }
    }

    return false;
}

bool IsPythonScriptPath(const std::filesystem::path& path) {
    std::string extension = path.extension().string();
    std::ranges::transform(extension, extension.begin(), [](unsigned char character) {
        return static_cast<char>(std::tolower(character));
    });
    return extension == ".py";
}

std::string EnsurePythonScriptExtension(std::string path) {
    if (path.empty() || IsPythonScriptPath(path)) {
        return path;
    }
    return path + ".py";
}

bool IsProjectLocalScriptPath(const std::string& path) {
    return path.starts_with("res://") && IsPythonScriptPath(path);
}

void DrawInlineEditorIcon(const EditorIcon& icon) {
    const float icon_size = icon.kind == EditorIconKind::Axis3D
                                    ? std::max(22.0f, ImGui::GetTextLineHeight())
                                    : ImGui::GetTextLineHeight();
    DrawEditorIcon(icon, {icon_size, icon_size});
}

void DrawHoverTooltip(const char* text) {
    if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayNormal | ImGuiHoveredFlags_NoSharedDelay)) {
        ImGui::SetTooltip("%s", text);
    }
}

void DrawHoverTooltip(const std::string& text) {
    DrawHoverTooltip(text.c_str());
}

std::vector<std::string> FindProjectPythonScripts() {
    std::vector<std::string> scripts;
    const auto* settings = ProjectSettings::GetInstance();
    if (settings->GetProjectPath().empty()) {
        return scripts;
    }

    const std::filesystem::path project_path = settings->GetProjectPath();
    std::error_code error;
    if (!std::filesystem::exists(project_path, error)) {
        return scripts;
    }

    for (std::filesystem::recursive_directory_iterator it(project_path,
                                                         std::filesystem::directory_options::skip_permission_denied,
                                                         error);
         it != std::filesystem::recursive_directory_iterator();
         it.increment(error)) {
        if (error) {
            error.clear();
            continue;
        }
        if (!it->is_regular_file(error) || !IsPythonScriptPath(it->path())) {
            continue;
        }
        scripts.push_back(settings->LocalizePath(it->path().string()));
    }

    std::ranges::sort(scripts);
    return scripts;
}

bool AcceptSceneResourceDrop() {
    auto* editor = Editor::GetInstanceOrNull();
    if (editor == nullptr || editor->IsSceneTreeReadOnly()) {
        return false;
    }
    if (!ImGui::BeginDragDropTarget()) {
        return false;
    }

    bool accepted = false;
    const ImGuiPayload* peek = ImGui::AcceptDragDropPayload(
            "GobotSceneResource", ImGuiDragDropFlags_AcceptPeekOnly);
    if (peek != nullptr && peek->Data != nullptr && peek->DataSize > 0) {
        const std::string scene_path(static_cast<const char*>(peek->Data));
        const std::string owner_path =
                (editor->GetEngineContext() != nullptr && !editor->GetEngineContext()->GetSceneSourcePath().empty())
                        ? editor->GetEngineContext()->GetSceneSourcePath()
                        : editor->GetCurrentScenePath();
        const SceneDropValidation validation = SceneAuthoring::InspectSceneResourceDrop(
                scene_path, editor->GetEditedSceneRoot(), editor->GetEditedSceneRoot(), owner_path, false);
        ImGui::BeginTooltip();
        if (validation.valid) {
            ImGui::TextColored({0.35f, 0.92f, 0.58f, 1.0f}, "%s %s", ICON_MDI_CHECK_CIRCLE, validation.summary.c_str());
            if (!validation.advisory_warning.empty()) {
                ImGui::TextColored({0.96f, 0.76f, 0.28f, 1.0f}, "%s", validation.advisory_warning.c_str());
            }
        } else {
            ImGui::TextColored({0.96f, 0.36f, 0.36f, 1.0f}, "%s %s", ICON_MDI_ALERT_CIRCLE, validation.reason.c_str());
        }
        ImGui::EndTooltip();

        const ImGuiPayload* delivered = ImGui::AcceptDragDropPayload("GobotSceneResource");
        if (delivered != nullptr && delivered->IsDelivery()) {
            if (validation.valid) {
                accepted = editor->AddSceneToEditedScene(scene_path);
            } else if (!validation.reason.empty()) {
                editor->SetAuthoringStatusNotice(true, validation.reason);
            }
        }
    }

    if (!accepted) {
        const ImGuiPayload* mesh_peek = ImGui::AcceptDragDropPayload(
                "GobotMeshResource", ImGuiDragDropFlags_AcceptPeekOnly);
        if (mesh_peek != nullptr && mesh_peek->Data != nullptr && mesh_peek->DataSize > 0) {
            const std::string mesh_path(static_cast<const char*>(mesh_peek->Data));
            ImGui::BeginTooltip();
            ImGui::TextColored({0.35f, 0.92f, 0.58f, 1.0f}, "%s Add mesh '%s' to scene root",
                               ICON_MDI_CHECK_CIRCLE,
                               std::filesystem::path(mesh_path).filename().string().c_str());
            ImGui::EndTooltip();
            const ImGuiPayload* delivered = ImGui::AcceptDragDropPayload("GobotMeshResource");
            if (delivered != nullptr && delivered->IsDelivery()) {
                accepted = editor->AddMeshToEditedSceneAtTransform(
                        mesh_path, editor->GetEditedSceneRoot(), Affine3::Identity(), false);
            }
        }
    }

    if (!accepted) {
        const ImGuiPayload* model_peek = ImGui::AcceptDragDropPayload(
                "GobotRobotModelResource", ImGuiDragDropFlags_AcceptPeekOnly);
        if (model_peek != nullptr && model_peek->Data != nullptr && model_peek->DataSize > 0) {
            const std::string model_path(static_cast<const char*>(model_peek->Data));
            ImGui::BeginTooltip();
            ImGui::TextColored({0.35f, 0.92f, 0.58f, 1.0f}, "%s Import robot model '%s' in-memory",
                               ICON_MDI_CHECK_CIRCLE,
                               std::filesystem::path(model_path).filename().string().c_str());
            ImGui::EndTooltip();
            const ImGuiPayload* delivered = ImGui::AcceptDragDropPayload("GobotRobotModelResource");
            if (delivered != nullptr && delivered->IsDelivery()) {
                accepted = editor->ImportRobotModelToEditedSceneAtTransform(
                        model_path, editor->GetEditedSceneRoot(), Affine3::Identity(), false);
            }
        }
    }

    ImGui::EndDragDropTarget();
    return accepted;
}

std::string SanitizeScriptBaseName(std::string value) {
    if (value.empty()) {
        value = "node";
    }
    std::ranges::transform(value, value.begin(), [](unsigned char character) {
        if (std::isalnum(character)) {
            return static_cast<char>(std::tolower(character));
        }
        return '_';
    });
    while (value.find("__") != std::string::npos) {
        value = ReplaceAll(value, "__", "_");
    }
    while (!value.empty() && value.front() == '_') {
        value.erase(value.begin());
    }
    while (!value.empty() && value.back() == '_') {
        value.pop_back();
    }
    return value.empty() ? "node" : value;
}

std::string UniqueScriptPathForNode(const Node& node) {
    const std::string base_name = SanitizeScriptBaseName(node.GetName()) + "_script";
    std::string candidate = "res://scripts/" + base_name + ".py";
    for (int index = 1; ResourceLoader::Exists(candidate, "PythonScript"); ++index) {
        candidate = "res://scripts/" + base_name + "_" + std::to_string(index) + ".py";
    }
    return candidate;
}

bool CreateScriptFileIfNeeded(const std::string& local_path, bool write_template) {
    const std::string global_path = ProjectSettings::GetInstance()->GlobalizePath(local_path);
    if (std::filesystem::exists(global_path)) {
        return true;
    }

    std::error_code error;
    std::filesystem::create_directories(std::filesystem::path(global_path).parent_path(), error);
    if (error) {
        LOG_ERROR("Failed to create Python script directory '{}': {}",
                  std::filesystem::path(global_path).parent_path().string(),
                  error.message());
        return false;
    }

    std::ofstream output(global_path, std::ios::out | std::ios::trunc);
    if (!output.is_open()) {
        LOG_ERROR("Failed to create Python script '{}'.", local_path);
        return false;
    }
    if (write_template) {
        output << NodeScriptTemplate();
    }
    return true;
}

constexpr float kStatusPillPadX = 5.0f;
constexpr float kStatusPillPadY = 1.0f;
constexpr float kStatusIconOnlyPadX = 2.0f;
constexpr float kStatusIconTextGap = 3.0f;
constexpr std::size_t kMaxTooltipSummaryEntries = 8;

struct StatusBadgeVisualStyle {
    ImVec4 icon_color{};
    ImVec4 text_color{};
    ImVec4 bg_color{};
    ImVec4 border_color{};
    bool draw_pill{false};
};

bool IsDarkEditorTheme() {
    const ImVec4 text = ImGui::GetStyleColorVec4(ImGuiCol_Text);
    const float luma = 0.299f * text.x + 0.587f * text.y + 0.114f * text.z;
    return luma >= 0.5f;
}

StatusBadgeVisualStyle GetStatusBadgeVisualStyle(const SceneTreeBadgeSpec& badge) {
    const bool dark = IsDarkEditorTheme();
    StatusBadgeVisualStyle style;
    switch (badge.kind) {
        case SceneTreeBadgeKind::Local:
            style.draw_pill = false;
            style.icon_color = dark ? ImVec4(0.46f, 0.78f, 0.56f, 0.92f)
                                    : ImVec4(0.16f, 0.54f, 0.28f, 0.95f);
            style.text_color = style.icon_color;
            return style;
        case SceneTreeBadgeKind::Override:
            style.draw_pill = true;
            if (dark) {
                style.bg_color = ImVec4(0.17f, 0.25f, 0.37f, 0.85f);
                style.border_color = ImVec4(0.36f, 0.56f, 0.82f, 0.28f);
                style.icon_color = ImVec4(0.45f, 0.72f, 0.98f, 1.0f);
                style.text_color = ImVec4(0.76f, 0.85f, 0.96f, 1.0f);
            } else {
                style.bg_color = ImVec4(0.84f, 0.90f, 0.98f, 0.92f);
                style.border_color = ImVec4(0.42f, 0.62f, 0.88f, 0.45f);
                style.icon_color = ImVec4(0.14f, 0.42f, 0.78f, 1.0f);
                style.text_color = ImVec4(0.16f, 0.28f, 0.44f, 1.0f);
            }
            return style;
        case SceneTreeBadgeKind::Warning:
            style.draw_pill = !badge.text.empty();
            if (dark) {
                style.bg_color = ImVec4(0.42f, 0.29f, 0.06f, 0.55f);
                style.border_color = ImVec4(0.95f, 0.72f, 0.20f, 0.35f);
                style.icon_color = ImVec4(0.96f, 0.75f, 0.22f, 1.0f);
                style.text_color = ImVec4(0.98f, 0.86f, 0.56f, 1.0f);
            } else {
                style.bg_color = ImVec4(0.99f, 0.93f, 0.76f, 0.92f);
                style.border_color = ImVec4(0.82f, 0.56f, 0.10f, 0.45f);
                style.icon_color = ImVec4(0.78f, 0.48f, 0.02f, 1.0f);
                style.text_color = ImVec4(0.56f, 0.34f, 0.02f, 1.0f);
            }
            return style;
    }
    return style;
}

float CalcStatusBadgeWidth(const SceneTreeBadgeSpec& badge) {
    const StatusBadgeVisualStyle style = GetStatusBadgeVisualStyle(badge);
    const float pad_x = style.draw_pill ? kStatusPillPadX : kStatusIconOnlyPadX;
    const float icon_w = badge.icon.empty() ? 0.0f : ImGui::CalcTextSize(badge.icon.c_str()).x;
    const float text_w = badge.text.empty() ? 0.0f : ImGui::CalcTextSize(badge.text.c_str()).x;
    const float gap = (!badge.icon.empty() && !badge.text.empty()) ? kStatusIconTextGap : 0.0f;
    return pad_x * 2.0f + icon_w + gap + text_w;
}

int GetBadgeLayoutPriority(SceneTreeBadgeKind kind) {
    switch (kind) {
        case SceneTreeBadgeKind::Warning:
            return 3;
        case SceneTreeBadgeKind::Override:
            return 2;
        case SceneTreeBadgeKind::Local:
            return 1;
    }
    return 0;
}

ImVec4 ResolveInheritedNodeTextColor() {
    const ImVec4 text = ImGui::GetStyleColorVec4(ImGuiCol_Text);
    const ImVec4 disabled = ImGui::GetStyleColorVec4(ImGuiCol_TextDisabled);
    if (IsDarkEditorTheme()) {
        return ImVec4(
                std::clamp(text.x * 0.50f + disabled.x * 0.50f - 0.03f, 0.0f, 1.0f),
                std::clamp(text.y * 0.54f + disabled.y * 0.46f, 0.0f, 1.0f),
                std::clamp(text.z * 0.62f + disabled.z * 0.38f + 0.02f, 0.0f, 1.0f),
                text.w);
    }
    return ImVec4(
            std::clamp(text.x * 0.55f + disabled.x * 0.45f, 0.0f, 1.0f),
            std::clamp(text.y * 0.60f + disabled.y * 0.40f + 0.04f, 0.0f, 1.0f),
            std::clamp(text.z * 0.65f + disabled.z * 0.35f + 0.12f, 0.0f, 1.0f),
            text.w);
}

void DrawStatusBadge(const SceneTreeBadgeSpec& badge, float slot_x) {
    const StatusBadgeVisualStyle style = GetStatusBadgeVisualStyle(badge);
    const float pad_x = style.draw_pill ? kStatusPillPadX : kStatusIconOnlyPadX;
    const ImVec2 icon_size = badge.icon.empty() ? ImVec2(0.0f, 0.0f) : ImGui::CalcTextSize(badge.icon.c_str());
    const ImVec2 text_size = badge.text.empty() ? ImVec2(0.0f, 0.0f) : ImGui::CalcTextSize(badge.text.c_str());
    const float gap = (!badge.icon.empty() && !badge.text.empty()) ? kStatusIconTextGap : 0.0f;
    const float total_width = pad_x * 2.0f + icon_size.x + gap + text_size.x;
    const float row_height = ImGui::GetFrameHeight();
    const float content_height = std::max(icon_size.y, text_size.y);
    const float pill_height = std::min(row_height, content_height + kStatusPillPadY * 2.0f);
    const float y_offset = std::max(0.0f, (row_height - pill_height) * 0.5f);

    ImGui::SameLine(std::max(1.0f, slot_x));
    const ImVec2 cursor = ImGui::GetCursorScreenPos();
    const ImVec2 min{cursor.x, cursor.y + y_offset};
    const ImVec2 max{min.x + total_width, min.y + pill_height};
    ImDrawList* draw_list = ImGui::GetWindowDrawList();
    if (style.draw_pill) {
        draw_list->AddRectFilled(min, max, ImGui::ColorConvertFloat4ToU32(style.bg_color), 4.0f);
        if (style.border_color.w > 0.0f) {
            draw_list->AddRect(min, max, ImGui::ColorConvertFloat4ToU32(style.border_color), 4.0f);
        }
    }
    float draw_x = min.x + pad_x;
    if (!badge.icon.empty()) {
        const float icon_y = min.y + std::max(0.0f, (pill_height - icon_size.y) * 0.5f);
        draw_list->AddText({draw_x, icon_y},
                           ImGui::ColorConvertFloat4ToU32(style.icon_color),
                           badge.icon.c_str());
        draw_x += icon_size.x + gap;
    }
    if (!badge.text.empty()) {
        const float text_y = min.y + std::max(0.0f, (pill_height - text_size.y) * 0.5f);
        draw_list->AddText({draw_x, text_y},
                           ImGui::ColorConvertFloat4ToU32(style.text_color),
                           badge.text.c_str());
    }
    ImGui::Dummy({total_width, row_height});
}

void DrawStatusBadgeTooltip(const SceneTreeBadgeSpec& badge) {
    if (badge.tooltip_title.empty() && badge.tooltip_lines.empty() && badge.tooltip_footer.empty()) {
        return;
    }
    ImGui::BeginTooltip();
    if (!badge.tooltip_title.empty()) {
        ImGui::TextUnformatted(badge.tooltip_title.c_str());
    }
    if (!badge.tooltip_lines.empty()) {
        if (!badge.tooltip_title.empty()) {
            ImGui::Separator();
        }
        for (const auto& line : badge.tooltip_lines) {
            ImGui::BulletText("%s", line.c_str());
        }
    }
    if (!badge.tooltip_footer.empty()) {
        if (!badge.tooltip_title.empty() || !badge.tooltip_lines.empty()) {
            ImGui::Spacing();
        }
        ImGui::TextDisabled("%s", badge.tooltip_footer.c_str());
    }
    ImGui::EndTooltip();
}

std::string FormatOverrideSummary(const PropertyOverride& entry, bool include_target) {
    const std::string target = static_cast<std::string>(entry.target);
    if (!include_target || target.empty() || target == ".") {
        return entry.property;
    }
    return target + "." + entry.property;
}

bool NodeAllowsAuxiliaryChild(const Node* node) {
    if (node == nullptr) {
        return false;
    }
    if (node->CanEditChildren(nullptr)) {
        return true;
    }
    const Node auxiliary_probe;
    return node->CanEditChildren(&auxiliary_probe);
}

Node* ResolveLiveEditedSceneNode(ObjectID id, Node* edited_root) {
    if (id.IsNull()) {
        return nullptr;
    }
    auto* node = Object::PointerCastTo<Node>(ObjectDB::GetInstance(id));
    if (node == nullptr || node->IsDeletedInUndo()) {
        return nullptr;
    }
    if (edited_root != nullptr && node != edited_root && !edited_root->IsAncestorOf(node)) {
        return nullptr;
    }
    return node;
}

} // namespace

SceneTreeNodeDisplayInfo SceneEditorPanel::DescribeNode(const Node* node, const Node* scene_root) {
    SceneTreeNodeDisplayInfo info;
    if (node == nullptr) {
        return info;
    }

    const Ref<PackedScene> own_instance = node->GetSceneInstance();
    const Node* owner = Node::FindOwningSceneInstance(node, scene_root);
    const Node* enclosing = Node::FindEnclosingSceneInstance(node, scene_root);
    info.is_instance_root = own_instance.IsValid();
    info.is_inherited = Node::IsInheritedSceneInstanceNode(node, scene_root);
    info.is_inside_instance = Node::IsInsideSceneInstance(node, scene_root);
    info.is_local_child = Node::IsLocalChildInsideSceneInstance(node, scene_root);
    info.is_outermost_instance_root = (owner == node && owner != nullptr);

    if (info.is_instance_root) {
        info.source_scene_path = own_instance->GetPath();
    }
    if (enclosing != nullptr) {
        info.enclosing_instance_name = enclosing->GetName();
    }

    if (owner == nullptr) {
        return info;
    }

    if (info.source_scene_path.empty() && owner->GetSceneInstance().IsValid()) {
        info.source_scene_path = owner->GetSceneInstance()->GetPath();
    }

    NodePath relative_path(".");
    if (node != owner) {
        NodePath normalized;
        if (PackedScene::NormalizeOverrideTarget(owner->GetPathTo(node), &normalized)) {
            relative_path = std::move(normalized);
        }
    }
    info.relative_override_path = static_cast<std::string>(relative_path);

    if (info.is_outermost_instance_root) {
        const auto& attachments = owner->GetUnresolvedInstanceAttachments();
        info.unresolved_attachment_count = attachments.size();
        for (const auto& attachment : attachments) {
            if (info.warning_summaries.size() >= kMaxTooltipSummaryEntries) {
                break;
            }
            const std::string parent_str = static_cast<std::string>(attachment.parent_subpath);
            const char* reason_str = attachment.reason == UnresolvedAttachmentReason::MissingParent
                    ? "missing parent"
                    : "name conflict";
            info.warning_summaries.push_back(
                    attachment.node_name + " -> " + (parent_str.empty() ? "." : parent_str) +
                    " (" + reason_str + ")");
        }
    }

    const auto& overrides = owner->GetPropertyOverrides();
    for (const auto& entry : overrides) {
        if (info.is_outermost_instance_root) {
            if (entry.status == PropertyOverrideStatus::Applied) {
                ++info.subtree_override_count;
                if (info.override_summaries.size() < kMaxTooltipSummaryEntries) {
                    info.override_summaries.push_back(FormatOverrideSummary(entry, true));
                }
            } else if (entry.status == PropertyOverrideStatus::Unresolved) {
                ++info.unresolved_override_count;
                if (info.warning_summaries.size() < kMaxTooltipSummaryEntries) {
                    info.warning_summaries.push_back(FormatOverrideSummary(entry, true) + " (unresolved)");
                }
            } else if (entry.status == PropertyOverrideStatus::Rejected) {
                ++info.rejected_override_count;
                if (info.warning_summaries.size() < kMaxTooltipSummaryEntries) {
                    info.warning_summaries.push_back(FormatOverrideSummary(entry, true) + " (rejected)");
                }
            }
        }
        if (entry.target == relative_path) {
            if (entry.status == PropertyOverrideStatus::Applied) {
                ++info.direct_override_count;
                if (!info.is_outermost_instance_root &&
                    info.override_summaries.size() < kMaxTooltipSummaryEntries) {
                    info.override_summaries.push_back(FormatOverrideSummary(entry, false));
                }
            } else if (entry.status == PropertyOverrideStatus::Rejected) {
                ++info.direct_rejected_override_count;
                if (!info.is_outermost_instance_root &&
                    info.warning_summaries.size() < kMaxTooltipSummaryEntries) {
                    info.warning_summaries.push_back(FormatOverrideSummary(entry, false) + " (rejected)");
                }
            }
        }
    }

    return info;
}

std::vector<SceneTreeBadgeSpec> SceneEditorPanel::BuildNodeBadges(
        const SceneTreeNodeDisplayInfo& display_info,
        bool scene_tree_read_only) {
    std::vector<SceneTreeBadgeSpec> badges;
    if (scene_tree_read_only) {
        return badges;
    }

    if (display_info.is_local_child) {
        SceneTreeBadgeSpec local_badge;
        local_badge.kind = SceneTreeBadgeKind::Local;
        local_badge.icon = ICON_MDI_PLUS_CIRCLE_OUTLINE;
        local_badge.tooltip_title = display_info.enclosing_instance_name.empty()
                ? "Local child inside scene instance"
                : "Local child inside '" + display_info.enclosing_instance_name + "'";
        local_badge.tooltip_footer = display_info.is_outermost_instance_root
                ? "Locally mounted nested instance (owns its own overrides)."
                : "Authored locally; edits apply directly to this node.";
        badges.push_back(std::move(local_badge));
    }

    auto append_remaining_line = [](std::vector<std::string>* lines, std::size_t total_count) {
        if (lines != nullptr && total_count > lines->size()) {
            lines->push_back("... and " + std::to_string(total_count - lines->size()) + " more");
        }
    };

    if (display_info.is_outermost_instance_root) {
        if (display_info.subtree_override_count > 0) {
            SceneTreeBadgeSpec override_badge;
            override_badge.kind = SceneTreeBadgeKind::Override;
            override_badge.icon = ICON_MDI_PENCIL_OUTLINE;
            override_badge.text = std::to_string(display_info.subtree_override_count);
            override_badge.tooltip_title =
                    std::to_string(display_info.subtree_override_count) +
                    (display_info.subtree_override_count == 1
                             ? " local property override in this instance"
                             : " local property overrides in this instance");
            override_badge.tooltip_lines = display_info.override_summaries;
            append_remaining_line(&override_badge.tooltip_lines, display_info.subtree_override_count);
            override_badge.tooltip_footer = "Select node to inspect overrides in the Inspector.";
            badges.push_back(std::move(override_badge));
        }

        const std::size_t problem_count =
                display_info.unresolved_override_count +
                display_info.rejected_override_count +
                display_info.unresolved_attachment_count;
        if (problem_count > 0) {
            SceneTreeBadgeSpec warning_badge;
            warning_badge.kind = SceneTreeBadgeKind::Warning;
            warning_badge.icon = ICON_MDI_ALERT;
            if (problem_count > 1) {
                warning_badge.text = std::to_string(problem_count);
            }
            warning_badge.tooltip_title =
                    std::to_string(problem_count) +
                    (problem_count == 1 ? " instance warning" : " instance warnings") +
                    " (" + std::to_string(display_info.unresolved_override_count) + " unresolved, " +
                    std::to_string(display_info.rejected_override_count) + " rejected, " +
                    std::to_string(display_info.unresolved_attachment_count) + " unresolved child)";
            warning_badge.tooltip_lines = display_info.warning_summaries;
            append_remaining_line(&warning_badge.tooltip_lines, problem_count);
            warning_badge.tooltip_footer = "Select node to inspect warnings in the Inspector.";
            badges.push_back(std::move(warning_badge));
        }
    } else if (display_info.is_inherited) {
        if (display_info.direct_override_count > 0) {
            SceneTreeBadgeSpec override_badge;
            override_badge.kind = SceneTreeBadgeKind::Override;
            override_badge.icon = ICON_MDI_PENCIL_OUTLINE;
            override_badge.text = std::to_string(display_info.direct_override_count);
            override_badge.tooltip_title =
                    std::to_string(display_info.direct_override_count) +
                    (display_info.direct_override_count == 1
                             ? " local property override on this node"
                             : " local property overrides on this node");
            override_badge.tooltip_lines = display_info.override_summaries;
            append_remaining_line(&override_badge.tooltip_lines, display_info.direct_override_count);
            override_badge.tooltip_footer = "Overrides values inherited from the source scene.";
            badges.push_back(std::move(override_badge));
        }

        if (display_info.direct_rejected_override_count > 0) {
            SceneTreeBadgeSpec warning_badge;
            warning_badge.kind = SceneTreeBadgeKind::Warning;
            warning_badge.icon = ICON_MDI_ALERT;
            if (display_info.direct_rejected_override_count > 1) {
                warning_badge.text = std::to_string(display_info.direct_rejected_override_count);
            }
            warning_badge.tooltip_title =
                    std::to_string(display_info.direct_rejected_override_count) +
                    (display_info.direct_rejected_override_count == 1
                             ? " rejected property override on this node"
                             : " rejected property overrides on this node");
            warning_badge.tooltip_lines = display_info.warning_summaries;
            append_remaining_line(&warning_badge.tooltip_lines,
                                  display_info.direct_rejected_override_count);
            warning_badge.tooltip_footer = "Select node to inspect or revert in the Inspector.";
            badges.push_back(std::move(warning_badge));
        }
    }

    return badges;
}

SceneTreeRowLayout SceneEditorPanel::ComputeNodeRowLayout(const SceneTreeRowLayoutInput& input) {
    SceneTreeRowLayout layout;
    const float row_end_x = std::max(0.0f, input.row_end_x);
    const float button_width = std::max(0.0f, input.button_width);
    const float button_spacing = std::max(0.0f, input.button_spacing_x);
    const float item_spacing = std::max(0.0f, input.item_spacing_x);
    const float badge_spacing = std::max(0.0f, input.badge_spacing_x);
    const float full_name_width = std::max(0.0f, input.full_name_width);

    float cursor_right_x = row_end_x;
    bool placed_right_action = false;
    auto allocate_right_button = [&]() -> float {
        if (placed_right_action) {
            cursor_right_x -= button_spacing;
        }
        cursor_right_x -= button_width;
        placed_right_action = true;
        return std::max(0.0f, cursor_right_x);
    };

    if (input.has_visibility_button) {
        layout.visibility_button_x = allocate_right_button();
    }
    if (input.has_open_instance_button) {
        layout.open_instance_button_x = allocate_right_button();
    }
    if (input.has_script_button) {
        layout.script_button_x = allocate_right_button();
    }

    layout.actions_left_x = placed_right_action ? std::max(0.0f, cursor_right_x) : row_end_x;
    layout.content_max_x = placed_right_action
            ? std::max(0.0f, layout.actions_left_x - item_spacing)
            : row_end_x;

    const float avail_width = std::max(0.0f, layout.content_max_x - input.name_start_x);
    const float min_name_width = std::min(full_name_width, std::max(0.0f, input.min_name_width));

    const std::size_t badge_count = std::min(input.badge_kinds.size(), input.badge_widths.size());
    float total_badges_width = 0.0f;
    for (std::size_t i = 0; i < badge_count; ++i) {
        if (i > 0) {
            total_badges_width += badge_spacing;
        }
        total_badges_width += std::max(0.0f, input.badge_widths[i]);
    }

    float selected_badges_width = 0.0f;
    if (badge_count > 0 && avail_width > 0.0f) {
        const float badge_budget = std::max(0.0f, avail_width - min_name_width - item_spacing);
        if (total_badges_width <= badge_budget) {
            layout.visible_badge_indices.reserve(badge_count);
            for (std::size_t i = 0; i < badge_count; ++i) {
                layout.visible_badge_indices.push_back(i);
            }
            selected_badges_width = total_badges_width;
        } else if (badge_budget > 0.0f) {
            std::vector<std::size_t> order(badge_count);
            for (std::size_t i = 0; i < badge_count; ++i) {
                order[i] = i;
            }
            std::stable_sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
                return GetBadgeLayoutPriority(input.badge_kinds[a]) >
                       GetBadgeLayoutPriority(input.badge_kinds[b]);
            });
            std::vector<bool> kept(badge_count, false);
            float used = 0.0f;
            bool has_any = false;
            for (std::size_t idx : order) {
                const float w = std::max(0.0f, input.badge_widths[idx]);
                const float needed = (has_any ? badge_spacing : 0.0f) + w;
                if (used + needed <= badge_budget) {
                    kept[idx] = true;
                    used += needed;
                    has_any = true;
                }
            }
            for (std::size_t i = 0; i < badge_count; ++i) {
                if (kept[i]) {
                    layout.visible_badge_indices.push_back(i);
                }
            }
            selected_badges_width = used;
        }
    }

    if (!layout.visible_badge_indices.empty()) {
        layout.badges_left_x = std::max(0.0f, layout.content_max_x - selected_badges_width);
        layout.name_max_x = std::max(0.0f, layout.badges_left_x - item_spacing);
        layout.visible_badge_xs.reserve(layout.visible_badge_indices.size());
        float bx = layout.badges_left_x;
        for (std::size_t idx : layout.visible_badge_indices) {
            layout.visible_badge_xs.push_back(bx);
            bx += std::max(0.0f, input.badge_widths[idx]) + badge_spacing;
        }
    } else {
        layout.badges_left_x = layout.content_max_x;
        layout.name_max_x = layout.content_max_x;
    }

    const float name_budget = std::max(0.0f, layout.name_max_x - input.name_start_x);
    layout.name_width = std::min(full_name_width, name_budget);
    layout.name_truncated = layout.name_width + 0.5f < full_name_width;
    layout.content_end_x = input.name_start_x + layout.name_width;
    return layout;
}

bool SceneEditorPanel::ComputeRevealScrollTargetX(float arrow_content_x,
                                                  float reveal_right_x,
                                                  float current_scroll_x,
                                                  float visible_width,
                                                  float left_margin,
                                                  float* out_target_scroll_x) {
    if (visible_width <= 1.0f) {
        return false;
    }
    const float scroll_x = std::max(0.0f, current_scroll_x);
    const float margin = std::max(0.0f, left_margin);
    const float visible_right = scroll_x + visible_width;

    if (arrow_content_x >= scroll_x && reveal_right_x <= visible_right) {
        return false;
    }

    float target = scroll_x;
    if (reveal_right_x <= visible_width) {
        target = 0.0f;
    } else if (arrow_content_x < scroll_x) {
        target = std::max(0.0f, arrow_content_x - margin);
    } else {
        // Bring reveal_right_x into view, but never scroll past the row's own arrow.
        const float scroll_to_show_right = std::max(0.0f, reveal_right_x - visible_width + margin);
        const float max_scroll_keeping_arrow = std::max(0.0f, arrow_content_x - margin);
        target = std::min(scroll_to_show_right, max_scroll_keeping_arrow);
    }

    if (std::abs(target - scroll_x) <= 0.5f) {
        return false;
    }
    if (out_target_scroll_x != nullptr) {
        *out_target_scroll_x = target;
    }
    return true;
}

bool SceneEditorPanel::CanRenameNode(const Node* node,
                                     const Node* scene_root,
                                     bool scene_tree_read_only) {
    return node != nullptr &&
           !scene_tree_read_only &&
           !Node::IsInheritedSceneInstanceNode(node, scene_root);
}

bool SceneEditorPanel::CanAddChildToNode(const Node* node,
                                         const Node* scene_root,
                                         bool scene_tree_read_only) {
    (void)scene_root;
    return node != nullptr &&
           !scene_tree_read_only &&
           NodeAllowsAuxiliaryChild(node);
}

bool SceneEditorPanel::CanDeleteNode(const Node* node,
                                     const Node* scene_root,
                                     bool scene_tree_read_only) {
    return node != nullptr &&
           !scene_tree_read_only &&
           node != scene_root &&
           node->GetParent() != nullptr &&
           !Node::IsInheritedSceneInstanceNode(node, scene_root) &&
           node->GetParent()->CanEditChildren(node);
}

bool SceneEditorPanel::CanDragNode(const Node* node,
                                   const Node* scene_root,
                                   bool scene_tree_read_only) {
    return node != nullptr &&
           !scene_tree_read_only &&
           node != scene_root &&
           node->GetParent() != nullptr &&
           !Node::IsInheritedSceneInstanceNode(node, scene_root) &&
           node->GetParent()->CanEditChildren(node);
}

bool SceneEditorPanel::CanReparentNode(const Node* node,
                                       const Node* new_parent,
                                       const Node* scene_root,
                                       bool scene_tree_read_only) {
    return CanDragNode(node, scene_root, scene_tree_read_only) &&
           new_parent != nullptr &&
           new_parent != node &&
           !node->IsAncestorOf(new_parent) &&
           node->GetParent() != new_parent &&
           new_parent->CanEditChildren(node);
}

bool SceneEditorPanel::CanFlattenSceneInstance(const Node* node,
                                               const Node* scene_root,
                                               bool scene_tree_read_only) {
    return !scene_tree_read_only && Node::CanFlattenSceneInstance(node, scene_root);
}

bool SceneEditorPanel::FlattenSceneInstance(Node* node) {
    auto* editor = Editor::GetInstanceOrNull();
    if (editor == nullptr) {
        return false;
    }
    if (!CanFlattenSceneInstance(node, editor->GetEditedSceneRoot(), editor->IsSceneTreeReadOnly())) {
        return false;
    }
    auto* context = editor->GetEngineContext();
    if (context == nullptr) {
        return false;
    }
    return context->ExecuteSceneCommand(
            std::make_unique<FlattenSceneInstanceCommand>(node->GetInstanceId()));
}

SceneEditorPanel::SceneEditorPanel()
{
    SetName("SceneTreePanel");
    SetImGuiWindow(ICON_MDI_FILE_TREE " SceneTree", "scene_editor");

    filter_ = new ImGuiTextFilter();
}


SceneEditorPanel::~SceneEditorPanel()
{
    delete filter_;
}

Node* SceneEditorPanel::GetAddChildTarget(Node* scene_root) const {
    if (Editor::GetInstance()->IsSceneTreeReadOnly()) {
        return nullptr;
    }

    auto* selected = Editor::GetInstance()->GetSelected();
    if (selected == nullptr || scene_root == nullptr) {
        return CanAddChildToNode(scene_root, scene_root, false) ? scene_root : nullptr;
    }

    if (selected == scene_root || scene_root->IsAncestorOf(selected)) {
        if (!CanAddChildToNode(selected, scene_root, false)) {
            return CanAddChildToNode(scene_root, scene_root, false) ? scene_root : nullptr;
        }
        return selected;
    }

    return CanAddChildToNode(scene_root, scene_root, false) ? scene_root : nullptr;
}

void SceneEditorPanel::RequestOpenAddChildDialog(Node* parent) {
    auto* editor = Editor::GetInstance();
    if (!CanAddChildToNode(parent, editor->GetEditedSceneRoot(), editor->IsSceneTreeReadOnly())) {
        return;
    }

    add_child_parent_id_ = parent->GetInstanceId();
    open_add_child_dialog_ = true;
    add_node_search_.clear();
    selected_add_node_id_.clear();
}

bool SceneEditorPanel::CreateSelectedAddNode() {
    auto* editor = Editor::GetInstance();
    if (editor->IsSceneTreeReadOnly()) {
        return false;
    }

    Node* add_child_parent = ResolveLiveEditedSceneNode(add_child_parent_id_, editor->GetEditedSceneRoot());
    if (add_child_parent == nullptr ||
        selected_add_node_id_.empty()) {
        add_child_parent_id_ = ObjectID{};
        return false;
    }

    Node* node = NodeCreationRegistry::CreateNode(selected_add_node_id_);
    if (node == nullptr) {
        return false;
    }

    auto* context = editor->GetEngineContext();
    if (context == nullptr ||
        !context->ExecuteSceneCommand(std::make_unique<AddChildNodeCommand>(
                add_child_parent->GetInstanceId(),
                node->GetInstanceId(),
                true))) {
        Object::Delete(node);
        return false;
    }
    Editor::GetInstance()->SetSelected(node);
    return true;
}

void SceneEditorPanel::RequestOpenAttachScriptDialog(Node* node) {
    if (Editor::GetInstance()->IsSceneTreeReadOnly()) {
        return;
    }

    if (node == nullptr || node->IsDeletedInUndo()) {
        return;
    }

    attach_script_node_id_ = node->GetInstanceId();
    open_attach_script_dialog_ = true;
    attach_script_create_new_ = true;
    attach_script_template_enabled_ = true;
    attach_script_path_ = UniqueScriptPathForNode(*node);
    attach_script_search_.clear();
    attach_selected_script_path_.clear();
    attach_script_candidates_ = FindProjectPythonScripts();
}

bool SceneEditorPanel::AttachSelectedScript() {
    auto* editor = Editor::GetInstance();
    if (editor->IsSceneTreeReadOnly()) {
        return false;
    }

    Node* attach_script_node = ResolveLiveEditedSceneNode(attach_script_node_id_, editor->GetEditedSceneRoot());
    if (attach_script_node == nullptr) {
        attach_script_node_id_ = ObjectID{};
        return false;
    }

    std::string local_path;
    bool created = false;
    if (attach_script_create_new_) {
        local_path = EnsurePythonScriptExtension(attach_script_path_);
        if (!IsProjectLocalScriptPath(local_path)) {
            LOG_ERROR("Python node scripts must use a res:// path ending in .py: {}", local_path);
            return false;
        }
        const std::string global_path = ProjectSettings::GetInstance()->GlobalizePath(local_path);
        created = !std::filesystem::exists(global_path);
        if (!CreateScriptFileIfNeeded(local_path, attach_script_template_enabled_)) {
            return false;
        }
    } else {
        local_path = attach_selected_script_path_;
        if (local_path.empty()) {
            LOG_ERROR("Select a Python script to attach.");
            return false;
        }
    }

    if (!AttachScript(attach_script_node, local_path)) {
        return false;
    }

    if (created) {
        LOG_INFO("Created Python script: {}", local_path);
    }
    Editor::GetInstance()->RefreshResourcePanel();
    attach_script_node_id_ = ObjectID{};
    attach_script_candidates_.clear();
    return true;
}

bool SceneEditorPanel::IsSceneInstanceNode(Node* node) const {
    return node != nullptr && node->GetSceneInstance().IsValid();
}

bool SceneEditorPanel::CanDeleteNode(Node* node) const {
    auto* editor = Editor::GetInstance();
    return CanDeleteNode(node, editor->GetEditedSceneRoot(), editor->IsSceneTreeReadOnly());
}

bool SceneEditorPanel::DeleteNode(Node* node) {
    if (!CanDeleteNode(node)) {
        return false;
    }

    auto* editor = Editor::GetInstance();
    Node* parent = node->GetParent();
    editor->SetSelected(parent);
    if (double_clicked_id_ == node->GetInstanceId()) {
        ClearInlineRename();
    }

    auto* context = editor->GetEngineContext();
    return context != nullptr &&
           context->ExecuteSceneCommand(std::make_unique<RemoveChildNodeCommand>(
                   parent->GetInstanceId(),
                   node->GetInstanceId(),
                   true));
}

bool SceneEditorPanel::AttachScript(Node* node) {
    if (Editor::GetInstance()->IsSceneTreeReadOnly()) {
        return false;
    }

    RequestOpenAttachScriptDialog(node);
    return node != nullptr;
}

bool SceneEditorPanel::AttachScript(Node* node, const std::string& script_path) {
    if (Editor::GetInstance()->IsSceneTreeReadOnly()) {
        return false;
    }

    if (node == nullptr || script_path.empty()) {
        return false;
    }

    auto* editor = Editor::GetInstance();
    auto* context = editor->GetEngineContext();
    if (context == nullptr) {
        return false;
    }

    Ref<Resource> resource = ResourceLoader::Load(script_path,
                                                  "PythonScript",
                                                  ResourceFormatLoader::CacheMode::Replace);
    Ref<PythonScript> script = dynamic_pointer_cast<PythonScript>(resource);
    if (!script.IsValid()) {
        LOG_ERROR("Failed to load Python script '{}'.", script_path);
        return false;
    }

    if (!context->ExecuteSceneCommand(std::make_unique<SetNodePropertyCommand>(
                node->GetInstanceId(),
                "script",
                Variant(script)))) {
        return false;
    }

    editor->SetSelected(node);
    RequestOpenScript(script->GetPath().empty() ? script_path : script->GetPath());
    return true;
}

bool SceneEditorPanel::AcceptResourceDropOnNode(Node* node) {
    auto* editor = Editor::GetInstance();
    const bool read_only = editor->IsSceneTreeReadOnly();
    if (read_only) {
        return false;
    }

    if (node == nullptr || !ImGui::BeginDragDropTarget()) {
        return false;
    }

    const Node* edited_root = editor->GetEditedSceneRoot();
    bool accepted = false;
    const ImGuiPayload* python_payload = ImGui::AcceptDragDropPayload("GobotPythonScriptResource");
    if (python_payload != nullptr && python_payload->Data != nullptr && python_payload->DataSize > 0) {
        pending_drop_action_ = PendingDropAction{
                PendingDropAction::Kind::AttachScript,
                node->GetInstanceId(),
                ObjectID{},
                std::string(static_cast<const char*>(python_payload->Data))};
        accepted = true;
    }

    if (!accepted) {
        const ImGuiPayload* peek_scene = ImGui::AcceptDragDropPayload(
                "GobotSceneResource",
                ImGuiDragDropFlags_AcceptPeekOnly | ImGuiDragDropFlags_AcceptNoDrawDefaultRect);
        if (peek_scene != nullptr && peek_scene->Data != nullptr && peek_scene->DataSize > 0) {
            const std::string scene_path(static_cast<const char*>(peek_scene->Data));
            const std::string owner_path =
                    (editor->GetEngineContext() != nullptr && !editor->GetEngineContext()->GetSceneSourcePath().empty())
                            ? editor->GetEngineContext()->GetSceneSourcePath()
                            : editor->GetCurrentScenePath();

            // Dropping a Robot3D tool .jscn directly onto an editable mounted Robot3D scene instance
            // routes to RequestReplaceSceneInstance (lossless direct / lossy confirmation modal).
            const bool is_editable_mounted_tool_instance =
                    node->GetSceneInstance().IsValid() &&
                    !Node::IsInheritedSceneInstanceNode(node, edited_root) &&
                    Object::PointerCastTo<Robot3D>(node) != nullptr &&
                    Object::PointerCastTo<Joint3D>(node->GetParent()) != nullptr;
            const SceneAssetSummary dragged_summary =
                    is_editable_mounted_tool_instance ? SceneAuthoring::InspectSceneAsset(scene_path)
                                                      : SceneAssetSummary{};

            if (is_editable_mounted_tool_instance && dragged_summary.valid && dragged_summary.root_is_robot3d) {
                const ReplaceSceneInstancePreview preview = SceneAuthoring::InspectReplaceSceneInstance(
                        node, scene_path, edited_root, owner_path, read_only);
                const bool same_scene = preview.valid && preview.old_scene_path == preview.new_scene_path;
                const bool can_replace = preview.valid && !same_scene;
                const ImU32 border_col = !can_replace
                        ? IM_COL32(245, 76, 76, 240)
                        : (preview.HasPotentialDataLoss()
                                   ? IM_COL32(245, 188, 66, 240)
                                   : IM_COL32(52, 212, 248, 240));
                ImGui::GetWindowDrawList()->AddRect(
                        ImGui::GetItemRectMin(), ImGui::GetItemRectMax(), border_col, 2.0f, 0, 1.8f);

                ImGui::BeginTooltip();
                if (can_replace) {
                    ImGui::TextColored({0.35f, 0.92f, 0.58f, 1.0f},
                                       "%s Replace '%s' with '%s'",
                                       ICON_MDI_SWAP_HORIZONTAL,
                                       node->GetName().c_str(),
                                       preview.replacement_asset.file_name.c_str());
                    if (preview.HasPotentialDataLoss()) {
                        ImGui::TextColored({0.96f, 0.74f, 0.26f, 1.0f},
                                           "%s Confirmation required: %zu incompatible override(s), %zu local child(ren).",
                                           ICON_MDI_ALERT,
                                           preview.incompatible_overrides.size(),
                                           preview.local_child_count);
                    }
                } else {
                    const std::string err_msg = same_scene
                            ? ("Already mounts '" + preview.replacement_asset.file_name + "'.")
                            : preview.reason;
                    ImGui::TextColored({0.96f, 0.36f, 0.36f, 1.0f},
                                       "%s %s",
                                       ICON_MDI_ALERT_CIRCLE,
                                       err_msg.c_str());
                }
                ImGui::EndTooltip();

                const ImGuiPayload* delivered = ImGui::AcceptDragDropPayload(
                        "GobotSceneResource", ImGuiDragDropFlags_AcceptNoDrawDefaultRect);
                if (delivered != nullptr && delivered->IsDelivery()) {
                    if (can_replace) {
                        pending_drop_action_ = PendingDropAction{
                                PendingDropAction::Kind::ReplaceSceneInstance,
                                node->GetInstanceId(),
                                ObjectID{},
                                scene_path};
                        accepted = true;
                    } else if (!same_scene && !preview.reason.empty()) {
                        editor->SetAuthoringStatusNotice(true, preview.reason);
                    }
                }
            } else {
                const SceneDropValidation validation = SceneAuthoring::InspectSceneResourceDrop(
                        scene_path, node, edited_root, owner_path, read_only);

                const ImU32 border_col = validation.valid
                        ? (validation.action_kind == SceneDropActionKind::MountRobotOnJoint
                                   ? IM_COL32(48, 224, 148, 240)
                                   : IM_COL32(72, 180, 248, 240))
                        : IM_COL32(245, 76, 76, 240);
                ImGui::GetWindowDrawList()->AddRect(
                        ImGui::GetItemRectMin(), ImGui::GetItemRectMax(), border_col, 2.0f, 0, 1.8f);

                ImGui::BeginTooltip();
                if (validation.valid) {
                    ImGui::TextColored({0.35f, 0.92f, 0.58f, 1.0f},
                                       "%s %s",
                                       ICON_MDI_CHECK_CIRCLE,
                                       validation.summary.c_str());
                    if (!validation.advisory_warning.empty()) {
                        ImGui::TextColored({0.96f, 0.76f, 0.28f, 1.0f}, "%s", validation.advisory_warning.c_str());
                    }
                } else {
                    ImGui::TextColored({0.96f, 0.36f, 0.36f, 1.0f},
                                       "%s %s",
                                       ICON_MDI_ALERT_CIRCLE,
                                       validation.reason.c_str());
                }
                ImGui::EndTooltip();

                const ImGuiPayload* delivered = ImGui::AcceptDragDropPayload(
                        "GobotSceneResource", ImGuiDragDropFlags_AcceptNoDrawDefaultRect);
                if (delivered != nullptr && delivered->IsDelivery()) {
                    if (validation.valid) {
                        pending_drop_action_ = PendingDropAction{
                                PendingDropAction::Kind::AddSceneInstance,
                                node->GetInstanceId(),
                                ObjectID{},
                                scene_path};
                        accepted = true;
                    } else if (!validation.reason.empty()) {
                        editor->SetAuthoringStatusNotice(true, validation.reason);
                    }
                }
            }
        }
    }

    if (!accepted) {
        const ImGuiPayload* mesh_peek = ImGui::AcceptDragDropPayload(
                "GobotMeshResource",
                ImGuiDragDropFlags_AcceptPeekOnly | ImGuiDragDropFlags_AcceptNoDrawDefaultRect);
        if (mesh_peek != nullptr && mesh_peek->Data != nullptr && mesh_peek->DataSize > 0) {
            const std::string mesh_path(static_cast<const char*>(mesh_peek->Data));
            const bool can_add = CanAddChildToNode(node, edited_root, read_only);
            ImGui::GetWindowDrawList()->AddRect(
                    ImGui::GetItemRectMin(), ImGui::GetItemRectMax(),
                    can_add ? IM_COL32(72, 180, 248, 240) : IM_COL32(245, 76, 76, 240), 2.0f, 0, 1.8f);
            ImGui::BeginTooltip();
            if (can_add) {
                ImGui::TextColored({0.35f, 0.92f, 0.58f, 1.0f}, "%s Add mesh '%s' under '%s'",
                                   ICON_MDI_CHECK_CIRCLE,
                                   std::filesystem::path(mesh_path).filename().string().c_str(),
                                   node->GetName().c_str());
            } else {
                ImGui::TextColored({0.96f, 0.36f, 0.36f, 1.0f}, "%s Cannot add mesh under '%s'",
                                   ICON_MDI_ALERT_CIRCLE, node->GetName().c_str());
            }
            ImGui::EndTooltip();
            const ImGuiPayload* delivered = ImGui::AcceptDragDropPayload(
                    "GobotMeshResource", ImGuiDragDropFlags_AcceptNoDrawDefaultRect);
            if (delivered != nullptr && delivered->IsDelivery() && can_add) {
                pending_drop_action_ = PendingDropAction{
                        PendingDropAction::Kind::AddMeshInstance,
                        node->GetInstanceId(),
                        ObjectID{},
                        mesh_path};
                accepted = true;
            }
        }
    }

    if (!accepted) {
        const ImGuiPayload* mat_peek = ImGui::AcceptDragDropPayload(
                "GobotMaterialResource",
                ImGuiDragDropFlags_AcceptPeekOnly | ImGuiDragDropFlags_AcceptNoDrawDefaultRect);
        if (mat_peek != nullptr && mat_peek->Data != nullptr && mat_peek->DataSize > 0) {
            const std::string mat_path(static_cast<const char*>(mat_peek->Data));
            const auto* mesh_node = Object::PointerCastTo<MeshInstance3D>(node);
            std::string prop_err;
            const bool can_apply = (mesh_node != nullptr && mesh_node->CanEditProperty("material", &prop_err));
            ImGui::GetWindowDrawList()->AddRect(
                    ImGui::GetItemRectMin(), ImGui::GetItemRectMax(),
                    can_apply ? IM_COL32(52, 224, 148, 240) : IM_COL32(245, 76, 76, 240), 2.0f, 0, 1.8f);
            ImGui::BeginTooltip();
            if (can_apply) {
                ImGui::TextColored({0.35f, 0.92f, 0.58f, 1.0f}, "%s Apply material '%s' to '%s'",
                                   ICON_MDI_CHECK_CIRCLE,
                                   std::filesystem::path(mat_path).filename().string().c_str(),
                                   node->GetName().c_str());
            } else {
                ImGui::TextColored({0.96f, 0.36f, 0.36f, 1.0f}, "%s %s",
                                   ICON_MDI_ALERT_CIRCLE,
                                   mesh_node == nullptr ? "Drop material onto a MeshInstance3D node."
                                                        : (prop_err.empty() ? "Target material is read-only." : prop_err.c_str()));
            }
            ImGui::EndTooltip();
            const ImGuiPayload* delivered = ImGui::AcceptDragDropPayload(
                    "GobotMaterialResource", ImGuiDragDropFlags_AcceptNoDrawDefaultRect);
            if (delivered != nullptr && delivered->IsDelivery()) {
                if (can_apply) {
                    pending_drop_action_ = PendingDropAction{
                            PendingDropAction::Kind::ApplyMaterial,
                            node->GetInstanceId(),
                            ObjectID{},
                            mat_path};
                    accepted = true;
                } else {
                    editor->SetAuthoringStatusNotice(
                            true, mesh_node == nullptr ? "Material must be dropped onto a MeshInstance3D." : prop_err);
                }
            }
        }
    }

    if (!accepted) {
        const ImGuiPayload* model_peek = ImGui::AcceptDragDropPayload(
                "GobotRobotModelResource",
                ImGuiDragDropFlags_AcceptPeekOnly | ImGuiDragDropFlags_AcceptNoDrawDefaultRect);
        if (model_peek != nullptr && model_peek->Data != nullptr && model_peek->DataSize > 0) {
            const std::string model_path(static_cast<const char*>(model_peek->Data));
            const bool can_add = CanAddChildToNode(node, edited_root, read_only);
            ImGui::GetWindowDrawList()->AddRect(
                    ImGui::GetItemRectMin(), ImGui::GetItemRectMax(),
                    can_add ? IM_COL32(72, 180, 248, 240) : IM_COL32(245, 76, 76, 240), 2.0f, 0, 1.8f);
            ImGui::BeginTooltip();
            if (can_add) {
                ImGui::TextColored({0.35f, 0.92f, 0.58f, 1.0f}, "%s Import '%s' in-memory under '%s'",
                                   ICON_MDI_CHECK_CIRCLE,
                                   std::filesystem::path(model_path).filename().string().c_str(),
                                   node->GetName().c_str());
            } else {
                ImGui::TextColored({0.96f, 0.36f, 0.36f, 1.0f}, "%s Cannot import under '%s'",
                                   ICON_MDI_ALERT_CIRCLE, node->GetName().c_str());
            }
            ImGui::EndTooltip();
            const ImGuiPayload* delivered = ImGui::AcceptDragDropPayload(
                    "GobotRobotModelResource", ImGuiDragDropFlags_AcceptNoDrawDefaultRect);
            if (delivered != nullptr && delivered->IsDelivery() && can_add) {
                pending_drop_action_ = PendingDropAction{
                        PendingDropAction::Kind::ImportRobotModel,
                        node->GetInstanceId(),
                        ObjectID{},
                        model_path};
                accepted = true;
            }
        }
    }

    if (!accepted) {
        const ImGuiPayload* peek_payload =
                ImGui::AcceptDragDropPayload("GobotSceneNode", ImGuiDragDropFlags_AcceptPeekOnly);
        if (peek_payload != nullptr &&
            peek_payload->Data != nullptr &&
            peek_payload->DataSize == static_cast<int>(sizeof(ObjectID))) {
            ObjectID dragged_id{};
            std::memcpy(&dragged_id, peek_payload->Data, sizeof(ObjectID));
            Node* dragged = ResolveLiveEditedSceneNode(dragged_id, editor->GetEditedSceneRoot());
            if (CanReparentNode(dragged, node, edited_root, read_only)) {
                const ImGuiPayload* delivered = ImGui::AcceptDragDropPayload("GobotSceneNode");
                if (delivered != nullptr && delivered->IsDelivery()) {
                    pending_drop_action_ = PendingDropAction{
                            PendingDropAction::Kind::ReparentNode,
                            node->GetInstanceId(),
                            dragged_id,
                            {}};
                    accepted = true;
                }
            }
        }
    }

    ImGui::EndDragDropTarget();
    return accepted;
}

bool SceneEditorPanel::DetachScript(Node* node) {
    if (Editor::GetInstance()->IsSceneTreeReadOnly()) {
        return false;
    }

    if (node == nullptr || !node->GetScript().IsValid()) {
        return false;
    }

    auto* context = Editor::GetInstance()->GetEngineContext();
    return context != nullptr &&
           context->ExecuteSceneCommand(std::make_unique<SetNodePropertyCommand>(
                   node->GetInstanceId(),
                   "script",
                   Variant(Ref<PythonScript>())));
}

void SceneEditorPanel::DrawAddChildDialog() {
    if (open_add_child_dialog_) {
        ImGui::OpenPopup("Create New Node");
        open_add_child_dialog_ = false;
    }

    const ImGuiViewport* viewport = ImGui::GetMainViewport();
    ImGui::SetNextWindowPos(viewport->GetCenter(), ImGuiCond_Appearing, {0.5f, 0.5f});
    ImGui::SetNextWindowSize({820.0f, 620.0f}, ImGuiCond_Appearing);

    if (!ImGui::BeginPopupModal("Create New Node",
                                nullptr,
                                ImGuiWindowFlags_NoCollapse | ImGuiWindowFlags_NoSavedSettings)) {
        return;
    }

    Node* add_child_parent = ResolveLiveEditedSceneNode(
            add_child_parent_id_, Editor::GetInstance()->GetEditedSceneRoot());
    if (add_child_parent == nullptr) {
        add_child_parent_id_ = ObjectID{};
        ImGui::TextUnformatted("No parent selected");
        if (ImGui::Button("Cancel", {120.0f, 0.0f})) {
            ImGui::CloseCurrentPopup();
        }
        ImGui::EndPopup();
        return;
    }

    const float footer_height = ImGui::GetFrameHeightWithSpacing() + ImGui::GetStyle().ItemSpacing.y;
    ImGui::BeginChild("CreateNodeBody", {0.0f, -footer_height}, false);

    ImGui::BeginChild("CreateNodeSideBar", {170.0f, 0.0f}, true);
    ImGui::TextUnformatted("Favorites");
    ImGui::Separator();
    ImGui::TextDisabled("Node3D");
    ImGui::TextDisabled("MeshInstance3D");
    ImGui::TextDisabled("Box Mesh");
    ImGui::TextDisabled("Cylinder Mesh");
    ImGui::TextDisabled("Sphere Mesh");
    ImGui::Spacing();
    ImGui::TextUnformatted("Recent");
    ImGui::Separator();
    ImGui::TextDisabled("Node3D");
    ImGui::EndChild();

    ImGui::SameLine();

    ImGui::BeginChild("CreateNodeMain", {0.0f, 0.0f}, false);
    ImGui::TextUnformatted("Search");
    ImGui::SetNextItemWidth(-1.0f);
    if (ImGui::IsWindowAppearing()) {
        ImGui::SetKeyboardFocusHere();
    }
    ImGui::InputTextWithHint("##AddNodeSearch", "Search node type...", &add_node_search_);
    DrawHoverTooltip("Filter node types by class name or display name");
    ImGui::TextUnformatted("Matches");
    ImGui::Separator();

    ImGui::BeginChild("CreateNodeMatches", {0.0f, -110.0f}, true);
    const AddNodeTree node_tree = BuildAddNodeTree(NodeCreationRegistry::GetNodeTypes());
    bool had_visible_entry = false;
    bool create_requested = false;

    std::function<void(std::size_t)> draw_tree_item = [&](std::size_t item_index) {
        if (!AddNodeTreeItemMatches(node_tree, item_index, add_node_search_)) {
            return;
        }

        had_visible_entry = true;

        const auto& item = node_tree.items[item_index];
        const auto* entry = item.entry;
        std::vector<std::size_t> visible_children;
        visible_children.reserve(item.children.size());
        for (const auto child_index : item.children) {
            if (AddNodeTreeItemMatches(node_tree, child_index, add_node_search_)) {
                visible_children.push_back(child_index);
            }
        }

        ImGuiTreeNodeFlags flags = ImGuiTreeNodeFlags_OpenOnArrow |
                                   ImGuiTreeNodeFlags_SpanAvailWidth |
                                   ImGuiTreeNodeFlags_FramePadding;
        if (selected_add_node_id_ == entry->id) {
            flags |= ImGuiTreeNodeFlags_Selected;
        }
        if (visible_children.empty()) {
            flags |= ImGuiTreeNodeFlags_Leaf | ImGuiTreeNodeFlags_NoTreePushOnOpen;
        }
        if (!add_node_search_.empty()) {
            ImGui::SetNextItemOpen(true, ImGuiCond_Always);
        }

        const std::string item_id = "##AddNode_" + entry->id;
        const bool open = ImGui::TreeNodeEx(item_id.c_str(), flags);
        const bool item_clicked = ImGui::IsItemClicked() && !ImGui::IsItemToggledOpen();
        const bool item_double_clicked = ImGui::IsItemHovered() && ImGui::IsMouseDoubleClicked(ImGuiMouseButton_Left);
        ImGui::SameLine();
        DrawInlineEditorIcon(GetTypeEditorIcon(entry->id));
        if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayNormal | ImGuiHoveredFlags_NoSharedDelay)) {
            ImGui::SetTooltip("%s", entry->id.c_str());
        }
        ImGui::SameLine();
        ImGui::TextUnformatted(entry->display_name.c_str());
        if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayNormal | ImGuiHoveredFlags_NoSharedDelay)) {
            ImGui::BeginTooltip();
            ImGui::TextUnformatted(entry->display_name.c_str());
            ImGui::Separator();
            ImGui::TextUnformatted(entry->id.c_str());
            if (!entry->description.empty()) {
                ImGui::Spacing();
                ImGui::TextWrapped("%s", entry->description.c_str());
            }
            ImGui::EndTooltip();
        }
        if (item_clicked) {
            selected_add_node_id_ = entry->id;
        }
        if (item_double_clicked) {
            selected_add_node_id_ = entry->id;
            create_requested = CreateSelectedAddNode();
        }

        if (open && !visible_children.empty()) {
            for (const auto child_index : visible_children) {
                draw_tree_item(child_index);
                if (create_requested) {
                    break;
                }
            }
            ImGui::TreePop();
        }
    };

    for (const auto root_index : node_tree.roots) {
        draw_tree_item(root_index);
        if (create_requested) {
            break;
        }
    }

    if (create_requested) {
        ImGui::CloseCurrentPopup();
    }

    if (!had_visible_entry) {
        ImGui::TextDisabled("No node types found");
    }
    ImGui::EndChild();

    ImGui::TextUnformatted("Description");
    ImGui::Separator();
    const NodeCreationEntry* selected_entry = nullptr;
    if (!selected_add_node_id_.empty()) {
        selected_entry = NodeCreationRegistry::FindNodeType(selected_add_node_id_);
    }
    if (selected_entry != nullptr) {
        ImGui::TextWrapped("%s", selected_entry->description.c_str());
    } else {
        ImGui::TextDisabled("Select a node type to see details.");
    }

    if (selected_entry != nullptr && ImGui::IsKeyPressed(ImGuiKey_Enter)) {
        if (CreateSelectedAddNode()) {
            ImGui::CloseCurrentPopup();
        }
    }

    ImGui::EndChild();
    ImGui::EndChild();

    ImGui::Separator();
    const float button_width = 120.0f;
    if (ImGui::Button("Cancel", {button_width, 0.0f})) {
        ImGui::CloseCurrentPopup();
    }
    ImGui::SameLine(ImGui::GetWindowWidth() - button_width - ImGui::GetStyle().WindowPadding.x);
    const bool can_create = selected_entry != nullptr;
    if (!can_create) {
        ImGui::BeginDisabled();
    }
    if (ImGui::Button("Create", {button_width, 0.0f})) {
        if (CreateSelectedAddNode()) {
            ImGui::CloseCurrentPopup();
        }
    }
    if (!can_create) {
        ImGui::EndDisabled();
    }

    ImGui::EndPopup();
}

void SceneEditorPanel::DrawAttachScriptDialog() {
    if (open_attach_script_dialog_) {
        ImGui::OpenPopup("Attach Node Script");
        open_attach_script_dialog_ = false;
    }

    const ImGuiViewport* viewport = ImGui::GetMainViewport();
    ImGui::SetNextWindowPos(viewport->GetCenter(), ImGuiCond_Appearing, {0.5f, 0.5f});
    ImGui::SetNextWindowSize({720.0f, 520.0f}, ImGuiCond_Appearing);

    if (!ImGui::BeginPopupModal("Attach Node Script",
                                nullptr,
                                ImGuiWindowFlags_NoCollapse | ImGuiWindowFlags_NoSavedSettings)) {
        return;
    }

    Node* attach_script_node = ResolveLiveEditedSceneNode(
            attach_script_node_id_, Editor::GetInstance()->GetEditedSceneRoot());
    if (attach_script_node == nullptr) {
        attach_script_node_id_ = ObjectID{};
        ImGui::TextUnformatted("No node selected.");
        if (ImGui::Button("Close", {120.0f, 0.0f})) {
            ImGui::CloseCurrentPopup();
        }
        ImGui::EndPopup();
        return;
    }

        ImGui::Text("Node:");
        ImGui::SameLine(150.0f);
        ImGui::TextUnformatted(attach_script_node->GetName().c_str());
        DrawHoverTooltip("Node that will receive the Python script");

        ImGui::Text("Script:");
        ImGui::SameLine(150.0f);
    const float mode_button_width = 180.0f;
    if (ImGui::Selectable("New Script",
                          attach_script_create_new_,
                          ImGuiSelectableFlags_DontClosePopups,
                          {mode_button_width, ImGui::GetFrameHeight()})) {
        attach_script_create_new_ = true;
    }
    ImGui::SameLine();
    if (ImGui::Selectable("Existing Script",
                          !attach_script_create_new_,
                          ImGuiSelectableFlags_DontClosePopups,
                          {mode_button_width, ImGui::GetFrameHeight()})) {
        attach_script_create_new_ = false;
    }

    ImGui::Separator();

    const float footer_height = ImGui::GetFrameHeightWithSpacing() + ImGui::GetStyle().ItemSpacing.y;
    ImGui::BeginChild("AttachScriptBody", {0.0f, -footer_height}, false);

    if (attach_script_create_new_) {
        ImGui::TextUnformatted("Path:");
        ImGui::SameLine(150.0f);
        ImGui::SetNextItemWidth(-1.0f);
        if (ImGui::IsWindowAppearing()) {
            ImGui::SetKeyboardFocusHere();
        }
    ImGui::InputText("##AttachScriptPath", &attach_script_path_);
        DrawHoverTooltip("Target script path. Must be a project-local res:// .py file");

        ImGui::TextUnformatted("Template:");
        ImGui::SameLine(150.0f);
        ImGui::Checkbox("Use default NodeScript template", &attach_script_template_enabled_);
        DrawHoverTooltip("Create the file with Gobot's default NodeScript stub");

        const std::string normalized_path = EnsurePythonScriptExtension(attach_script_path_);
        const bool valid_path = IsProjectLocalScriptPath(normalized_path);
        const std::string global_path = ProjectSettings::GetInstance()->GlobalizePath(normalized_path);
        const bool file_exists = valid_path && std::filesystem::exists(global_path);

        ImGui::Spacing();
        ImGui::BeginChild("AttachScriptStatus", {0.0f, 140.0f}, true);
        if (!valid_path) {
            ImGui::TextColored({1.0f, 0.35f, 0.35f, 1.0f},
                               "%s Path must be a res:// .py file.",
                               ICON_MDI_ALERT_CIRCLE);
        } else if (file_exists) {
            ImGui::TextColored({0.45f, 1.0f, 0.45f, 1.0f},
                               "%s File exists; it will be reused.",
                               ICON_MDI_CHECK_CIRCLE);
            ImGui::TextColored({0.45f, 1.0f, 0.45f, 1.0f},
                               "%s Existing script will be loaded and attached.",
                               ICON_MDI_CHECK_CIRCLE);
        } else {
            ImGui::TextColored({0.45f, 1.0f, 0.45f, 1.0f},
                               "%s New script file will be created.",
                               ICON_MDI_CHECK_CIRCLE);
            ImGui::TextColored({0.45f, 1.0f, 0.45f, 1.0f},
                               "%s It will be attached to the selected node.",
                               ICON_MDI_CHECK_CIRCLE);
        }
        ImGui::EndChild();
    } else {
        ImGui::TextUnformatted("Filter:");
        ImGui::SameLine(150.0f);
        ImGui::SetNextItemWidth(-1.0f);
        if (ImGui::IsWindowAppearing()) {
            ImGui::SetKeyboardFocusHere();
        }
        ImGui::InputTextWithHint("##AttachScriptSearch", "Search Python scripts...", &attach_script_search_);
        DrawHoverTooltip("Filter existing project Python scripts");

        if (ImGui::Button(ICON_MDI_REFRESH " Refresh")) {
            attach_script_candidates_ = FindProjectPythonScripts();
        }
        DrawHoverTooltip("Rescan the current project for Python scripts");

        ImGui::BeginChild("AttachScriptList", {0.0f, 0.0f}, true);
        bool showed_any = false;
        for (const std::string& script_path : attach_script_candidates_) {
            if (!ContainsCaseInsensitive(script_path, attach_script_search_)) {
                continue;
            }
            showed_any = true;
            const bool selected = attach_selected_script_path_ == script_path;
            const std::string item_label = std::string(ICON_MDI_LANGUAGE_PYTHON "  ") + script_path;
            if (ImGui::Selectable(item_label.c_str(), selected)) {
                attach_selected_script_path_ = script_path;
            }
            DrawHoverTooltip(script_path);
            if (ImGui::IsItemHovered() && ImGui::IsMouseDoubleClicked(ImGuiMouseButton_Left)) {
                attach_selected_script_path_ = script_path;
                if (AttachSelectedScript()) {
                    ImGui::CloseCurrentPopup();
                }
            }
        }
        if (!showed_any) {
            ImGui::TextDisabled("No Python scripts found in the current project.");
        }
        ImGui::EndChild();
    }

    ImGui::EndChild();

    ImGui::Separator();
    const float button_width = 120.0f;
    const char* action_label = attach_script_create_new_
                               ? (std::filesystem::exists(ProjectSettings::GetInstance()->GlobalizePath(
                                          EnsurePythonScriptExtension(attach_script_path_)))
                                  ? "Load"
                                  : "Create")
                               : "Attach";
    const bool can_attach = attach_script_create_new_
                            ? IsProjectLocalScriptPath(EnsurePythonScriptExtension(attach_script_path_))
                            : !attach_selected_script_path_.empty();

    if (!can_attach) {
        ImGui::BeginDisabled();
    }
    if (ImGui::Button(action_label, {button_width, 0.0f}) ||
        (can_attach && ImGui::IsKeyPressed(ImGuiKey_Enter))) {
        if (AttachSelectedScript()) {
            ImGui::CloseCurrentPopup();
        }
    }
    if (!can_attach) {
        ImGui::EndDisabled();
    }
    ImGui::SameLine();
    if (ImGui::Button("Cancel", {button_width, 0.0f})) {
        attach_script_node_id_ = ObjectID{};
        attach_script_candidates_.clear();
        ImGui::CloseCurrentPopup();
    }

    ImGui::EndPopup();
}

SceneTreeFilterPlan SceneEditorPanel::ParseFilterQuery(std::string_view filter_query) {
    const std::string_view trimmed = TrimAsciiWhitespace(filter_query);
    if (trimmed.empty()) {
        return {};
    }
    if (StartsWithCaseInsensitive(trimmed, "group:")) {
        return {SceneTreeFilterPlan::Mode::Group,
                std::string(TrimAsciiWhitespace(trimmed.substr(6)))};
    }
    if (StartsWithCaseInsensitive(trimmed, "g:")) {
        return {SceneTreeFilterPlan::Mode::Group,
                std::string(TrimAsciiWhitespace(trimmed.substr(2)))};
    }
    if (StartsWithCaseInsensitive(trimmed, "type:")) {
        return {SceneTreeFilterPlan::Mode::Type,
                std::string(TrimAsciiWhitespace(trimmed.substr(5)))};
    }
    if (StartsWithCaseInsensitive(trimmed, "t:")) {
        return {SceneTreeFilterPlan::Mode::Type,
                std::string(TrimAsciiWhitespace(trimmed.substr(2)))};
    }
    return {SceneTreeFilterPlan::Mode::NameSubstring, std::string(trimmed)};
}

std::vector<Node*> SceneEditorPanel::CollectDirectFilterMatches(
        const Node* scene_root,
        std::string_view filter_query) {
    if (scene_root == nullptr) {
        return {};
    }

    const SceneTreeFilterPlan plan = ParseFilterQuery(filter_query);
    if (plan.mode == SceneTreeFilterPlan::Mode::Group) {
        if (plan.argument.empty()) {
            return {};
        }
        if (const SceneTree* tree = scene_root->GetTree(); tree != nullptr) {
            return tree->GetNodesInGroup(plan.argument, scene_root);
        }
        return scene_root->FindNodesInGroup(plan.argument);
    }

    if (plan.mode == SceneTreeFilterPlan::Mode::Type) {
        if (plan.argument.empty()) {
            return {};
        }
        if (const SceneTree* tree = scene_root->GetTree(); tree != nullptr) {
            return tree->GetNodesByType(plan.argument, scene_root, NodeTypeMatchMode::IncludeDerived);
        }
        return scene_root->FindNodesByType(plan.argument, NodeTypeMatchMode::IncludeDerived);
    }

    std::vector<Node*> matches;
    std::vector<const Node*> stack;
    stack.push_back(scene_root);
    while (!stack.empty()) {
        const Node* current = stack.back();
        stack.pop_back();
        if (current == nullptr) {
            continue;
        }
        if (plan.mode == SceneTreeFilterPlan::Mode::All ||
            ContainsCaseInsensitive(current->GetName(), plan.argument)) {
            matches.push_back(const_cast<Node*>(current));
        }
        const std::size_t child_count = current->GetChildCount();
        for (std::size_t i = child_count; i > 0; --i) {
            stack.push_back(current->GetChild(static_cast<int>(i - 1)));
        }
    }
    return matches;
}

bool SceneEditorPanel::NodeOrDescendantMatchesFilter(
        const Node* node,
        std::string_view filter_query,
        const Node* scope_root) {
    if (node == nullptr) {
        return false;
    }
    if (scope_root != nullptr && node != scope_root && !scope_root->IsAncestorOf(node)) {
        return false;
    }

    const SceneTreeFilterPlan plan = ParseFilterQuery(filter_query);
    if (plan.mode == SceneTreeFilterPlan::Mode::All) {
        return true;
    }
    if (plan.mode == SceneTreeFilterPlan::Mode::Group ||
        plan.mode == SceneTreeFilterPlan::Mode::Type) {
        return !CollectDirectFilterMatches(node, filter_query).empty();
    }

    if (ContainsCaseInsensitive(node->GetName(), plan.argument)) {
        return true;
    }
    for (std::size_t i = 0; i < node->GetChildCount(); ++i) {
        if (NodeOrDescendantMatchesFilter(node->GetChild(static_cast<int>(i)), filter_query, scope_root)) {
            return true;
        }
    }
    return false;
}

bool SceneEditorPanel::DrawNode(Node* node)
{
    bool show = true;

    auto* editor = Editor::GetInstance();

    if(!node)
        return false;

    std::string name = node->GetName();

    if (filter_->IsActive()) {
        if (active_filter_plan_.mode == SceneTreeFilterPlan::Mode::Group ||
            active_filter_plan_.mode == SceneTreeFilterPlan::Mode::Type) {
            const ObjectID node_id = node->GetInstanceId();
            show = active_filter_visible_ids_.contains(node_id);
            if (show && !active_filter_direct_match_ids_.contains(node_id)) {
                ImGui::SetNextItemOpen(true);
            }
        } else if (active_filter_plan_.mode == SceneTreeFilterPlan::Mode::NameSubstring) {
            show = NodeOrDescendantMatchesFilter(
                    node, active_filter_plan_.argument, editor->GetSceneTreeRoot());
            if (show && !ContainsCaseInsensitive(name, active_filter_plan_.argument)) {
                ImGui::SetNextItemOpen(true);
            }
        }
    }

    if (show) {
        const bool read_only = editor->IsSceneTreeReadOnly();
        const Node* edited_scene_root = read_only ? nullptr : editor->GetEditedSceneRoot();
        const SceneTreeNodeDisplayInfo display_info = DescribeNode(node, edited_scene_root);
        const bool can_delete = CanDeleteNode(node, edited_scene_root, read_only);
        const bool can_rename = CanRenameNode(node, edited_scene_root, read_only);
        const bool can_add_child = CanAddChildToNode(node, edited_scene_root, read_only);
        const Ref<PackedScene> scene_instance = node->GetSceneInstance();
        const Ref<PythonScript> python_script = node->GetScript();
        const bool has_script = python_script.IsValid();
        const bool is_scene_instance = display_info.is_instance_root;
        const bool can_open_scene_instance = is_scene_instance && !scene_instance->GetPath().empty();
        const bool can_open_script = has_script && !python_script->GetPath().empty();
        auto* node_3d = Object::PointerCastTo<Node3D>(node);
        const bool has_visibility_toggle = node_3d != nullptr && !read_only;
        const bool node_visible = node_3d == nullptr || node_3d->IsVisible();
        const bool node_visible_in_tree = node_3d == nullptr || node_3d->IsVisibleInTree();
        bool delete_node = false;
        bool script_icon_clicked = false;
        bool open_instance_clicked = false;
        bool visibility_icon_clicked = false;

        if (pending_reveal_node_ != nullptr &&
            pending_reveal_node_ != node &&
            node->IsAncestorOf(pending_reveal_node_)) {
            ImGui::SetNextItemOpen(true);
        }

        ImGui::PushID(node);
        visible_row_ids_.push_back(node->GetInstanceId());

        ImGuiTreeNodeFlags node_flags = (editor->IsSelected(node) ? ImGuiTreeNodeFlags_Selected : 0);
        node_flags |= ImGuiTreeNodeFlags_OpenOnArrow |
                      ImGuiTreeNodeFlags_FramePadding | ImGuiTreeNodeFlags_AllowOverlap | ImGuiTreeNodeFlags_SpanAvailWidth;
        if (!is_scene_instance) {
            node_flags |= ImGuiTreeNodeFlags_DefaultOpen;
        }

        const bool suppress_tree_push = node->GetChildCount() == 0;
        if(suppress_tree_push) {
            node_flags |= ImGuiTreeNodeFlags_Leaf | ImGuiTreeNodeFlags_NoTreePushOnOpen;
        }

        bool double_clicked = false;
        if(node->GetInstanceId() == double_clicked_id_) {
            if (can_rename) {
                double_clicked = true;
            } else {
                ClearInlineRename();
            }
        }

        ImGui::PushStyleColor(ImGuiCol_Text,
                              node_visible_in_tree
                                      ? ImVec4(ImGuiUtilities::GetIconColor())
                                      : ImGui::GetStyleColorVec4(ImGuiCol_TextDisabled));

        bool node_open = ImGui::TreeNodeEx(node,
                                           node_flags,
                                           "%s",
                                           "");
        const ImGuiID row_tree_id = ImGui::GetItemID();
        const bool toggled_open = ImGui::IsItemToggledOpen();
        ImRect node_row_rect(ImGui::GetItemRectMin(), ImGui::GetItemRectMax());
        node_row_rect.Max.x = ImGui::GetWindowPos().x + ImGui::GetWindowContentRegionMax().x;
        ImGui::PopStyleColor();
        if (CanDragNode(node, edited_scene_root, read_only) &&
            ImGui::BeginDragDropSource(ImGuiDragDropFlags_SourceAllowNullID)) {
            const ObjectID dragged_id = node->GetInstanceId();
            ImGui::SetDragDropPayload("GobotSceneNode", &dragged_id, sizeof(dragged_id));
            ImGui::Text("Move %s", name.c_str());
            ImGui::EndDragDropSource();
        }
        const bool dropped_resource_on_row = AcceptResourceDropOnNode(node);
        ImGui::SameLine();
        if (!node_visible_in_tree) {
            ImGui::BeginDisabled();
        }
        DrawInlineEditorIcon(GetNodeEditorIcon(*node));
        if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayNormal | ImGuiHoveredFlags_NoSharedDelay)) {
            ImGui::SetTooltip("%s", node->GetType().get_name().data());
        }
        if (!node_visible_in_tree) {
            ImGui::EndDisabled();
        }
        node_row_rect.Add(ImRect(ImGui::GetItemRectMin(), ImGui::GetItemRectMax()));
        ImGui::SameLine();

        const ImGuiStyle& style = ImGui::GetStyle();
        const float button_spacing = style.ItemInnerSpacing.x;
        const float icon_button_width = std::max({
                ImGui::GetFrameHeight(),
                ImGui::CalcTextSize(ICON_MDI_EYE).x + style.FramePadding.x * 2.0f,
                ImGui::CalcTextSize(ICON_MDI_EYE_OFF).x + style.FramePadding.x * 2.0f,
                ImGui::CalcTextSize(ICON_MDI_EYE_OUTLINE).x + style.FramePadding.x * 2.0f,
                ImGui::CalcTextSize(ICON_MDI_OPEN_IN_NEW).x + style.FramePadding.x * 2.0f,
                ImGui::CalcTextSize(ICON_MDI_LANGUAGE_PYTHON).x + style.FramePadding.x * 2.0f});
        ::ImGuiWindow* tree_window = ImGui::GetCurrentWindow();
        const float name_start_x = ImGui::GetCursorPosX();
        const char* name_begin = name.c_str();
        const char* name_end = name_begin + name.size();
        const ImVec2 name_size = ImGui::CalcTextSize(name_begin, name_end, false, 0.0f);
        const std::vector<SceneTreeBadgeSpec> row_badges = BuildNodeBadges(display_info, read_only);

        const int right_button_count =
                (has_visibility_toggle ? 1 : 0) + (is_scene_instance ? 1 : 0) + (has_script ? 1 : 0);
        const float right_actions_reserve = right_button_count > 0
                ? right_button_count * icon_button_width +
                  (right_button_count - 1) * button_spacing + style.ItemSpacing.x
                : 0.0f;
        float total_badges_width = 0.0f;
        for (std::size_t i = 0; i < row_badges.size(); ++i) {
            if (i > 0) {
                total_badges_width += style.ItemInnerSpacing.x;
            }
            total_badges_width += CalcStatusBadgeWidth(row_badges[i]);
        }
        const float badges_reserve = total_badges_width > 0.0f
                ? (total_badges_width + style.ItemSpacing.x)
                : 0.0f;
        const float full_row_extent_x =
                name_start_x + name_size.x + badges_reserve + right_actions_reserve;
        frame_max_content_right_x_ = std::max(frame_max_content_right_x_, full_row_extent_x);

        const float max_valid_scroll_x = std::max(
                0.0f,
                std::max(last_tree_content_right_x_, frame_max_content_right_x_) - tree_viewport_right_content_x_);
        const float effective_scroll_x = tree_window != nullptr
                ? std::min(std::max(0.0f, tree_window->Scroll.x), max_valid_scroll_x)
                : 0.0f;
        const float row_end_x = tree_viewport_right_content_x_ + effective_scroll_x;
        node_row_rect.Max.x = tree_window != nullptr
                ? (tree_window->Pos.x - tree_window->Scroll.x + row_end_x)
                : (ImGui::GetWindowPos().x + row_end_x);

        // In ultra-narrow SceneTree widths (~100-140px), yield right-hand action icons before
        // starving the node label down to zero so rows remain readable without overlapping icons.
        const float raw_avail_w = std::max(0.0f, row_end_x - name_start_x);
        const float min_readable_name = std::min(name_size.x, std::max(ImGui::GetFontSize() * 2.2f, 28.0f));
        bool show_visibility_btn = has_visibility_toggle;
        bool show_open_instance_btn = is_scene_instance;
        bool show_script_btn = has_script;
        float reserved_actions_w = 0.0f;
        auto try_reserve_action = [&](bool& flag) {
            if (!flag) {
                return;
            }
            const float next_w = reserved_actions_w + icon_button_width +
                                 (reserved_actions_w > 0.0f ? button_spacing : style.ItemSpacing.x);
            if (raw_avail_w - next_w >= min_readable_name) {
                reserved_actions_w = next_w;
            } else {
                flag = false;
            }
        };
        try_reserve_action(show_visibility_btn);
        try_reserve_action(show_open_instance_btn);
        try_reserve_action(show_script_btn);

        SceneTreeRowLayoutInput layout_input;
        layout_input.name_start_x = name_start_x;
        layout_input.row_end_x = row_end_x;
        layout_input.full_name_width = name_size.x;
        layout_input.min_name_width = std::max(ImGui::GetFontSize() * 3.0f, 36.0f);
        layout_input.item_spacing_x = style.ItemSpacing.x;
        layout_input.badge_spacing_x = style.ItemInnerSpacing.x;
        layout_input.button_width = icon_button_width;
        layout_input.button_spacing_x = button_spacing;
        layout_input.has_script_button = show_script_btn;
        layout_input.has_open_instance_button = show_open_instance_btn;
        layout_input.has_visibility_button = show_visibility_btn;
        layout_input.badge_kinds.reserve(row_badges.size());
        layout_input.badge_widths.reserve(row_badges.size());
        for (const auto& badge : row_badges) {
            layout_input.badge_kinds.push_back(badge.kind);
            layout_input.badge_widths.push_back(CalcStatusBadgeWidth(badge));
        }
        const SceneTreeRowLayout row_layout = ComputeNodeRowLayout(layout_input);
        last_row_layouts_[node->GetInstanceId()] = row_layout;

        bool rename_input_active = false;
        bool rename_input_hovered = false;
        bool status_badge_hovered = false;
        if (!double_clicked) {
            const bool tinted_inherited = node_visible_in_tree && display_info.is_inherited;
            if (!node_visible_in_tree) {
                ImGui::PushStyleColor(ImGuiCol_Text, ImGui::GetStyleColorVec4(ImGuiCol_TextDisabled));
            } else if (tinted_inherited) {
                ImGui::PushStyleColor(ImGuiCol_Text, ResolveInheritedNodeTextColor());
            }

            bool name_hovered = false;
            ::ImGuiWindow* window = ImGui::GetCurrentWindow();
            if (!window->SkipItems) {
                const ImVec2 text_pos(window->DC.CursorPos.x,
                                      window->DC.CursorPos.y + window->DC.CurrLineTextBaseOffset);
                const ImRect bb(text_pos,
                                ImVec2(text_pos.x + row_layout.name_width, text_pos.y + name_size.y));
                ImGui::ItemSize(ImVec2(row_layout.name_width, name_size.y), 0.0f);
                if (ImGui::ItemAdd(bb, 0) && row_layout.name_width > 0.0f && !name.empty()) {
                    if (row_layout.name_truncated) {
                        ImGui::RenderTextEllipsis(window->DrawList,
                                                  bb.Min,
                                                  bb.Max,
                                                  bb.Max.x,
                                                  name_begin,
                                                  name_end,
                                                  &name_size);
                    } else {
                        ImGui::RenderTextClippedEx(window->DrawList,
                                                   bb.Min,
                                                   ImVec2(bb.Max.x + 1.0f, bb.Max.y),
                                                   name_begin,
                                                   name_end,
                                                   &name_size,
                                                   ImVec2(0.0f, 0.0f));
                    }
                    const ImGuiHoveredFlags hover_flags =
                            (row_layout.name_truncated ? ImGuiHoveredFlags_DelayShort
                                                       : ImGuiHoveredFlags_DelayNormal) |
                            ImGuiHoveredFlags_NoSharedDelay;
                    name_hovered = ImGui::IsItemHovered(hover_flags);
                }
            }

            if (!node_visible_in_tree || tinted_inherited) {
                ImGui::PopStyleColor();
            }

            if (name_hovered) {
                ImGui::BeginTooltip();
                ImGui::TextUnformatted(name.c_str());
                ImGui::Separator();
                ImGui::Text("Type: %s", node->GetType().get_name().data());
                if (node->GetParent() != nullptr) {
                    ImGui::Text("Parent: %s", node->GetParent()->GetName().c_str());
                }
                if (!display_info.source_scene_path.empty()) {
                    const char* source_label = display_info.is_inherited
                            ? (display_info.is_instance_root ? "Nested Instance: %s" : "Inherited from: %s")
                            : "Source Scene: %s";
                    ImGui::Text(source_label, display_info.source_scene_path.c_str());
                }
                if (!display_info.relative_override_path.empty()) {
                    ImGui::Text("Override Path: %s", display_info.relative_override_path.c_str());
                }
                if (display_info.is_local_child) {
                    if (!display_info.enclosing_instance_name.empty()) {
                        ImGui::Text("Local Child (inside '%s')", display_info.enclosing_instance_name.c_str());
                    } else {
                        ImGui::TextUnformatted("Local Child");
                    }
                    ImGui::TextUnformatted(display_info.is_outermost_instance_root
                                                   ? "Local nested instance (owns its own overrides)"
                                                   : "Authored locally (edits apply directly to this node)");
                } else if (display_info.is_inherited) {
                    ImGui::TextUnformatted("Structure: Read-only (inherited from source scene)");
                }
                if (display_info.is_outermost_instance_root && display_info.subtree_override_count > 0) {
                    ImGui::Text("Overrides: %zu", display_info.subtree_override_count);
                } else if (display_info.direct_override_count > 0) {
                    ImGui::Text("Node Overrides: %zu", display_info.direct_override_count);
                }
                const std::size_t problem_count =
                        display_info.unresolved_override_count +
                        display_info.rejected_override_count +
                        display_info.unresolved_attachment_count;
                if (display_info.is_outermost_instance_root && problem_count > 0) {
                    ImGui::Text("Warnings: %zu (%zu unresolved, %zu rejected, %zu unresolved child)",
                                problem_count,
                                display_info.unresolved_override_count,
                                display_info.rejected_override_count,
                                display_info.unresolved_attachment_count);
                } else if (display_info.is_inherited && display_info.direct_rejected_override_count > 0) {
                    ImGui::Text("Warnings: %zu rejected override(s)",
                                display_info.direct_rejected_override_count);
                }
                if (has_script && python_script.IsValid() && !python_script->GetPath().empty()) {
                    ImGui::Text("Script: %s", python_script->GetPath().c_str());
                }
                ImGui::Spacing();
                ImGui::TextUnformatted(can_rename
                                               ? "Click to select. Double-click to rename and focus the 3D view."
                                               : "Click to select. Double-click to focus the 3D view.");
                ImGui::EndTooltip();
            }

            for (std::size_t i = 0; i < row_layout.visible_badge_indices.size(); ++i) {
                const auto& badge = row_badges[row_layout.visible_badge_indices[i]];
                DrawStatusBadge(badge, row_layout.visible_badge_xs[i]);
                if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayShort | ImGuiHoveredFlags_NoSharedDelay)) {
                    status_badge_hovered = true;
                    DrawStatusBadgeTooltip(badge);
                } else if (ImGui::IsItemHovered()) {
                    status_badge_hovered = true;
                }
            }
        } else {
            const float rename_width = std::max(1.0f, row_layout.content_max_x - name_start_x);
            const bool just_focused_rename = rename_focus_pending_;
            ImGui::SetNextItemWidth(rename_width);
            if (rename_focus_pending_) {
                ImGui::SetKeyboardFocusHere();
                rename_focus_pending_ = false;
            }
            const ImGuiInputTextFlags rename_flags =
                    ImGuiInputTextFlags_AutoSelectAll | ImGuiInputTextFlags_EnterReturnsTrue;
            const bool enter_pressed = ImGui::InputText("##Name", &rename_buffer_, rename_flags);
            rename_input_active = ImGui::IsItemActive();
            rename_input_hovered = ImGui::IsItemHovered();
            const bool escape_pressed = ImGui::IsKeyPressed(ImGuiKey_Escape);
            const bool deactivated_after_edit = ImGui::IsItemDeactivatedAfterEdit();
            const bool deactivated = ImGui::IsItemDeactivated();
            if (escape_pressed) {
                ClearInlineRename();
            } else if (enter_pressed || deactivated_after_edit) {
                if (!rename_buffer_.empty() && rename_buffer_ != name) {
                    if (auto* context = editor->GetEngineContext()) {
                        context->ExecuteSceneCommand(
                                std::make_unique<RenameNodeCommand>(node->GetInstanceId(), rename_buffer_));
                    }
                }
                ClearInlineRename();
            } else if (deactivated ||
                       (!just_focused_rename && !rename_input_active && !rename_input_hovered &&
                        ImGui::IsMouseClicked(ImGuiMouseButton_Left))) {
                ClearInlineRename();
            }
        }
        node_row_rect.Add(ImRect(ImGui::GetItemRectMin(), ImGui::GetItemRectMax()));
        if (!dropped_resource_on_row) {
            AcceptResourceDropOnNode(node);
        }

        auto place_right_action_slot = [&](float slot_x, const char* icon_glyph) {
            const float actual_w = ImGui::CalcTextSize(icon_glyph).x + style.FramePadding.x * 2.0f;
            const float centered_x = slot_x + std::max(0.0f, (icon_button_width - actual_w) * 0.5f);
            ImGui::SameLine(std::max(1.0f, centered_x));
        };

        if (show_script_btn && row_layout.script_button_x >= name_start_x + 2.0f) {
            place_right_action_slot(row_layout.script_button_x, ICON_MDI_LANGUAGE_PYTHON);
            ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0, 0, 0, 0));
            ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ImGui::GetStyleColorVec4(ImGuiCol_HeaderHovered));
            ImGui::PushStyleColor(ImGuiCol_ButtonActive, ImGui::GetStyleColorVec4(ImGuiCol_HeaderActive));
            if (ImGui::SmallButton(ICON_MDI_LANGUAGE_PYTHON "##OpenNodeScript")) {
                if (can_open_script) {
                    script_icon_clicked = true;
                    ClearInlineRename();
                    Editor::GetInstance()->OpenPythonScriptFromPath(python_script->GetPath());
                }
            }
            ImGui::PopStyleColor(3);
            if (ImGui::IsItemHovered()) {
                ImGui::BeginTooltip();
                ImGui::TextUnformatted(can_open_script ? "Open attached Python script"
                                                       : "Attached Python script has no resource path");
                if (can_open_script) {
                    ImGui::Separator();
                    ImGui::TextUnformatted(python_script->GetPath().c_str());
                }
                ImGui::EndTooltip();
            }
        }

        if (show_open_instance_btn && row_layout.open_instance_button_x >= name_start_x + 2.0f) {
            place_right_action_slot(row_layout.open_instance_button_x, ICON_MDI_OPEN_IN_NEW);

            if (!can_open_scene_instance) {
                ImGui::BeginDisabled();
            }
            ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0, 0, 0, 0));
            ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ImGui::GetStyleColorVec4(ImGuiCol_HeaderHovered));
            ImGui::PushStyleColor(ImGuiCol_ButtonActive, ImGui::GetStyleColorVec4(ImGuiCol_HeaderActive));
            const bool tinted_nested_open = can_open_scene_instance && display_info.is_inherited;
            if (tinted_nested_open) {
                ImGui::PushStyleColor(ImGuiCol_Text, ResolveInheritedNodeTextColor());
            }
            if (ImGui::SmallButton(ICON_MDI_OPEN_IN_NEW "##OpenSceneInstance")) {
                open_instance_clicked = true;
                ClearInlineRename();
                RequestOpenSceneInstance(scene_instance->GetPath());
            }
            if (tinted_nested_open) {
                ImGui::PopStyleColor();
            }
            ImGui::PopStyleColor(3);
            if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)) {
                ImGui::BeginTooltip();
                const char* open_label = can_open_scene_instance
                        ? (display_info.is_inherited
                                   ? "Open the source scene for this nested instance"
                                   : "Open the source scene for this instance")
                        : "Scene instance has no resource path";
                ImGui::TextUnformatted(open_label);
                if (can_open_scene_instance) {
                    ImGui::Separator();
                    ImGui::TextUnformatted(scene_instance->GetPath().c_str());
                }
                ImGui::EndTooltip();
            }
            if (!can_open_scene_instance) {
                ImGui::EndDisabled();
            }
        }

        if (show_visibility_btn && row_layout.visibility_button_x >= name_start_x + 2.0f) {
            const char* visibility_icon = ICON_MDI_EYE;
            if (!node_visible) {
                visibility_icon = ICON_MDI_EYE_OFF;
            } else if (!node_visible_in_tree) {
                visibility_icon = ICON_MDI_EYE_OUTLINE;
            }
            place_right_action_slot(row_layout.visibility_button_x, visibility_icon);

            ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0, 0, 0, 0));
            ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ImGui::GetStyleColorVec4(ImGuiCol_HeaderHovered));
            ImGui::PushStyleColor(ImGuiCol_ButtonActive, ImGui::GetStyleColorVec4(ImGuiCol_HeaderActive));
            if (!node_visible_in_tree && node_visible) {
                ImGui::PushStyleColor(ImGuiCol_Text, ImGui::GetStyleColorVec4(ImGuiCol_TextDisabled));
            }
            if (ImGui::SmallButton((std::string(visibility_icon) + "##ToggleNodeVisibility").c_str())) {
                visibility_icon_clicked = true;
                if (auto* context = editor->GetEngineContext()) {
                    context->ExecuteSceneCommand(std::make_unique<SetNodePropertyCommand>(
                            node->GetInstanceId(),
                            "visible",
                            Variant(!node_visible)));
                }
                ClearInlineRename();
            }
            if (!node_visible_in_tree && node_visible) {
                ImGui::PopStyleColor();
            }
            ImGui::PopStyleColor(3);

            if (ImGui::IsItemHovered()) {
                if (!node_visible) {
                    ImGui::SetTooltip("Show this Node3D and its visible children");
                } else if (!node_visible_in_tree) {
                    ImGui::SetTooltip("Visible locally, but hidden by a parent Node3D");
                } else {
                    ImGui::SetTooltip("Hide this Node3D and its children in the scene tree");
                }
            }
        }

        last_row_rects_[node->GetInstanceId()] = {
                node_row_rect.Min.x,
                node_row_rect.Min.y,
                node_row_rect.Max.x,
                node_row_rect.Max.y};

        if (pending_reveal_node_ == node && tree_window != nullptr) {
            if (node_row_rect.Min.y < tree_window->InnerRect.Min.y ||
                node_row_rect.Max.y > tree_window->InnerRect.Max.y) {
                ImGui::SetScrollHereY(0.5f);
            }
            const float arrow_content_x =
                    (node_row_rect.Min.x - tree_window->Pos.x) + tree_window->Scroll.x;
            const float visible_width = std::max(
                    1.0f,
                    tree_window->InnerRect.GetWidth() - style.WindowPadding.x * 2.0f);
            const float reveal_right_x = full_row_extent_x;
            float target_scroll_x = 0.0f;
            if (ComputeRevealScrollTargetX(arrow_content_x,
                                           reveal_right_x,
                                           tree_window->Scroll.x,
                                           visible_width,
                                           style.WindowPadding.x + style.IndentSpacing * 0.5f,
                                           &target_scroll_x)) {
                const float local_target_x =
                        (target_scroll_x - tree_window->Scroll.x) +
                        tree_window->DecoOuterSizeX1 + tree_window->DecoInnerSizeX1;
                ImGui::SetScrollFromPosX(local_target_x, 0.0f);
            }
        }

        const bool node_row_hovered =
                ImGui::IsMouseHoveringRect(node_row_rect.Min, node_row_rect.Max, false) &&
                ImGui::IsWindowHovered(ImGuiHoveredFlags_AllowWhenBlockedByActiveItem) &&
                (ImGui::GetActiveID() == 0 || ImGui::GetActiveID() == row_tree_id);
        if (node_row_hovered && !rename_input_hovered && !rename_input_active &&
            ImGui::IsMouseReleased(ImGuiMouseButton_Right)) {
            if (editor->IsSelected(node)) {
                auto current_nodes = editor->GetSelectedNodes();
                editor->SetSelectedNodes(current_nodes, node);
            } else {
                editor->SetSelected(node);
                selection_anchor_id_ = node->GetInstanceId();
            }
            pending_plain_release_id_ = ObjectID{};
            ImGui::OpenPopup("NodeContext");
        }

        if(ImGui::BeginPopup("NodeContext")) {
            node_context_popup_open_ = true;
            const bool disable_add_child = !can_add_child;
            if (disable_add_child) {
                ImGui::BeginDisabled();
            }
            if (ImGui::MenuItem("Add Child")) {
                RequestOpenAddChildDialog(node);
            }
            if (disable_add_child) {
                ImGui::EndDisabled();
            }
            if (!can_rename) {
                ImGui::BeginDisabled();
            }
            if (ImGui::MenuItem("Rename")) {
                BeginInlineRename(node);
            }
            if (!can_rename) {
                ImGui::EndDisabled();
            }
            if (!can_open_scene_instance) {
                ImGui::BeginDisabled();
            }
            if (ImGui::MenuItem(ICON_MDI_OPEN_IN_NEW " Open Scene Instance")) {
                RequestOpenSceneInstance(scene_instance->GetPath());
            }
            if (!can_open_scene_instance) {
                ImGui::EndDisabled();
            }
            if (!can_open_scene_instance) {
                ImGui::BeginDisabled();
            }
            if (ImGui::MenuItem(ICON_MDI_FILE_FIND " Find Scene References...")) {
                editor->RequestShowSceneReferences(scene_instance->GetPath());
            }
            if (!can_open_scene_instance) {
                ImGui::EndDisabled();
            }
            const bool can_replace_scene_instance =
                    !read_only &&
                    display_info.is_outermost_instance_root &&
                    node != edited_scene_root &&
                    node->GetParent() != nullptr &&
                    node->GetParent()->CanEditChildren(node);
            if (!can_replace_scene_instance) {
                ImGui::BeginDisabled();
            }
            if (ImGui::MenuItem(ICON_MDI_SWAP_HORIZONTAL " Replace Scene Instance...")) {
                RequestOpenReplaceInstanceDialog(node);
            }
            if (!can_replace_scene_instance) {
                ImGui::EndDisabled();
            }
            const bool can_save_branch_as_scene =
                    !read_only &&
                    node != edited_scene_root &&
                    node->GetParent() != nullptr &&
                    !display_info.is_inherited;
            if (!can_save_branch_as_scene) {
                ImGui::BeginDisabled();
            }
            if (ImGui::MenuItem(ICON_MDI_CONTENT_SAVE_MOVE " Save Branch as Scene...")) {
                RequestOpenSaveBranchDialog(node);
            }
            if (!can_save_branch_as_scene) {
                ImGui::EndDisabled();
            }
            if (read_only) {
                ImGui::BeginDisabled();
            }
            if (ImGui::MenuItem(ICON_MDI_FINGERPRINT " Assign Missing Stable IDs")) {
                editor->AssignMissingStableIds(node);
            }
            if (read_only) {
                ImGui::EndDisabled();
            }
            const std::size_t revertible_override_count =
                    display_info.subtree_override_count + display_info.rejected_override_count;
            const bool can_revert_all_overrides =
                    !read_only &&
                    display_info.is_outermost_instance_root &&
                    revertible_override_count > 0;
            if (!can_revert_all_overrides) {
                ImGui::BeginDisabled();
            }
            const std::string revert_all_label = revertible_override_count > 0
                    ? fmt::format("{} Revert All Overrides ({})",
                                  ICON_MDI_BACKUP_RESTORE,
                                  revertible_override_count)
                    : std::string(ICON_MDI_BACKUP_RESTORE " Revert All Overrides");
            if (ImGui::MenuItem(revert_all_label.c_str())) {
                EditorInspector::RevertAllInstanceOverrides(node, editor->GetEngineContext());
            }
            if (!can_revert_all_overrides) {
                ImGui::EndDisabled();
            }
            const bool can_flatten_scene_instance =
                    CanFlattenSceneInstance(node, edited_scene_root, read_only);
            if (!can_flatten_scene_instance) {
                ImGui::BeginDisabled();
            }
            if (ImGui::MenuItem(ICON_MDI_LINK_OFF " Flatten Scene Instance")) {
                pending_flatten_node_id_ = node->GetInstanceId();
            }
            if (!can_flatten_scene_instance) {
                ImGui::EndDisabled();
            }
            if (!can_open_script) {
                ImGui::BeginDisabled();
            }
            if (ImGui::MenuItem(ICON_MDI_LANGUAGE_PYTHON " Open Script")) {
                RequestOpenScript(python_script->GetPath());
            }
            if (!can_open_script) {
                ImGui::EndDisabled();
            }
            if (has_script || read_only) {
                ImGui::BeginDisabled();
            }
            if (ImGui::MenuItem(ICON_MDI_LANGUAGE_PYTHON " Attach Script")) {
                AttachScript(node);
            }
            if (has_script || read_only) {
                ImGui::EndDisabled();
            }
            if (!has_script || read_only) {
                ImGui::BeginDisabled();
            }
            if (ImGui::MenuItem(ICON_MDI_CLOSE " Detach Script")) {
                DetachScript(node);
            }
            if (!has_script || read_only) {
                ImGui::EndDisabled();
            }
            if (!can_delete) {
                ImGui::BeginDisabled();
            }
            const char* delete_label = is_scene_instance
                                       ? ICON_MDI_DELETE " Remove Scene Instance"
                                       : ICON_MDI_DELETE " Delete Node";
            if (ImGui::MenuItem(delete_label)) {
                delete_node = can_delete;
            }
            if (!can_delete) {
                ImGui::EndDisabled();
            }
            ImGui::EndPopup();
        }

        if (!script_icon_clicked && !open_instance_clicked && !visibility_icon_clicked &&
            !toggled_open && !delete_node && !rename_input_hovered && !rename_input_active) {
            const ImGuiIO& io = ImGui::GetIO();
            const bool toggle_mod = io.KeyCtrl || io.KeySuper;
            const bool range_mod = io.KeyShift;
            if (node_row_hovered && ImGui::IsMouseClicked(ImGuiMouseButton_Left)) {
                if (toggle_mod) {
                    editor->ToggleSelection(node);
                    selection_anchor_id_ = node->GetInstanceId();
                    pending_plain_release_id_ = ObjectID{};
                } else if (range_mod) {
                    const auto& row_order = prev_visible_row_ids_.empty() ? visible_row_ids_ : prev_visible_row_ids_;
                    ObjectID anchor_id = selection_anchor_id_;
                    if (anchor_id.IsNull()) {
                        if (Node* cur = editor->GetSelected()) {
                            anchor_id = cur->GetInstanceId();
                        }
                    }
                    const auto it_anchor = std::find(row_order.begin(), row_order.end(), anchor_id);
                    const auto it_target = std::find(row_order.begin(), row_order.end(), node->GetInstanceId());
                    if (it_anchor != row_order.end() && it_target != row_order.end()) {
                        const auto first = std::min(it_anchor, it_target);
                        const auto last = std::max(it_anchor, it_target);
                        std::vector<Node*> range_nodes;
                        for (auto it = first; it <= last; ++it) {
                            if (auto* n = Object::PointerCastTo<Node>(ObjectDB::GetInstance(*it));
                                n != nullptr && !n->IsDeletedInUndo()) {
                                range_nodes.push_back(n);
                            }
                        }
                        editor->SetSelectedNodes(range_nodes, node);
                    } else {
                        editor->SetSelected(node);
                        selection_anchor_id_ = node->GetInstanceId();
                    }
                    pending_plain_release_id_ = ObjectID{};
                } else if (!editor->IsSelected(node) || editor->GetSelectionCount() <= 1) {
                    editor->SetSelected(node);
                    selection_anchor_id_ = node->GetInstanceId();
                    pending_plain_release_id_ = ObjectID{};
                } else {
                    pending_plain_release_id_ = node->GetInstanceId();
                }
            } else if (node_row_hovered &&
                       ImGui::IsMouseReleased(ImGuiMouseButton_Left) &&
                       pending_plain_release_id_ == node->GetInstanceId()) {
                const ImVec2 click_delta{
                        io.MousePos.x - io.MouseClickedPos[ImGuiMouseButton_Left].x,
                        io.MousePos.y - io.MouseClickedPos[ImGuiMouseButton_Left].y};
                const float release_dist_sqr =
                        click_delta.x * click_delta.x + click_delta.y * click_delta.y;
                const float drag_threshold_sqr =
                        io.MouseDragThreshold * io.MouseDragThreshold;
                const bool was_drag =
                        io.MouseDragMaxDistanceSqr[ImGuiMouseButton_Left] >= drag_threshold_sqr ||
                        release_dist_sqr >= drag_threshold_sqr ||
                        ImGui::IsDragDropActive();
                if (!was_drag && !toggle_mod && !range_mod) {
                    editor->SetSelected(node);
                    selection_anchor_id_ = node->GetInstanceId();
                }
                pending_plain_release_id_ = ObjectID{};
            } else if (double_clicked_id_ == node->GetInstanceId() && ImGui::IsMouseClicked(ImGuiMouseButton_Left) && !node_row_hovered) {
                ClearInlineRename();
            }
        }

        if (!script_icon_clicked && !open_instance_clicked && !visibility_icon_clicked &&
            !toggled_open && !status_badge_hovered && !rename_input_hovered && !rename_input_active &&
            ImGui::IsMouseDoubleClicked(ImGuiMouseButton_Left) && node_row_hovered) {
            if (can_rename) {
                BeginInlineRename(node);
            } else {
                ClearInlineRename();
                editor->FocusSceneViewerPanel();
            }
            if (auto* node_3d = Object::PointerCastTo<Node3D>(node)) {
                Node3DEditor::GetInstance()->FocusNode(node_3d);
            }
        }

        if(delete_node) {
            DeleteNode(node);
            if(node_open && !suppress_tree_push)
                ImGui::TreePop();

            ImGui::PopID();
            return true;
        }

        if(!node_open || suppress_tree_push) {
            ImGui::PopID();
            return false;
        }

        const ImColor TreeLineColor = ImColor(128, 128, 128, 128);
        const float SmallOffsetX    = 6.0f * ImGui::GetWindowDpiScale();
        ImDrawList* drawList        = ImGui::GetWindowDrawList();

        ImVec2 verticalLineStart = ImGui::GetCursorScreenPos();
        verticalLineStart.x += SmallOffsetX; // to nicely line up with the arrow symbol
        ImVec2 verticalLineEnd = verticalLineStart;

        for (int i = 0; i < static_cast<int>(node->GetChildCount()); i++) {
            auto* child = node->GetChild(i);
            float HorizontalTreeLineSize = 16.0f * ImGui::GetWindowDpiScale(); // chosen arbitrarily
            auto currentPos              = ImGui::GetCursorScreenPos();
            ImGui::Indent(10.0f);

            const bool child_deleted = DrawNode(child);
            ImGui::Unindent(10.0f);
            if (child_deleted) {
                i--;
            }

            const ImRect childRect = ImRect(currentPos, currentPos + ImVec2(0.0f, ImGui::GetFontSize() + ImGui::GetStyle().FramePadding.y));

            const float midpoint = (childRect.Min.y + childRect.Max.y) * 0.5f;
            drawList->AddLine(ImVec2(verticalLineStart.x, midpoint), ImVec2(verticalLineStart.x + HorizontalTreeLineSize, midpoint), TreeLineColor);
            verticalLineEnd.y = midpoint;
        }

        drawList->AddLine(verticalLineStart, verticalLineEnd, TreeLineColor);

        ImGui::TreePop();
        ImGui::PopID();
    }

    return false;
}

void SceneEditorPanel::RequestOpenSceneInstance(const std::string& path) {
    pending_open_scene_instance_path_ = path;
}

void SceneEditorPanel::RequestOpenScript(const std::string& path) {
    pending_open_script_path_ = path;
}

void SceneEditorPanel::FlushPendingSceneInstanceOpen() {
    if (pending_open_scene_instance_path_.empty()) {
        return;
    }

    std::string path = std::move(pending_open_scene_instance_path_);
    pending_open_scene_instance_path_.clear();
    ClearInlineRename();
    add_child_parent_id_ = ObjectID{};
    attach_script_node_id_ = ObjectID{};
    Editor::GetInstance()->RequestOpenSceneFromPath(path);
}

void SceneEditorPanel::FlushPendingScriptOpen() {
    if (pending_open_script_path_.empty()) {
        return;
    }

    std::string path = std::move(pending_open_script_path_);
    pending_open_script_path_.clear();
    ClearInlineRename();
    add_child_parent_id_ = ObjectID{};
    attach_script_node_id_ = ObjectID{};
    Editor::GetInstance()->OpenPythonScriptFromPath(path);
}

void SceneEditorPanel::BeginInlineRename(const Node* node) {
    if (node == nullptr) {
        ClearInlineRename();
        return;
    }
    double_clicked_id_ = node->GetInstanceId();
    rename_buffer_ = node->GetName();
    rename_focus_pending_ = true;
}

void SceneEditorPanel::ClearInlineRename() {
    double_clicked_id_ = ObjectID{};
    rename_buffer_.clear();
    rename_focus_pending_ = false;
}

void SceneEditorPanel::ClearTransientNodeReferences() {
    ClearInlineRename();
    pending_drop_action_ = {};
    pending_flatten_node_id_ = ObjectID{};
    confirm_flatten_node_id_ = ObjectID{};
    confirm_flatten_preview_ = {};
    open_flatten_confirm_dialog_ = false;
    replace_instance_node_id_ = ObjectID{};
    open_replace_instance_dialog_ = false;
    replace_instance_search_.clear();
    replace_instance_candidates_.clear();
    replace_instance_selected_path_.clear();
    save_branch_node_id_ = ObjectID{};
    open_save_branch_dialog_ = false;
    save_branch_target_path_.clear();
    save_branch_options_ = {};
    current_ = nullptr;
    add_child_parent_id_ = ObjectID{};
    open_add_child_dialog_ = false;
    attach_script_node_id_ = ObjectID{};
    open_attach_script_dialog_ = false;
    last_revealed_selected_id_ = ObjectID{};
    pending_reveal_node_ = nullptr;
    selection_anchor_id_ = ObjectID{};
    last_tree_content_right_x_ = 0.0f;
    pending_plain_release_id_ = ObjectID{};
    prev_visible_row_ids_.clear();
    visible_row_ids_.clear();
    last_row_rects_.clear();
    last_row_layouts_.clear();
    active_filter_plan_ = {};
    active_filter_direct_match_ids_.clear();
    active_filter_visible_ids_.clear();
    node_context_popup_open_ = false;
}

bool SceneEditorPanel::HasTransientNodeReferences() const {
    return double_clicked_id_.IsValid() ||
           pending_drop_action_.kind != PendingDropAction::Kind::None ||
           pending_drop_action_.target_node_id.IsValid() ||
           pending_drop_action_.source_node_id.IsValid() ||
           pending_flatten_node_id_.IsValid() ||
           confirm_flatten_node_id_.IsValid() ||
           replace_instance_node_id_.IsValid() ||
           save_branch_node_id_.IsValid() ||
           current_ != nullptr ||
           add_child_parent_id_.IsValid() ||
           attach_script_node_id_.IsValid() ||
           last_revealed_selected_id_.IsValid() ||
           pending_reveal_node_ != nullptr ||
           selection_anchor_id_.IsValid() ||
           pending_plain_release_id_.IsValid() ||
           !prev_visible_row_ids_.empty() ||
           !visible_row_ids_.empty() ||
           !last_row_rects_.empty() ||
           !last_row_layouts_.empty();
}

void SceneEditorPanel::FlushPendingDropAction() {
    if (pending_drop_action_.kind == PendingDropAction::Kind::None) {
        return;
    }

    PendingDropAction action = std::move(pending_drop_action_);
    pending_drop_action_ = {};

    auto* editor = Editor::GetInstance();
    if (editor->IsSceneTreeReadOnly()) {
        return;
    }

    Node* edited_root = editor->GetEditedSceneRoot();
    Node* target = ResolveLiveEditedSceneNode(action.target_node_id, edited_root);

    switch (action.kind) {
        case PendingDropAction::Kind::AttachScript: {
            if (target != nullptr) {
                if (AttachScript(target, action.resource_path)) {
                    LOG_INFO("Attached Python script from Resources drop: {} -> {}",
                             action.resource_path,
                             target->GetName());
                } else {
                    LOG_ERROR("Failed to attach Python script from Resources drop: {} -> {}",
                              action.resource_path,
                              target->GetName());
                }
            }
            break;
        }
        case PendingDropAction::Kind::AddSceneInstance: {
            if (target != nullptr && CanAddChildToNode(target, edited_root, false)) {
                if (editor->AddSceneToEditedScene(action.resource_path, target)) {
                    LOG_INFO("Added scene from Resources drop: {} -> {}",
                             action.resource_path,
                             target->GetName());
                } else {
                    LOG_ERROR("Failed to add scene from Resources drop: {} -> {}",
                              action.resource_path,
                              target->GetName());
                }
            }
            break;
        }
        case PendingDropAction::Kind::ReplaceSceneInstance: {
            if (target != nullptr) {
                editor->RequestReplaceSceneInstance(target, action.resource_path);
            }
            break;
        }
        case PendingDropAction::Kind::AddMeshInstance: {
            if (target != nullptr && CanAddChildToNode(target, edited_root, false)) {
                editor->AddMeshToEditedSceneAtTransform(
                        action.resource_path, target, Affine3::Identity(), false);
            }
            break;
        }
        case PendingDropAction::Kind::ApplyMaterial: {
            if (target != nullptr) {
                editor->ApplyMaterialToNode(target, action.resource_path);
            }
            break;
        }
        case PendingDropAction::Kind::ImportRobotModel: {
            if (target != nullptr && CanAddChildToNode(target, edited_root, false)) {
                editor->ImportRobotModelToEditedSceneAtTransform(
                        action.resource_path, target, Affine3::Identity(), false);
            }
            break;
        }
        case PendingDropAction::Kind::ReparentNode: {
            Node* source = ResolveLiveEditedSceneNode(action.source_node_id, edited_root);
            if (CanReparentNode(source, target, edited_root, false)) {
                if (auto* context = editor->GetEngineContext()) {
                    if (context->ExecuteSceneCommand(std::make_unique<ReparentNodeCommand>(
                                source->GetInstanceId(), target->GetInstanceId()))) {
                        editor->SetSelected(source);
                    }
                }
            }
            break;
        }
        case PendingDropAction::Kind::None:
            break;
    }
}

void SceneEditorPanel::FlushPendingFlattenAction() {
    if (pending_flatten_node_id_.IsNull()) {
        return;
    }

    const ObjectID target_id = pending_flatten_node_id_;
    pending_flatten_node_id_ = ObjectID{};

    auto* editor = Editor::GetInstanceOrNull();
    if (editor == nullptr || editor->IsSceneTreeReadOnly()) {
        return;
    }

    Node* edited_root = editor->GetEditedSceneRoot();
    Node* target = ResolveLiveEditedSceneNode(target_id, edited_root);
    if (!CanFlattenSceneInstance(target, edited_root, false)) {
        return;
    }

    const FlattenSceneInstancePreview preview = Node::InspectFlattenSceneInstance(target);
    if (!preview.HasDiscardedWarnings()) {
        FlattenSceneInstance(target);
        return;
    }

    confirm_flatten_node_id_ = target->GetInstanceId();
    confirm_flatten_preview_ = preview;
    open_flatten_confirm_dialog_ = true;
}

void SceneEditorPanel::DrawFlattenConfirmDialog() {
    if (open_flatten_confirm_dialog_) {
        ImGui::OpenPopup("Flatten Scene Instance");
        open_flatten_confirm_dialog_ = false;
    }

    if (!ImGui::BeginPopupModal("Flatten Scene Instance",
                                nullptr,
                                ImGuiWindowFlags_AlwaysAutoResize | ImGuiWindowFlags_NoSavedSettings)) {
        return;
    }

    auto* editor = Editor::GetInstanceOrNull();
    Node* edited_root = editor != nullptr ? editor->GetEditedSceneRoot() : nullptr;
    const bool read_only = editor == nullptr || editor->IsSceneTreeReadOnly();
    Node* target = ResolveLiveEditedSceneNode(confirm_flatten_node_id_, edited_root);
    if (!CanFlattenSceneInstance(target, edited_root, read_only)) {
        confirm_flatten_node_id_ = ObjectID{};
        ImGui::CloseCurrentPopup();
        ImGui::EndPopup();
        return;
    }

    const std::string source_path =
            target->GetSceneInstance().IsValid() ? target->GetSceneInstance()->GetPath() : std::string();
    ImGui::PushTextWrapPos(ImGui::GetFontSize() * 36.0f);
    ImGui::Text("Flatten scene instance '%s'%s?",
                target->GetName().c_str(),
                source_path.empty() ? "" : fmt::format(" ({})", source_path).c_str());
    ImGui::Spacing();
    ImGui::TextUnformatted("Flattening disconnects this instance from its source asset and will discard:");
    if (confirm_flatten_preview_.discarded_unresolved_overrides > 0) {
        ImGui::BulletText("%zu unresolved override(s)", confirm_flatten_preview_.discarded_unresolved_overrides);
    }
    if (confirm_flatten_preview_.discarded_rejected_overrides > 0) {
        ImGui::BulletText("%zu rejected override(s)", confirm_flatten_preview_.discarded_rejected_overrides);
    }
    if (confirm_flatten_preview_.discarded_unresolved_attachments > 0) {
        ImGui::BulletText("%zu unresolved local attachment(s)",
                          confirm_flatten_preview_.discarded_unresolved_attachments);
    }
    if (confirm_flatten_preview_.flattened_nested_instance_count > 0) {
        ImGui::Spacing();
        ImGui::TextDisabled("%zu inherited nested instance(s) inside this asset will also be flattened.",
                            confirm_flatten_preview_.flattened_nested_instance_count);
    }
    if (confirm_flatten_preview_.preserved_local_instance_count > 0) {
        ImGui::TextDisabled("%zu locally mounted nested instance(s) will remain linked.",
                            confirm_flatten_preview_.preserved_local_instance_count);
    }
    ImGui::Spacing();
    ImGui::TextDisabled("This action can be undone with Ctrl+Z.");
    ImGui::PopTextWrapPos();
    ImGui::Separator();

    if (ImGui::Button("Flatten")) {
        FlattenSceneInstance(target);
        confirm_flatten_node_id_ = ObjectID{};
        ImGui::CloseCurrentPopup();
    }
    ImGui::SameLine();
    if (ImGui::Button("Cancel")) {
        confirm_flatten_node_id_ = ObjectID{};
        ImGui::CloseCurrentPopup();
    }
    ImGui::EndPopup();
}

void SceneEditorPanel::RequestOpenReplaceInstanceDialog(Node* node) {
    if (node == nullptr || Editor::GetInstance()->IsSceneTreeReadOnly()) {
        return;
    }
    replace_instance_node_id_ = node->GetInstanceId();
    replace_instance_search_.clear();
    replace_instance_candidates_ = SceneAuthoring::FindProjectSceneFiles();
    replace_instance_selected_path_ =
            node->GetSceneInstance().IsValid() ? node->GetSceneInstance()->GetPath() : std::string();
    open_replace_instance_dialog_ = true;
}

void SceneEditorPanel::DrawReplaceInstanceDialog() {
    if (open_replace_instance_dialog_) {
        ImGui::OpenPopup("Replace Scene Instance");
        open_replace_instance_dialog_ = false;
    }

    const ImGuiViewport* viewport = ImGui::GetMainViewport();
    ImGui::SetNextWindowPos(viewport->GetCenter(), ImGuiCond_Appearing, {0.5f, 0.5f});
    ImGui::SetNextWindowSize({680.0f, 480.0f}, ImGuiCond_Appearing);

    if (!ImGui::BeginPopupModal("Replace Scene Instance",
                                nullptr,
                                ImGuiWindowFlags_NoCollapse | ImGuiWindowFlags_NoSavedSettings)) {
        return;
    }

    auto* editor = Editor::GetInstanceOrNull();
    Node* edited_root = editor != nullptr ? editor->GetEditedSceneRoot() : nullptr;
    const bool read_only = editor == nullptr || editor->IsSceneTreeReadOnly();
    Node* target = ResolveLiveEditedSceneNode(replace_instance_node_id_, edited_root);
    if (target == nullptr || read_only || !target->GetSceneInstance().IsValid()) {
        replace_instance_node_id_ = ObjectID{};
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
    ImGui::InputTextWithHint("##ReplaceSceneFilter", "Filter project .jscn assets...", &replace_instance_search_);
    ImGui::SameLine();
    if (ImGui::Button(ICON_MDI_REFRESH " Refresh")) {
        replace_instance_candidates_ = SceneAuthoring::FindProjectSceneFiles();
    }

    const float footer_height = 108.0f;
    ImGui::BeginChild("ReplaceSceneList", {0.0f, -footer_height}, true);
    bool showed_any = false;
    for (const std::string& candidate : replace_instance_candidates_) {
        if (!ContainsCaseInsensitive(candidate, replace_instance_search_)) {
            continue;
        }
        showed_any = true;
        const bool selected = (candidate == replace_instance_selected_path_);
        const bool is_current = (candidate == current_path);
        const std::string label = is_current
                ? (std::string(ICON_MDI_CUBE_OUTLINE "  ") + candidate + "  (current)")
                : (std::string(ICON_MDI_CUBE_OUTLINE "  ") + candidate);
        if (ImGui::Selectable(label.c_str(), selected)) {
            replace_instance_selected_path_ = candidate;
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
    const bool has_selection = !replace_instance_selected_path_.empty();
    if (has_selection) {
        preview = SceneAuthoring::InspectReplaceSceneInstance(
                target, replace_instance_selected_path_, edited_root, owner_path, read_only);
    }

    ImGui::BeginChild("ReplaceScenePreview", {0.0f, 58.0f}, true);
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

    const bool can_apply = has_selection && preview.valid && replace_instance_selected_path_ != current_path;
    const char* apply_label = (can_apply && preview.HasPotentialDataLoss())
            ? (ICON_MDI_SWAP_HORIZONTAL " Replace...")
            : (ICON_MDI_SWAP_HORIZONTAL " Replace");
    if (!can_apply) {
        ImGui::BeginDisabled();
    }
    if (ImGui::Button(apply_label, {140.0f, 0.0f})) {
        if (editor->RequestReplaceSceneInstance(target, replace_instance_selected_path_)) {
            replace_instance_node_id_ = ObjectID{};
            ImGui::CloseCurrentPopup();
        }
    }
    if (!can_apply) {
        ImGui::EndDisabled();
    }
    ImGui::SameLine();
    if (ImGui::Button("Cancel", {100.0f, 0.0f})) {
        replace_instance_node_id_ = ObjectID{};
        ImGui::CloseCurrentPopup();
    }
    ImGui::EndPopup();
}

void SceneEditorPanel::RequestOpenSaveBranchDialog(Node* node) {
    if (node == nullptr || Editor::GetInstance()->IsSceneTreeReadOnly()) {
        return;
    }
    save_branch_node_id_ = node->GetInstanceId();
    std::string slug = SanitizeScriptBaseName(node->GetName());
    if (slug.empty()) {
        slug = "branch";
    }
    save_branch_target_path_ = "res://" + slug + ".jscn";
    save_branch_options_ = SaveBranchAsSceneOptions{};
    open_save_branch_dialog_ = true;
}

void SceneEditorPanel::DrawSaveBranchDialog() {
    if (open_save_branch_dialog_) {
        ImGui::OpenPopup("Save Branch as Scene");
        open_save_branch_dialog_ = false;
    }

    const ImGuiViewport* viewport = ImGui::GetMainViewport();
    ImGui::SetNextWindowPos(viewport->GetCenter(), ImGuiCond_Appearing, {0.5f, 0.5f});
    ImGui::SetNextWindowSize({640.0f, 410.0f}, ImGuiCond_Appearing);

    if (!ImGui::BeginPopupModal("Save Branch as Scene",
                                nullptr,
                                ImGuiWindowFlags_NoCollapse | ImGuiWindowFlags_NoSavedSettings)) {
        return;
    }

    auto* editor = Editor::GetInstanceOrNull();
    Node* edited_root = editor != nullptr ? editor->GetEditedSceneRoot() : nullptr;
    const bool read_only = editor == nullptr || editor->IsSceneTreeReadOnly();
    Node* target = ResolveLiveEditedSceneNode(save_branch_node_id_, edited_root);
    if (target == nullptr || read_only || target == edited_root) {
        save_branch_node_id_ = ObjectID{};
        ImGui::CloseCurrentPopup();
        ImGui::EndPopup();
        return;
    }

    const std::string target_type_name(target->GetClassStringName());
    ImGui::Text("Branch Root: %s (%s)", target->GetName().c_str(), target_type_name.c_str());
    ImGui::Separator();

    ImGui::TextUnformatted("Target Scene Path:");
    ImGui::SetNextItemWidth(-1.0f);
    if (ImGui::IsWindowAppearing()) {
        ImGui::SetKeyboardFocusHere();
    }
    ImGui::InputText("##SaveBranchTargetPath", &save_branch_target_path_);

    ImGui::Spacing();
    ImGui::Checkbox("Normalize root transform to origin (keep pose on instance)",
                    &save_branch_options_.normalize_root_transform);
    ImGui::Checkbox("Replace branch with linked scene instance (Undoable)",
                    &save_branch_options_.replace_with_instance);
    if (!save_branch_options_.replace_with_instance) {
        ImGui::BeginDisabled();
    }
    ImGui::Checkbox("Preserve existing resolved stable identities on this instance",
                    &save_branch_options_.preserve_existing_identities);
    if (!save_branch_options_.replace_with_instance) {
        ImGui::EndDisabled();
    }

    const std::string owner_path =
            (editor->GetEngineContext() != nullptr && !editor->GetEngineContext()->GetSceneSourcePath().empty())
                    ? editor->GetEngineContext()->GetSceneSourcePath()
                    : editor->GetCurrentScenePath();
    const SaveBranchAsScenePreview preview = SceneAuthoring::InspectSaveBranchAsScene(
            target, save_branch_target_path_, edited_root, owner_path, read_only, save_branch_options_);

    if (preview.target_file_exists) {
        ImGui::Checkbox("Overwrite existing .jscn file", &save_branch_options_.allow_overwrite);
    } else {
        save_branch_options_.allow_overwrite = false;
    }

    ImGui::Spacing();
    ImGui::BeginChild("SaveBranchPreflightBox", {0.0f, 128.0f}, true);
    if (!preview.valid) {
        ImGui::TextColored({0.96f, 0.36f, 0.36f, 1.0f},
                           "%s %s",
                           ICON_MDI_ALERT_CIRCLE,
                           preview.reason.c_str());
        for (const SaveBranchReferenceIssue& issue : preview.blocking_external_references) {
            ImGui::TextWrapped("  - %s", issue.message.c_str());
        }
    } else {
        ImGui::TextColored({0.35f, 0.92f, 0.58f, 1.0f},
                           "%s Ready: %zu node(s) -> %s",
                           ICON_MDI_CHECK_CIRCLE,
                           preview.node_count,
                           preview.normalized_target_path.c_str());
        if (preview.is_mounted_robot_under_joint) {
            ImGui::TextDisabled("Mounted Robot3D under Joint3D '%s' (mount link validated).",
                                preview.mount_joint_name.c_str());
        }
        if (save_branch_options_.replace_with_instance && preview.will_preserve_identity_override_count > 0) {
            ImGui::TextDisabled("Preserving %zu authored descendant stable_id(s) via instance overrides.",
                                preview.will_preserve_identity_override_count);
        }
    }
    for (const std::string& warn : preview.warnings) {
        ImGui::TextColored({0.96f, 0.74f, 0.26f, 1.0f}, "%s %s", ICON_MDI_ALERT, warn.c_str());
    }
    ImGui::EndChild();

    const bool can_save = preview.valid;
    if (!can_save) {
        ImGui::BeginDisabled();
    }
    if (ImGui::Button(ICON_MDI_CONTENT_SAVE_MOVE " Save Branch", {150.0f, 0.0f})) {
        if (editor->SaveBranchAsScene(target, save_branch_target_path_, save_branch_options_)) {
            save_branch_node_id_ = ObjectID{};
            ImGui::CloseCurrentPopup();
        }
    }
    if (!can_save) {
        ImGui::EndDisabled();
    }
    ImGui::SameLine();
    if (ImGui::Button("Cancel", {100.0f, 0.0f})) {
        save_branch_node_id_ = ObjectID{};
        ImGui::CloseCurrentPopup();
    }
    ImGui::EndPopup();
}

void SceneEditorPanel::OnImGuiContent()
{
    FlushPendingScriptOpen();
    auto flags        = ImGuiWindowFlags_NoCollapse;
    current_ = nullptr;

    auto* input = Input::GetInstanceOrNull();
    select_up_ = input != nullptr && input->GetKeyPressed(KeyCode::Up);
    select_down_ = input != nullptr && input->GetKeyPressed(KeyCode::Down);

    auto* editor = Editor::GetInstance();
    auto* scene_root = editor->GetSceneTreeRoot();
    if(!scene_root) {
        return;
    }
    const bool read_only = editor->IsSceneTreeReadOnly();

    ImGui::PushStyleColor(ImGuiCol_MenuBarBg, ImGui::GetStyleColorVec4(ImGuiCol_TabActive));

    if (read_only) {
        ImGui::BeginDisabled();
    }
    if(ImGui::Button(ICON_MDI_PLUS)) {
        RequestOpenAddChildDialog(GetAddChildTarget(scene_root));
    }
    if (read_only) {
        ImGui::EndDisabled();
        DrawHoverTooltip("Runtime Scene is read-only while Play Mode is active");
    }

    ImGui::SameLine();
    Node* selected = editor->GetSelected();
    const bool can_delete_selected = CanDeleteNode(selected);
    if (!can_delete_selected) {
        ImGui::BeginDisabled();
    }
    if (ImGui::Button(ICON_MDI_DELETE)) {
        DeleteNode(selected);
    }
    if (!can_delete_selected) {
        ImGui::EndDisabled();
    }

    const float ui_scale = editor->GetEffectiveUIScale();
    const float search_min_w =
            ImGui::CalcTextSize(ICON_MDI_MAGNIFY).x + ImGui::GetStyle().ItemSpacing.x + 84.0f * ui_scale;
    const float row_after_delete_w =
            (ImGui::GetWindowPos().x + ImGui::GetWindowContentRegionMax().x) -
            (ImGui::GetItemRectMax().x + ImGui::GetStyle().ItemSpacing.x);
    if (row_after_delete_w >= search_min_w) {
        ImGui::SameLine();
    }
    ImGui::AlignTextToFramePadding();
    ImGui::TextUnformatted(ICON_MDI_MAGNIFY);
    ImGui::SameLine();
    const float filter_start_x = ImGui::GetCursorPosX();

    {
        ImGuiUtilities::ScopedFont boldFont(ImGui::GetIO().Fonts->Fonts[1]);
        ImGuiUtilities::ScopedStyle frameBorder(ImGuiStyleVar_FrameBorderSize, 0.0f);
        ImGuiUtilities::ScopedColor frameColor(ImGuiCol_FrameBg, IM_COL32(0, 0, 0, 0));
        filter_->Draw("##HierarchyFilter", std::max(1.0f, ImGui::GetContentRegionAvail().x));
        DrawHoverTooltip("Filter nodes by name, group:<name> (g:), or type:<TypeName> (t:)");
        ImGuiUtilities::DrawItemActivityOutline(2.0f, false);
    }

    if(!filter_->IsActive()) {
        ImGui::SameLine();
        ImGuiUtilities::ScopedFont boldFont(ImGui::GetIO().Fonts->Fonts[1]);
        ImGui::SetCursorPosX(filter_start_x + ImGui::GetStyle().FramePadding.x);
        ImGui::AlignTextToFramePadding();
        ImGui::TextDisabled("Search...");
    }

    if (read_only) {
        const float banner_avail_w = std::max(1.0f, ImGui::GetContentRegionAvail().x);
        const float banner_right_screen_x = ImGui::GetCursorScreenPos().x + banner_avail_w;
        const char* full_label = ICON_MDI_PLAY_CIRCLE_OUTLINE " Runtime Scene (Read-Only)";
        const char* compact_label = ICON_MDI_PLAY_CIRCLE_OUTLINE " Runtime (Read-Only)";
        const char* chosen_label = (ImGui::CalcTextSize(full_label).x <= banner_avail_w)
                                           ? full_label
                                           : compact_label;
        ImGui::PushTextWrapPos(0.0f);
        ImGui::TextDisabled("%s", chosen_label);
        ImGui::PopTextWrapPos();
        last_read_only_banner_text_ = chosen_label;
        last_read_only_banner_overflow_x_ =
                std::max(0.0f, ImGui::GetItemRectMax().x - banner_right_screen_x);
        DrawHoverTooltip("Showing the active Play Mode clone. Scene hierarchy edits are disabled while Play Mode is active.");
    } else {
        last_read_only_banner_text_.clear();
        last_read_only_banner_overflow_x_ = 0.0f;
    }

    ImGui::PopStyleColor();
    ImGui::Unindent();

    ImGui::Separator();

    ImGui::BeginChild("Nodes",
                      ImVec2(0.0f, 0.0f),
                      ImGuiChildFlags_None,
                      ImGuiWindowFlags_HorizontalScrollbar);

    {
        ImGuiUtilities::ScopedStyle compact_tree_indent(
                ImGuiStyleVar_IndentSpacing,
                std::min(ImGui::GetStyle().IndentSpacing, 14.0f));
        ::ImGuiWindow* nodes_window = ImGui::GetCurrentWindow();
        tree_viewport_right_content_x_ = nodes_window != nullptr
                ? ((nodes_window->ContentRegionRect.Max.x - nodes_window->Pos.x) + nodes_window->Scroll.x)
                : ImGui::GetWindowContentRegionMax().x;
        frame_max_content_right_x_ = tree_viewport_right_content_x_;
        Node* current_selected = editor->GetSelected();
        const ObjectID current_selected_id = current_selected != nullptr ? current_selected->GetInstanceId() : ObjectID{};
        if (current_selected_id != last_revealed_selected_id_) {
            pending_reveal_node_ = current_selected;
            last_revealed_selected_id_ = current_selected_id;
        } else {
            pending_reveal_node_ = nullptr;
        }
        prev_visible_row_ids_ = std::move(visible_row_ids_);
        visible_row_ids_.clear();
        last_row_rects_.clear();
        last_row_layouts_.clear();
        node_context_popup_open_ = false;
        if (!ImGui::IsMouseDown(ImGuiMouseButton_Left) && !ImGui::IsMouseReleased(ImGuiMouseButton_Left)) {
            pending_plain_release_id_ = ObjectID{};
        }
        ImGui::Indent();
        active_filter_plan_ = {};
        active_filter_direct_match_ids_.clear();
        active_filter_visible_ids_.clear();
        if (filter_->IsActive()) {
            active_filter_plan_ = ParseFilterQuery(filter_->InputBuf);
            if (active_filter_plan_.mode == SceneTreeFilterPlan::Mode::Group ||
                active_filter_plan_.mode == SceneTreeFilterPlan::Mode::Type) {
                const std::vector<Node*> matches = CollectDirectFilterMatches(scene_root, filter_->InputBuf);
                for (Node* match : matches) {
                    if (match == nullptr) {
                        continue;
                    }
                    active_filter_direct_match_ids_.insert(match->GetInstanceId());
                    for (const Node* cursor = match; cursor != nullptr; cursor = cursor->GetParent()) {
                        active_filter_visible_ids_.insert(cursor->GetInstanceId());
                        if (cursor == scene_root) {
                            break;
                        }
                    }
                }
            }
        }
        DrawNode(scene_root);
        last_tree_content_right_x_ = frame_max_content_right_x_;
        if (nodes_window != nullptr) {
            nodes_window->DC.CursorMaxPos.x =
                    (nodes_window->Pos.x - nodes_window->Scroll.x) + frame_max_content_right_x_;
        }
        active_filter_plan_ = {};
        active_filter_direct_match_ids_.clear();
        active_filter_visible_ids_.clear();
        pending_reveal_node_ = nullptr;
    }

    FlushPendingDropAction();

    FlushPendingFlattenAction();

    AcceptSceneResourceDrop();

    ImGui::EndChild();

    DrawAddChildDialog();
    DrawAttachScriptDialog();
    DrawFlattenConfirmDialog();
    DrawReplaceInstanceDialog();
    DrawSaveBranchDialog();

    FlushPendingSceneInstanceOpen();
}

bool SceneEditorPanel::TryGetLastRenderedNodeRowRect(ObjectID node_id,
                                                     float* out_min_x,
                                                     float* out_min_y,
                                                     float* out_max_x,
                                                     float* out_max_y) const {
    const auto it = last_row_rects_.find(node_id);
    if (it == last_row_rects_.end()) {
        return false;
    }
    if (out_min_x != nullptr) {
        *out_min_x = it->second.min_x;
    }
    if (out_min_y != nullptr) {
        *out_min_y = it->second.min_y;
    }
    if (out_max_x != nullptr) {
        *out_max_x = it->second.max_x;
    }
    if (out_max_y != nullptr) {
        *out_max_y = it->second.max_y;
    }
    return true;
}

bool SceneEditorPanel::TryGetLastRenderedNodeRowLayout(ObjectID node_id,
                                                       SceneTreeRowLayout* out_layout) const {
    const auto it = last_row_layouts_.find(node_id);
    if (it == last_row_layouts_.end()) {
        return false;
    }
    if (out_layout != nullptr) {
        *out_layout = it->second;
    }
    return true;
}

}
