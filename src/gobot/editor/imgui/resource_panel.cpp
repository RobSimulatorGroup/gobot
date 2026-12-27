/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * This file is created by Qiqi Wu, 23-3-20
 * SPDX-License-Identifier: Apache-2.0
 */

#include "gobot/editor/imgui/resource_panel.hpp"
#include "gobot/core/config/project_setting.hpp"
#include "gobot/core/os/input.hpp"
#include "gobot/core/string_utils.hpp"
#include "gobot/editor/editor.hpp"
#include "gobot/editor/detail/example_project_discovery.hpp"
#include "gobot/editor/imgui/imgui_utilities.hpp"
#include "gobot/editor/imgui/type_icons.hpp"
#include "gobot/editor/python_script_template.hpp"
#include "gobot/main/engine_context.hpp"
#include "gobot/scene/scene_command.hpp"
#include "gobot/log.hpp"
#include "imgui_extension/icon_fonts/icons_material_design_icons.h"
#include "imgui_extension/file_browser/ImFileBrowser.h"
#include "imgui.h"
#include "imgui_internal.h"
#include "imgui_stdlib.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <fstream>

namespace gobot {
namespace {

std::string DefaultProjectHistoryFile() {
    const char* home = std::getenv("HOME");
    if (home == nullptr || std::string(home).empty()) {
        return ".gobot/projects.json";
    }
    return (std::filesystem::path(home) / ".gobot" / "projects.json").string();
}

std::string ProjectDisplayName(const std::string& project_path) {
    std::filesystem::path path(project_path);
    std::string name = path.filename().string();
    return name.empty() ? project_path : name;
}

std::filesystem::path SourceExamplesDirectory() {
    return std::filesystem::path(GOBOT_ROOT_DIR) / "examples";
}

std::string CanonicalExistingDirectory(const std::filesystem::path& directory) {
    std::error_code error;
    if (!std::filesystem::is_directory(directory, error)) {
        return {};
    }
    const std::filesystem::path canonical_path = std::filesystem::weakly_canonical(directory, error);
    return error ? std::string() : canonical_path.string();
}

std::string ToLower(std::string value) {
    std::ranges::transform(value, value.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    return value;
}

bool IsSceneFile(const DirectoryInformation* dir_info) {
    if (dir_info == nullptr || dir_info->is_directory) {
        return false;
    }

    return editor_detail::IsSceneResourcePath(dir_info->global_path);
}

bool IsPythonScriptFile(const DirectoryInformation* dir_info) {
    if (dir_info == nullptr || dir_info->is_directory) {
        return false;
    }

    return ToLower(std::filesystem::path(dir_info->global_path).extension().string()) == ".py";
}

const char* DragDropPayloadType(const DirectoryInformation* dir_info) {
    if (dir_info != nullptr && dir_info->is_directory) {
        return "GobotResourceDirectory";
    }
    if (IsSceneFile(dir_info)) {
        return "GobotSceneResource";
    }
    if (IsPythonScriptFile(dir_info)) {
        return "GobotPythonScriptResource";
    }
    return "AssetFile";
}

bool ContainsCaseInsensitive(std::string_view text, std::string_view query) {
    if (query.empty()) {
        return true;
    }
    const std::string lower_text = ToLower(std::string(text));
    const std::string lower_query = ToLower(std::string(query));
    return lower_text.find(lower_query) != std::string::npos;
}

void OpenInExternalCodeEditor(const std::string& global_path) {
    const std::string command = "code --reuse-window \"" + global_path + "\"";
    const int result = std::system(command.c_str());
    if (result != 0) {
        LOG_ERROR("Failed to open '{}' in VS Code with command '{}'.", global_path, command);
    }
}

bool IsPathWithinDirectory(const std::filesystem::path& path, const std::filesystem::path& directory) {
    const std::filesystem::path normalized_path = path.lexically_normal();
    const std::filesystem::path normalized_directory = directory.lexically_normal();
    auto path_it = normalized_path.begin();
    auto directory_it = normalized_directory.begin();
    for (; directory_it != normalized_directory.end(); ++directory_it, ++path_it) {
        if (path_it == normalized_path.end() || *path_it != *directory_it) {
            return false;
        }
    }
    return true;
}

std::string EnsurePythonScriptExtension(std::string file_name) {
    if (file_name.empty()) {
        return file_name;
    }
    if (ToLower(std::filesystem::path(file_name).extension().string()) != ".py") {
        file_name += ".py";
    }
    return file_name;
}

bool ResourceEntryLess(const DirectoryInformation* left, const DirectoryInformation* right) {
    if (left == nullptr || right == nullptr) {
        return left != nullptr;
    }

    if (left->is_directory != right->is_directory) {
        return left->is_directory;
    }

    const std::string left_name = ToLower(left->this_path);
    const std::string right_name = ToLower(right->this_path);
    if (left_name != right_name) {
        return left_name < right_name;
    }

    return left->this_path < right->this_path;
}

const char* ResourceIcon(const DirectoryInformation* dir_info) {
    if (dir_info == nullptr) {
        return ICON_MDI_FILE_OUTLINE;
    }
    return GetResourcePathIcon(dir_info->global_path, dir_info->is_directory);
}

EditorIcon ResourceEditorIcon(const DirectoryInformation* dir_info) {
    if (dir_info == nullptr) {
        return GetResourcePathEditorIcon("", false);
    }
    return GetResourcePathEditorIcon(dir_info->global_path, dir_info->is_directory);
}

void DrawInlineResourceIcon(const DirectoryInformation* dir_info) {
    const float icon_size = ImGui::GetTextLineHeight();
    DrawEditorIcon(ResourceEditorIcon(dir_info), {icon_size, icon_size});
}

bool DrawClickableResourceIcon(const DirectoryInformation* dir_info) {
    const float icon_size = ImGui::GetFrameHeight();
    const std::string button_id = "##ResourceIcon_" + (dir_info != nullptr ? dir_info->global_path : std::string());
    const bool clicked = ImGui::InvisibleButton(button_id.c_str(), {icon_size, icon_size});
    const ImVec2 min = ImGui::GetItemRectMin();
    ImGui::SetCursorScreenPos(min);
    DrawEditorIcon(ResourceEditorIcon(dir_info), {icon_size, icon_size});
    return clicked;
}

} // namespace

DirectoryInformation::DirectoryInformation(const std::string& _this_path, DirectoryInformation* _parent)
    : parent(_parent)
{
    this_path = _this_path;
    if (parent) {
        local_path = PathJoin(parent->local_path, this_path);
        global_path = ProjectSettings::GetInstance()->GlobalizePath(local_path);
    } else {
        local_path = this_path;
        global_path = ProjectSettings::GetInstance()->GlobalizePath(local_path);
    }

    is_directory = std::filesystem::is_directory(global_path);
}


ResourcePanel::ResourcePanel()
{
    SetName("ResourcePanel");
    SetImGuiWindow(ICON_MDI_FOLDER_STAR " Resources", "resources");

    show_hidden_files_ = false;
    is_dragging_ = false;
    is_in_list_view_ = true;
    update_navigation_path_ = true;

    filter_ = new ImGuiTextFilter();
    project_browser_ = new ImGui::FileBrowser(ImGuiFileBrowserFlags_SelectDirectory |
                                              ImGuiFileBrowserFlags_CreateNewDir |
                                              ImGuiFileBrowserFlags_CloseOnEsc);
    project_browser_->SetTitle("Open Gobot Project");
    project_browser_->SetOkText("Open Project");
    project_history_file_ = DefaultProjectHistoryFile();
    LoadExampleProjects();
    LoadProjectHistory();

    project_path_ = ProjectSettings::GetInstance()->GetProjectPath();

    if (!project_path_.empty()) {
        Refresh();
    }
}

void ResourcePanel::ChangeDirectory(DirectoryInformation* directory)
{
    if(!directory)
        return;

    previous_directory_ = current_dir_;
    current_dir_ = directory;
    update_navigation_path_ = true;
}

ResourcePanel::~ResourcePanel() {
    delete filter_;
    delete project_browser_;
}

bool ResourcePanel::DirectoryOrDescendantMatchesFilter(const DirectoryInformation* dir_info,
                                                       std::string_view filter_query) {
    if (dir_info == nullptr) {
        return false;
    }
    if (filter_query.empty()) {
        return true;
    }
    if (ContainsCaseInsensitive(dir_info->this_path, filter_query) ||
        ContainsCaseInsensitive(dir_info->local_path, filter_query)) {
        return true;
    }
    for (const DirectoryInformation* child : dir_info->children) {
        if (DirectoryOrDescendantMatchesFilter(child, filter_query)) {
            return true;
        }
    }
    return false;
}

std::string ResourcePanel::GetSelectedResourceLocalPath() const {
    return selected_resource_ != nullptr ? selected_resource_->local_path : std::string{};
}

bool ResourcePanel::MoveFile(const std::string& file_path, const std::string& move_path)
{
    if (file_path.empty() || move_path.empty()) {
        return false;
    }

    auto* settings = ProjectSettings::GetInstance();
    if (settings == nullptr || settings->GetProjectPath().empty()) {
        return false;
    }

    const std::filesystem::path project_root = std::filesystem::path(settings->GetProjectPath()).lexically_normal();
    const std::filesystem::path source_global =
            std::filesystem::path(settings->GlobalizePath(file_path)).lexically_normal();
    const std::filesystem::path dest_dir_global =
            std::filesystem::path(settings->GlobalizePath(move_path)).lexically_normal();

    std::error_code error;
    if (!std::filesystem::exists(source_global, error) ||
        !std::filesystem::exists(dest_dir_global, error) ||
        !std::filesystem::is_directory(dest_dir_global, error)) {
        return false;
    }

    if (!IsPathWithinDirectory(source_global, project_root) ||
        !IsPathWithinDirectory(dest_dir_global, project_root)) {
        LOG_ERROR("Cannot move resource outside the current project: '{}' -> '{}'.",
                  source_global.string(), dest_dir_global.string());
        return false;
    }

    if (source_global == project_root) {
        LOG_ERROR("Cannot move the project root directory.");
        return false;
    }

    const std::filesystem::path file_name = source_global.filename();
    if (file_name.empty()) {
        return false;
    }

    const std::filesystem::path dest_global = (dest_dir_global / file_name).lexically_normal();
    if (dest_global == source_global) {
        return true;
    }
    if (std::filesystem::is_directory(source_global, error) &&
        IsPathWithinDirectory(dest_global, source_global)) {
        LOG_ERROR("Cannot move directory '{}' into itself or its descendant '{}'.",
                  source_global.string(), dest_global.string());
        return false;
    }
    if (std::filesystem::exists(dest_global, error)) {
        LOG_ERROR("Cannot move resource: target already exists '{}'.", dest_global.string());
        return false;
    }

    const std::string source_local = settings->LocalizePath(source_global.string());
    const std::string dest_local = settings->LocalizePath(dest_global.string());

    bool moved = false;
    auto* editor = Editor::GetInstanceOrNull();
    if (editor != nullptr && editor->IsPlayActiveOrResetPending()) {
        LOG_WARN("Cannot move resource file '{}' while Scene Play is active.", source_local);
        return false;
    }
    auto* context = editor != nullptr ? editor->GetEngineContext() : nullptr;
    if (context != nullptr) {
        Node* scene_root = context->GetSceneRoot();
        moved = context->ExecuteSceneCommand(std::make_unique<RenameResourceFileCommand>(
                source_local,
                dest_local,
                scene_root != nullptr ? scene_root->GetInstanceId() : ObjectID{}));
    } else if (editor == nullptr) {
        RenameResourceFileCommand command(source_local, dest_local);
        moved = command.Do();
    }

    if (!moved) {
        return false;
    }

    Refresh();
    SelectResource(dest_local);
    return true;
}

void ResourcePanel::OnImGuiContent() {
    HandleProjectBrowser();

    if (request_delete_project_popup_) {
        ImGui::OpenPopup("Delete Project");
        request_delete_project_popup_ = false;
    }
    if (request_delete_resource_file_popup_) {
        ImGui::OpenPopup("Delete Resource File");
        request_delete_resource_file_popup_ = false;
    }
    if (request_rename_resource_file_popup_) {
        ImGui::OpenPopup("Rename Resource File");
        request_rename_resource_file_popup_ = false;
    }
    if (request_new_resource_folder_popup_) {
        ImGui::OpenPopup("NewResourceFolderPopup");
        request_new_resource_folder_popup_ = false;
    }
    if (request_new_python_script_popup_) {
        ImGui::OpenPopup("NewPythonScriptPopup");
        request_new_python_script_popup_ = false;
    }

    if (project_path_.empty() || base_project_dir_ == nullptr || current_dir_ == nullptr) {
        DrawProjectSelector();
        if (ImGui::BeginPopupModal("Delete Project",
                                   nullptr,
                                   ImGuiWindowFlags_AlwaysAutoResize | ImGuiWindowFlags_NoSavedSettings)) {
            DrawDeleteProjectPopup();
        }
        return;
    }

    if (!pending_move_source_path_.empty() && !pending_move_target_dir_.empty()) {
        const std::string source = std::move(pending_move_source_path_);
        const std::string target_dir = std::move(pending_move_target_dir_);
        pending_move_source_path_.clear();
        pending_move_target_dir_.clear();
        if (MoveFile(source, target_dir)) {
            LOG_INFO("Moved resource '{}' to '{}'.", source, target_dir);
        }
    }

    ImGui::BeginChild("##directory_structure", ImVec2(0, ImGui::GetWindowHeight() - ImGui::GetFrameHeightWithSpacing() * 2.6f));
    {
        ImGui::BeginChild("##directory_breadcrumbs", ImVec2(ImGui::GetColumnWidth(), ImGui::GetFrameHeightWithSpacing()));

        if (ImGui::Button(ICON_MDI_FOLDER_OPEN)) {
            OpenProjectBrowser();
        }
        if (ImGui::IsItemHovered()) {
            ImGui::SetTooltip("Open project folder");
        }
        ImGui::SameLine();
        if (ImGui::Button(ICON_MDI_FOLDER_PLUS)) {
            request_new_resource_folder_popup_ = true;
        }
        if (ImGui::IsItemHovered()) {
            ImGui::SetTooltip("New resource folder");
        }
        ImGui::SameLine();
        if (ImGui::Button(ICON_MDI_LANGUAGE_PYTHON)) {
            request_new_python_script_popup_ = true;
        }
        if (ImGui::IsItemHovered()) {
            ImGui::SetTooltip("New Python script");
        }
        ImGui::SameLine();

        if(update_navigation_path_) {
            bread_crumb_data_.clear();
            auto current = current_dir_;
            while(current) {
                if(current->parent != nullptr) {
                    bread_crumb_data_.push_back(current);
                    current = current->parent;
                } else {
                    bread_crumb_data_.push_back(base_project_dir_);
                    current = nullptr;
                }
            }

            std::reverse(bread_crumb_data_.begin(), bread_crumb_data_.end());
            update_navigation_path_ = false;
        }

        ImGui::TextUnformatted(ICON_MDI_MAGNIFY);
        ImGui::SameLine();

        filter_->Draw("##Filter", ImGui::GetContentRegionAvail().x - ImGui::GetStyle().IndentSpacing);

        ImGui::EndChild();

        {
            ImGui::BeginChild("##Scrolling");
            DrawResourceTree(base_project_dir_, true);

            if (ImGui::BeginPopupContextWindow("##ResourceWindowContext",
                                               ImGuiPopupFlags_MouseButtonRight |
                                               ImGuiPopupFlags_NoOpenOverItems)) {
                if(ImGui::Selectable("Refresh")) {
                    Refresh();
                }

                if(ImGui::Selectable("New folder")) {
                    request_new_resource_folder_popup_ = true;
                }

                if (ImGui::Selectable(ICON_MDI_LANGUAGE_PYTHON " New Python Script")) {
                    request_new_python_script_popup_ = true;
                }

                ImGui::EndPopup();
            }

            ImGui::EndChild();
        }

        ImGui::EndChild();

        ImGui::SeparatorEx(ImGuiSeparatorFlags_Horizontal);
        RenderBottom();
    }

    const bool rename_down = ImGui::IsWindowFocused(ImGuiFocusedFlags_RootAndChildWindows) &&
                             Input::GetInstance()->GetKeyPressed(KeyCode::F2);
    if (selected_resource_ != nullptr &&
            !selected_resource_->is_directory &&
            rename_down &&
            !rename_shortcut_down_) {
        pending_rename_resource_file_global_path_ = selected_resource_->global_path;
        pending_rename_resource_file_local_path_ = selected_resource_->local_path;
        pending_rename_resource_file_name_ = selected_resource_->this_path;
        request_rename_resource_file_popup_ = true;
    }
    rename_shortcut_down_ = rename_down;

    if (ImGui::BeginPopupModal("Delete Project",
                               nullptr,
                               ImGuiWindowFlags_AlwaysAutoResize | ImGuiWindowFlags_NoSavedSettings)) {
        DrawDeleteProjectPopup();
    }
    if (ImGui::BeginPopupModal("Delete Resource File",
                               nullptr,
                               ImGuiWindowFlags_AlwaysAutoResize | ImGuiWindowFlags_NoSavedSettings)) {
        DrawDeleteResourceFilePopup();
    }
    if (ImGui::BeginPopupModal("Rename Resource File",
                               nullptr,
                               ImGuiWindowFlags_AlwaysAutoResize | ImGuiWindowFlags_NoSavedSettings)) {
        DrawRenameResourceFilePopup();
    }
    if (ImGui::BeginPopup("NewResourceFolderPopup")) {
        DrawNewFolderPopup();
    }
    if (ImGui::BeginPopup("NewPythonScriptPopup")) {
        DrawNewPythonScriptPopup();
    }
}

bool ResourcePanel::RenderFile(int dirIndex, bool folder, int shownIndex, bool gridView)
{
    bool double_clicked = false;

    auto emit_drag_source = [&](DirectoryInformation* child) {
        if (child != nullptr && ImGui::BeginDragDropSource(ImGuiDragDropFlags_SourceAllowNullID)) {
            DrawInlineResourceIcon(child);
            ImGui::SameLine();
            ImGui::TextUnformatted(child->local_path.c_str());
            move_path_ = project_path_ + "/" + child->global_path;
            const char* payload_type = DragDropPayloadType(child);
            const std::string& payload_path = std::strcmp(payload_type, "AssetFile") == 0
                                              ? move_path_
                                              : child->local_path;
            ImGui::SetDragDropPayload(payload_type,
                                      payload_path.c_str(),
                                      payload_path.size() + 1);
            is_dragging_ = true;
            ImGui::EndDragDropSource();
        }
    };

    DirectoryInformation* child = current_dir_->children[dirIndex];
    if(gridView) {
        ImGui::BeginGroup();

        if(DrawClickableResourceIcon(child)) {
        }
        emit_drag_source(child);

        if(ImGui::IsItemHovered() && ImGui::IsMouseDoubleClicked(ImGuiMouseButton_Left)) {
            double_clicked = true;
        }

        auto newFname = SimplifyPath(child->this_path.c_str());

        ImGui::TextUnformatted(newFname.c_str());
        ImGui::EndGroup();

        if((shownIndex + 1) % grid_items_per_row_ != 0)
            ImGui::SameLine();
    } else {
        DrawInlineResourceIcon(child);
        ImGui::SameLine();
        if(ImGui::Selectable(child->this_path.c_str(),
                             false, ImGuiSelectableFlags_AllowDoubleClick)) {
            if(ImGui::IsMouseDoubleClicked(ImGuiMouseButton_Left)) {
                double_clicked = true;
            }
        }
    }

    ImGuiUtilities::Tooltip(child->global_path.c_str());

    if(double_clicked) {
        if(folder) {
            selected_resource_ = child;
            ChangeDirectory(child);
        } else {
            OpenResource(child);
        }
    }

    emit_drag_source(child);

    return double_clicked;
}

void ResourcePanel::DrawResourceTree(DirectoryInformation* dir_info, bool root)
{
    if (dir_info == nullptr) {
        return;
    }

    const bool filter_active = filter_->IsActive();
    if (filter_active && !DirectoryOrDescendantMatchesFilter(dir_info, filter_->InputBuf)) {
        return;
    }

    ImGuiTreeNodeFlags node_flags = ImGuiTreeNodeFlags_OpenOnArrow |
                                    ImGuiTreeNodeFlags_OpenOnDoubleClick |
                                    ImGuiTreeNodeFlags_SpanAvailWidth;
    if (dir_info == current_dir_ || dir_info == selected_resource_) {
        node_flags |= ImGuiTreeNodeFlags_Selected;
    }

    if (!dir_info->is_directory || dir_info->children.empty()) {
        node_flags |= ImGuiTreeNodeFlags_Leaf | ImGuiTreeNodeFlags_NoTreePushOnOpen;
    }
    if (root) {
        node_flags |= ImGuiTreeNodeFlags_DefaultOpen;
    }
    if (filter_active && dir_info->is_directory) {
        ImGui::SetNextItemOpen(true);
    }
    if (selected_resource_ != nullptr && dir_info->is_directory &&
            pending_scroll_resource_path_.starts_with(dir_info->global_path)) {
        ImGui::SetNextItemOpen(true);
    }

    const std::string label = "##ResourceTree_" + dir_info->global_path;
    const bool open = ImGui::TreeNodeEx(label.c_str(), node_flags);
    const bool tree_item_hovered = ImGui::IsItemHovered();
    const bool tree_item_double_clicked =
            tree_item_hovered && ImGui::IsMouseDoubleClicked(ImGuiMouseButton_Left);
    const ImRect tree_hit_rect(ImGui::GetItemRectMin(), ImGui::GetItemRectMax());
    last_tree_item_rects_[dir_info->local_path] = {
            tree_hit_rect.Min.x, tree_hit_rect.Min.y, tree_hit_rect.Max.x, tree_hit_rect.Max.y};
    ImRect row_rect(tree_hit_rect);

    // Attach drag-and-drop directly to the full-width TreeNodeEx item (which owns ActiveId on click).
    if (!root && ImGui::BeginDragDropSource(ImGuiDragDropFlags_SourceAllowNullID)) {
        DrawInlineResourceIcon(dir_info);
        ImGui::SameLine();
        ImGui::TextUnformatted(dir_info->local_path.c_str());
        ImGui::SetDragDropPayload(DragDropPayloadType(dir_info),
                                  dir_info->local_path.c_str(),
                                  dir_info->local_path.size() + 1);
        ImGui::EndDragDropSource();
    }

    if (dir_info->is_directory && ImGui::BeginDragDropTarget()) {
        static constexpr const char* kAcceptedPayloads[] = {
                "GobotSceneResource",
                "GobotPythonScriptResource",
                "AssetFile",
                "GobotResourceDirectory",
        };
        for (const char* payload_type : kAcceptedPayloads) {
            if (const ImGuiPayload* payload = ImGui::AcceptDragDropPayload(payload_type)) {
                if (payload->Data != nullptr && payload->DataSize > 0) {
                    pending_move_source_path_ = static_cast<const char*>(payload->Data);
                    pending_move_target_dir_ = dir_info->local_path;
                }
                break;
            }
        }
        ImGui::EndDragDropTarget();
    }

    ImGui::SameLine();
    DrawInlineResourceIcon(dir_info);
    row_rect.Add(ImRect(ImGui::GetItemRectMin(), ImGui::GetItemRectMax()));
    ImGui::SameLine();
    const float avail_name_w = std::max(24.0f, ImGui::GetContentRegionAvail().x);
    std::string display_name = dir_info->this_path;
    bool was_truncated = false;
    if (ImGui::CalcTextSize(display_name.c_str()).x > avail_name_w) {
        const std::string ell = "...";
        const float ell_w = ImGui::CalcTextSize(ell.c_str()).x;
        if (avail_name_w <= ell_w) {
            display_name = ell;
        } else {
            std::size_t keep = display_name.size();
            while (keep > 1 &&
                   ImGui::CalcTextSize(display_name.c_str(), display_name.c_str() + keep).x + ell_w >
                           avail_name_w) {
                --keep;
            }
            display_name = display_name.substr(0, keep) + ell;
        }
        was_truncated = true;
    }
    ImGui::TextUnformatted(display_name.c_str());
    row_rect.Add(ImRect(ImGui::GetItemRectMin(), ImGui::GetItemRectMax()));
    if (dir_info == selected_resource_ && pending_scroll_resource_path_ == dir_info->global_path) {
        ImGui::SetScrollHereY(0.5f);
        pending_scroll_resource_path_.clear();
    }
    const bool row_hovered = ImGui::IsMouseHoveringRect(row_rect.Min, row_rect.Max, false) &&
                             ImGui::IsWindowHovered(ImGuiHoveredFlags_AllowWhenBlockedByPopup);
    if ((row_hovered || tree_item_hovered) && was_truncated && !ImGui::IsDragDropActive()) {
        ImGui::SetTooltip("%s", dir_info->local_path.c_str());
    }
    if ((row_hovered || tree_item_hovered) && ImGui::IsMouseClicked(ImGuiMouseButton_Left)) {
        selected_resource_ = dir_info;
        if (dir_info->is_directory) {
            ChangeDirectory(dir_info);
        }
    }
    if (row_hovered) {
        ImGui::SetTooltip("%s", dir_info->local_path.c_str());
    }

    if (tree_item_double_clicked || (ImGui::IsMouseDoubleClicked(ImGuiMouseButton_Left) && row_hovered)) {
        if (dir_info->is_directory) {
            ChangeDirectory(dir_info);
        } else {
            OpenResource(dir_info);
        }
    }

    const std::string popup_id = "##ResourceFileContext_" + dir_info->global_path;
    if (!dir_info->is_directory && ImGui::BeginPopupContextItem(popup_id.c_str())) {
        if (IsSceneFile(dir_info) && ImGui::MenuItem(ICON_MDI_OPEN_IN_NEW " Open Scene")) {
            OpenResource(dir_info);
        }
        if (IsSceneFile(dir_info) && ImGui::MenuItem(ICON_MDI_STAR " Set as Main Scene")) {
            if (ProjectSettings::GetInstance()->SetMainScenePath(dir_info->local_path)) {
                LOG_INFO("Set project main scene: {}", dir_info->local_path);
            }
        }
        if (IsSceneFile(dir_info) && ImGui::MenuItem(ICON_MDI_FILE_FIND " Find References...")) {
            if (auto* editor = Editor::GetInstanceOrNull(); editor != nullptr) {
                editor->RequestShowSceneReferences(dir_info->local_path);
            }
        }
        if (IsSceneFile(dir_info)) {
            ImGui::Separator();
        }
        if (ImGui::MenuItem(ICON_MDI_RENAME_BOX " Rename File")) {
            pending_rename_resource_file_global_path_ = dir_info->global_path;
            pending_rename_resource_file_local_path_ = dir_info->local_path;
            pending_rename_resource_file_name_ = dir_info->this_path;
            request_rename_resource_file_popup_ = true;
        }
        const char* delete_label = IsSceneFile(dir_info) ?
                ICON_MDI_DELETE " Delete Scene File" :
                ICON_MDI_DELETE " Delete File";
        if (ImGui::MenuItem(delete_label)) {
            pending_delete_resource_file_global_path_ = dir_info->global_path;
            pending_delete_resource_file_local_path_ = dir_info->local_path;
            request_delete_resource_file_popup_ = true;
        }
        if (IsPythonScriptFile(dir_info) && ImGui::MenuItem(ICON_MDI_PENCIL " Edit Script")) {
            OpenResource(dir_info);
        }
        if (IsPythonScriptFile(dir_info) && ImGui::MenuItem(ICON_MDI_OPEN_IN_NEW " Open in VS Code")) {
            OpenInExternalCodeEditor(dir_info->global_path);
        }
        ImGui::EndPopup();
    }

    if (open && dir_info->is_directory && !dir_info->children.empty()) {
        for (DirectoryInformation* child : dir_info->children) {
            if (filter_active && !DirectoryOrDescendantMatchesFilter(child, filter_->InputBuf)) {
                continue;
            }
            DrawResourceTree(child);
        }
        ImGui::TreePop();
    }
}

void ResourcePanel::RenderBottom()
{
    ImGui::BeginChild("##nav", ImVec2(ImGui::GetColumnWidth(), ImGui::GetFontSize() * 1.8f), true, ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoScrollWithMouse);
    {
        ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.1f, 0.2f, 0.7f, 0.0f));

        for(auto& directory : bread_crumb_data_) {
            const std::string& directory_name = directory->this_path;
            if(ImGui::SmallButton(directory_name.c_str()))
                ChangeDirectory(directory);

            ImGui::SameLine();
        }

        ImGui::PopStyleColor();

        ImGui::SameLine();
    }

    if(!is_in_list_view_) {
        ImGui::SliderFloat("##GridSize", &grid_size_, 40.0f, 400.0f);
    }
    ImGui::EndChild();
}

bool ResourcePanel::SetProjectPath(const std::string& project_path)
{
    if (project_path.empty()) {
        return false;
    }

    std::error_code error;
    std::filesystem::create_directories(project_path, error);
    if (error) {
        LOG_ERROR("Failed to create project directory '{}': {}", project_path, error.message());
        return false;
    }

    Editor::GetInstance()->RequestOpenProject(project_path);
    return true;
}

void ResourcePanel::NotifyProjectOpened() {
    Refresh();
    if (!IsExampleProjectPath(project_path_)) {
        AddProjectHistory(project_path_);
    }
    LOG_INFO("Opened project: {}", project_path_);
}

bool ResourcePanel::OpenResource(DirectoryInformation* resource)
{
    if (resource == nullptr || resource->is_directory) {
        return false;
    }

    const std::string local_path = resource->local_path;
    if (IsSceneFile(resource)) {
        SelectResource(local_path);
        Editor::GetInstance()->RequestOpenSceneFromPath(local_path);
        Editor::GetInstance()->FocusSceneViewerPanel();
        return true;
    }

    if (IsPythonScriptFile(resource)) {
        SelectResource(local_path);
        Editor::GetInstance()->OpenPythonScriptFromPath(local_path);
        Editor::GetInstance()->FocusPythonPanel();
        return true;
    }

    return false;
}

bool ResourcePanel::SelectResource(const std::string& local_path)
{
    if (local_path.empty()) {
        selected_resource_ = nullptr;
        return false;
    }

    const std::string global_path = ProjectSettings::GetInstance()->GlobalizePath(local_path);
    auto resource_iter = directories_.find(global_path);
    if (resource_iter == directories_.end()) {
        Refresh();
        resource_iter = directories_.find(global_path);
        if (resource_iter == directories_.end()) {
            return false;
        }
    }

    selected_resource_ = resource_iter->second.get();
    pending_scroll_resource_path_ = selected_resource_->global_path;
    if (selected_resource_->parent != nullptr) {
        ChangeDirectory(selected_resource_->parent);
    } else if (selected_resource_->is_directory) {
        ChangeDirectory(selected_resource_);
    }

    return true;
}

void ResourcePanel::LoadProjectHistory()
{
    project_history_.clear();
    std::ifstream input(project_history_file_);
    if (!input.is_open()) {
        LoadExampleProjects();
        SaveProjectHistory();
        return;
    }

    Json json;
    try {
        input >> json;
    } catch (const std::exception& error) {
        LOG_ERROR("Failed to read project history '{}': {}", project_history_file_, error.what());
        LoadExampleProjects();
        SaveProjectHistory();
        return;
    }

    if (!json.is_object()) {
        LoadExampleProjects();
        SaveProjectHistory();
        return;
    }

    LoadExampleProjects(json);

    if (json.contains("projects") && json["projects"].is_array()) {
        for (const auto& project_json : json["projects"]) {
            if (!project_json.is_string()) {
                continue;
            }
            const std::string path = project_json.get<std::string>();
            if (!path.empty() && std::filesystem::exists(path) && !IsExampleProjectPath(path)) {
                project_history_.push_back(path);
            }
        }
    }

    SaveProjectHistory();
}

void ResourcePanel::LoadExampleProjects(const Json& history_json)
{
    example_roots_.clear();
    example_projects_.clear();
    if (history_json.contains("example_roots") && history_json["example_roots"].is_array()) {
        for (const auto& root_json : history_json["example_roots"]) {
            if (!root_json.is_string()) {
                continue;
            }
            const std::string root_path = CanonicalExistingDirectory(root_json.get<std::string>());
            if (root_path.empty()) {
                continue;
            }
            if (std::ranges::find(example_roots_, root_path) == example_roots_.end()) {
                example_roots_.push_back(root_path);
            }
            editor_detail::AppendExampleProjectDirectories(root_path, example_projects_);
        }
    }

    if (example_projects_.empty()) {
        const std::string source_examples = CanonicalExistingDirectory(SourceExamplesDirectory());
        if (!source_examples.empty() &&
                std::ranges::find(example_roots_, source_examples) == example_roots_.end()) {
            example_roots_.push_back(source_examples);
        }
        editor_detail::AppendExampleProjectDirectories(source_examples, example_projects_);
    }
}

bool ResourcePanel::IsExampleProjectPath(const std::string& project_path) const
{
    if (project_path.empty()) {
        return false;
    }

    std::error_code error;
    const std::string normalized_project_path =
            std::filesystem::weakly_canonical(project_path, error).string();
    if (error) {
        return false;
    }
    return std::ranges::find(example_projects_, normalized_project_path) != example_projects_.end();
}

void ResourcePanel::SaveProjectHistory() const
{
    const std::filesystem::path history_path(project_history_file_);
    std::error_code error;
    std::filesystem::create_directories(history_path.parent_path(), error);
    if (error) {
        LOG_ERROR("Failed to create project history directory '{}': {}",
                  history_path.parent_path().string(), error.message());
        return;
    }

    Json json;
    json["example_roots"] = example_roots_;
    json["projects"] = project_history_;
    std::ofstream output(project_history_file_);
    if (!output.is_open()) {
        LOG_ERROR("Failed to write project history '{}'.", project_history_file_);
        return;
    }
    output << json.dump(4);
}

void ResourcePanel::AddProjectHistory(const std::string& project_path)
{
    if (project_path.empty()) {
        return;
    }

    project_history_.erase(std::remove(project_history_.begin(), project_history_.end(), project_path),
                           project_history_.end());
    project_history_.insert(project_history_.begin(), project_path);
    constexpr std::size_t kMaxProjectHistory = 20;
    if (project_history_.size() > kMaxProjectHistory) {
        project_history_.resize(kMaxProjectHistory);
    }
    SaveProjectHistory();
}

void ResourcePanel::RemoveProjectHistory(const std::string& project_path)
{
    project_history_.erase(std::remove(project_history_.begin(), project_history_.end(), project_path),
                           project_history_.end());
    SaveProjectHistory();
}

void ResourcePanel::DrawProjectSelector()
{
    ImGui::BeginChild("##project_selector", ImVec2(0, 0), true);
    if (ImGui::Button(ICON_MDI_PLUS " Create")) {
        OpenProjectBrowser();
    }
    ImGui::SameLine();
    if (ImGui::Button(ICON_MDI_FOLDER_OPEN " Import")) {
        OpenProjectBrowser();
    }
    ImGui::SameLine();
    if (ImGui::Button(ICON_MDI_MAGNIFY " Scan")) {
        OpenProjectBrowser();
    }

    ImGui::SameLine();
    filter_->Draw("##ProjectFilter", ImGui::GetContentRegionAvail().x);

    ImGui::Separator();

    if (!example_projects_.empty()) {
        ImGui::TextUnformatted("Examples");
        for (const std::string& project_path : example_projects_) {
            if (filter_->IsActive() && !filter_->PassFilter(project_path.c_str())) {
                continue;
            }

            ImGui::PushID(project_path.c_str());
            const float row_height = ImGui::GetTextLineHeightWithSpacing() * 2.2f;
            const bool selected = ImGui::Selectable("##ExampleProjectRow", false,
                                                    ImGuiSelectableFlags_AllowDoubleClick,
                                                    ImVec2(0, row_height));
            const ImVec2 row_min = ImGui::GetItemRectMin();
            const ImVec2 text_pos = {row_min.x + ImGui::GetStyle().FramePadding.x,
                                     row_min.y + ImGui::GetStyle().FramePadding.y};
            ImDrawList* draw_list = ImGui::GetWindowDrawList();
            draw_list->AddText(text_pos,
                               ImGui::GetColorU32(ImGuiCol_Text),
                               (std::string(ICON_MDI_FOLDER_STAR " ") + ProjectDisplayName(project_path)).c_str());
            draw_list->AddText({text_pos.x + ImGui::GetFontSize() * 1.6f,
                                text_pos.y + ImGui::GetTextLineHeightWithSpacing()},
                               ImGui::GetColorU32(ImGuiCol_TextDisabled),
                               project_path.c_str());
            if (selected && ImGui::IsMouseDoubleClicked(ImGuiMouseButton_Left)) {
                SetProjectPath(project_path);
            }
            if (ImGui::IsItemHovered()) {
                ImGui::SetTooltip("%s", project_path.c_str());
            }
            ImGui::PopID();
        }
        ImGui::Separator();
    }

    if (!project_history_.empty()) {
        ImGui::TextUnformatted("Recent Projects");
        std::string remove_project_path;
        for (const std::string& project_path : project_history_) {
            if (filter_->IsActive() && !filter_->PassFilter(project_path.c_str())) {
                continue;
            }

            ImGui::PushID(project_path.c_str());
            const float row_height = ImGui::GetTextLineHeightWithSpacing() * 2.2f;
            const bool selected = ImGui::Selectable("##ProjectRow", false,
                                                    ImGuiSelectableFlags_AllowDoubleClick,
                                                    ImVec2(0, row_height));
            const ImVec2 row_min = ImGui::GetItemRectMin();
            const ImVec2 text_pos = {row_min.x + ImGui::GetStyle().FramePadding.x,
                                     row_min.y + ImGui::GetStyle().FramePadding.y};
            ImDrawList* draw_list = ImGui::GetWindowDrawList();
            draw_list->AddText(text_pos,
                               ImGui::GetColorU32(ImGuiCol_Text),
                               (std::string(ICON_MDI_FOLDER_STAR " ") + ProjectDisplayName(project_path)).c_str());
            draw_list->AddText({text_pos.x + ImGui::GetFontSize() * 1.6f,
                                text_pos.y + ImGui::GetTextLineHeightWithSpacing()},
                               ImGui::GetColorU32(ImGuiCol_TextDisabled),
                               project_path.c_str());
            if (selected) {
                if (ImGui::IsMouseDoubleClicked(ImGuiMouseButton_Left)) {
                    SetProjectPath(project_path);
                }
            }
            if (ImGui::IsItemHovered()) {
                ImGui::SetTooltip("%s", project_path.c_str());
            }
            if (ImGui::BeginPopupContextItem("##ProjectContext")) {
                if (ImGui::MenuItem(ICON_MDI_CLOSE " Remove From List")) {
                    remove_project_path = project_path;
                }
                if (ImGui::MenuItem(ICON_MDI_DELETE " Delete Project Folder")) {
                    pending_delete_project_path_ = project_path;
                    request_delete_project_popup_ = true;
                }
                ImGui::EndPopup();
            }
            ImGui::PopID();
        }
        if (!remove_project_path.empty()) {
            RemoveProjectHistory(remove_project_path);
        }
    } else if (example_projects_.empty()) {
        ImGui::TextDisabled("No projects yet. Create or import a project directory.");
    } else {
        ImGui::TextDisabled("No recent projects.");
    }
    ImGui::EndChild();
}

void ResourcePanel::DrawDeleteProjectPopup()
{
    ImGui::TextUnformatted("Delete project folder?");
    ImGui::Spacing();
    ImGui::TextWrapped("%s", pending_delete_project_path_.c_str());
    ImGui::Spacing();
    ImGui::TextColored(ImVec4(1.0f, 0.35f, 0.35f, 1.0f),
                       "This removes the folder and all files inside it.");
    ImGui::Separator();

    if (ImGui::Button("Delete")) {
        std::error_code error;
        std::filesystem::remove_all(pending_delete_project_path_, error);
        if (error) {
            LOG_ERROR("Failed to delete project '{}': {}", pending_delete_project_path_, error.message());
        } else {
            LOG_INFO("Deleted project folder: {}", pending_delete_project_path_);
            const bool deleting_current_project = pending_delete_project_path_ == project_path_;
            RemoveProjectHistory(pending_delete_project_path_);
            if (deleting_current_project) {
                ProjectSettings::GetInstance()->ClearProjectPath();
                project_path_.clear();
                Refresh();
            }
            pending_delete_project_path_.clear();
            ImGui::CloseCurrentPopup();
        }
    }
    ImGui::SameLine();
    if (ImGui::Button("Cancel")) {
        pending_delete_project_path_.clear();
        ImGui::CloseCurrentPopup();
    }
    ImGui::EndPopup();
}

void ResourcePanel::DrawDeleteResourceFilePopup()
{
    ImGui::TextUnformatted("Delete resource file?");
    ImGui::Spacing();
    ImGui::TextWrapped("%s", pending_delete_resource_file_local_path_.c_str());
    ImGui::Separator();

    if (ImGui::Button("Delete")) {
        std::error_code error;
        std::filesystem::remove(pending_delete_resource_file_global_path_, error);
        if (error) {
            LOG_ERROR("Failed to delete resource file '{}': {}",
                      pending_delete_resource_file_local_path_, error.message());
        } else {
            LOG_INFO("Deleted resource file: {}", pending_delete_resource_file_local_path_);
            pending_delete_resource_file_global_path_.clear();
            pending_delete_resource_file_local_path_.clear();
            Refresh();
            ImGui::CloseCurrentPopup();
        }
    }
    ImGui::SameLine();
    if (ImGui::Button("Cancel")) {
        pending_delete_resource_file_global_path_.clear();
        pending_delete_resource_file_local_path_.clear();
        ImGui::CloseCurrentPopup();
    }
    ImGui::EndPopup();
}

void ResourcePanel::DrawRenameResourceFilePopup()
{
    ImGui::TextUnformatted("Rename resource file");
    ImGui::Spacing();
    ImGui::TextWrapped("%s", pending_rename_resource_file_local_path_.c_str());
    ImGui::Spacing();
    ImGui::SetNextItemWidth(420.0f);
    if (ImGui::IsWindowAppearing()) {
        ImGui::SetKeyboardFocusHere();
    }
    ImGui::InputText("Name", &pending_rename_resource_file_name_);
    ImGui::Separator();

    if (ImGui::Button("Rename") || ImGui::IsKeyPressed(ImGuiKey_Enter)) {
        if (RenameResourceFile(pending_rename_resource_file_name_)) {
            ImGui::CloseCurrentPopup();
        }
    }
    ImGui::SameLine();
    if (ImGui::Button("Cancel")) {
        pending_rename_resource_file_global_path_.clear();
        pending_rename_resource_file_local_path_.clear();
        pending_rename_resource_file_name_.clear();
        ImGui::CloseCurrentPopup();
    }
    ImGui::EndPopup();
}

bool ResourcePanel::RenameResourceFile(const std::string& new_file_name)
{
    if (pending_rename_resource_file_global_path_.empty()) {
        return false;
    }
    if (new_file_name.empty() ||
            new_file_name.find('/') != std::string::npos ||
            new_file_name.find('\\') != std::string::npos) {
        LOG_ERROR("Invalid resource file name: '{}'.", new_file_name);
        return false;
    }

    const std::filesystem::path old_global_path = pending_rename_resource_file_global_path_;
    const std::filesystem::path new_global_path = old_global_path.parent_path() / new_file_name;
    if (old_global_path == new_global_path) {
        pending_rename_resource_file_global_path_.clear();
        pending_rename_resource_file_local_path_.clear();
        pending_rename_resource_file_name_.clear();
        return true;
    }

    if (std::filesystem::exists(new_global_path)) {
        LOG_ERROR("Cannot rename resource file: target already exists '{}'.",
                  ProjectSettings::GetInstance()->LocalizePath(new_global_path.string()));
        return false;
    }

    const std::filesystem::path project_path = ProjectSettings::GetInstance()->GetProjectPath();
    if (!IsPathWithinDirectory(new_global_path, project_path)) {
        LOG_ERROR("Cannot rename resource file outside the current project: '{}'.",
                  new_global_path.string());
        return false;
    }

    const std::string new_local_path = ProjectSettings::GetInstance()->LocalizePath(new_global_path.string());
    auto* editor = Editor::GetInstance();
    if (editor->IsPlayActiveOrResetPending()) {
        LOG_WARN("Cannot rename resource file '{}' while Scene Play is active.",
                 pending_rename_resource_file_local_path_);
        return false;
    }
    auto* context = editor->GetEngineContext();
    Node* scene_root = context != nullptr ? context->GetSceneRoot() : nullptr;
    if (context == nullptr ||
            !context->ExecuteSceneCommand(std::make_unique<RenameResourceFileCommand>(
                    pending_rename_resource_file_local_path_,
                    new_local_path,
                    scene_root != nullptr ? scene_root->GetInstanceId() : ObjectID{}))) {
        LOG_ERROR("Failed to rename resource file '{}' to '{}'.",
                  pending_rename_resource_file_local_path_,
                  new_local_path);
        return false;
    }

    LOG_INFO("Renamed resource file: {} -> {}", pending_rename_resource_file_local_path_, new_local_path);

    pending_rename_resource_file_global_path_.clear();
    pending_rename_resource_file_local_path_.clear();
    pending_rename_resource_file_name_.clear();
    Refresh();
    SelectResource(new_local_path);
    return true;
}

void ResourcePanel::OpenProjectBrowser()
{
    if (project_browser_ == nullptr) {
        return;
    }

    project_browser_->SetFlags(ImGuiFileBrowserFlags_SelectDirectory |
                               ImGuiFileBrowserFlags_CreateNewDir |
                               ImGuiFileBrowserFlags_CloseOnEsc);
    project_browser_->SetTitle("Open Gobot Project");
    project_browser_->SetOkText("Open Project");
    project_browser_->Open();
}

void ResourcePanel::HandleProjectBrowser()
{
    if (project_browser_ == nullptr) {
        return;
    }

    project_browser_->Display();
    if (!project_browser_->HasSelected()) {
        return;
    }

    const std::filesystem::path selected_path = project_browser_->GetSelected();
    SetProjectPath(selected_path.string());
    project_browser_->ClearSelected();
}

void ResourcePanel::DrawNewFolderPopup()
{
    ImGui::InputText("Name", new_folder_name_, sizeof(new_folder_name_));
    if (ImGui::Button("Create")) {
        if (CreateFolderInCurrentDirectory(new_folder_name_)) {
            ImGui::CloseCurrentPopup();
        }
    }
    ImGui::SameLine();
    if (ImGui::Button("Cancel")) {
        ImGui::CloseCurrentPopup();
    }
    ImGui::EndPopup();
}

void ResourcePanel::DrawNewPythonScriptPopup()
{
    ImGui::InputText("Name", new_python_script_name_, sizeof(new_python_script_name_));
    ImGui::TextUnformatted("Template");
    ImGui::SameLine();
    int template_index = new_python_script_template_kind_ == PythonScriptTemplateKind::Node ? 1 : 0;
    if (ImGui::RadioButton("Tool Script", template_index == 0)) {
        template_index = 0;
    }
    ImGui::SameLine();
    if (ImGui::RadioButton("Node Script", template_index == 1)) {
        template_index = 1;
    }
    new_python_script_template_kind_ =
            template_index == 1 ? PythonScriptTemplateKind::Node : PythonScriptTemplateKind::Tool;

    if (ImGui::Button("Create")) {
        if (CreatePythonScriptInCurrentDirectory(new_python_script_name_,
                                                 new_python_script_template_kind_)) {
            ImGui::CloseCurrentPopup();
        }
    }
    ImGui::SameLine();
    if (ImGui::Button("Cancel")) {
        ImGui::CloseCurrentPopup();
    }
    ImGui::EndPopup();
}

bool ResourcePanel::CreateFolderInCurrentDirectory(const std::string& folder_name)
{
    if (current_dir_ == nullptr || !current_dir_->is_directory) {
        LOG_ERROR("Cannot create resource folder: no current directory.");
        return false;
    }

    if (folder_name.empty() || folder_name.find('/') != std::string::npos || folder_name.find('\\') != std::string::npos) {
        LOG_ERROR("Invalid resource folder name: '{}'.", folder_name);
        return false;
    }

    const std::string local_path = PathJoin(current_dir_->local_path, folder_name);
    const std::string global_path = ProjectSettings::GetInstance()->GlobalizePath(local_path);
    std::error_code error;
    if (!std::filesystem::exists(global_path) &&
            !std::filesystem::create_directories(global_path, error)) {
        LOG_ERROR("Failed to create resource folder '{}': {}", local_path, error.message());
        return false;
    }

    Refresh();
    if (auto it = directories_.find(global_path); it != directories_.end()) {
        ChangeDirectory(it->second.get());
    }

    std::strncpy(new_folder_name_, "resources", sizeof(new_folder_name_) - 1);
    new_folder_name_[sizeof(new_folder_name_) - 1] = '\0';
    return true;
}

bool ResourcePanel::CreatePythonScriptInCurrentDirectory(const std::string& file_name,
                                                         PythonScriptTemplateKind template_kind)
{
    if (current_dir_ == nullptr || !current_dir_->is_directory) {
        LOG_ERROR("Cannot create Python script: no current directory.");
        return false;
    }

    const std::string normalized_file_name = EnsurePythonScriptExtension(file_name);
    if (normalized_file_name.empty() ||
            normalized_file_name.find('/') != std::string::npos ||
            normalized_file_name.find('\\') != std::string::npos) {
        LOG_ERROR("Invalid Python script name: '{}'.", file_name);
        return false;
    }

    const std::string local_path = PathJoin(current_dir_->local_path, normalized_file_name);
    const std::string global_path = ProjectSettings::GetInstance()->GlobalizePath(local_path);
    if (std::filesystem::exists(global_path)) {
        LOG_ERROR("Python script already exists: {}.", local_path);
        return false;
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
    output << (template_kind == PythonScriptTemplateKind::Node
                       ? NodeScriptTemplate()
                       : ToolScriptTemplate());
    output.close();

    LOG_INFO("Created Python script: {}", local_path);
    Refresh();
    Editor::GetInstance()->OpenPythonScriptFromPath(local_path);

    std::strncpy(new_python_script_name_, "script.py", sizeof(new_python_script_name_) - 1);
    new_python_script_name_[sizeof(new_python_script_name_) - 1] = '\0';
    return true;
}

DirectoryInformation* ResourcePanel::ProcessDirectory(const std::string& directory_path,
                                                      DirectoryInformation* parent)
{
    auto it = directories_.find(directory_path);
    if(it != directories_.end())
        return it->second.get();

    auto directory_info = std::make_unique<DirectoryInformation>(directory_path, parent);

    if(directory_info->is_directory) {
        for(const auto& file_info : std::filesystem::directory_iterator{directory_info->global_path}) {
            auto subdir = ProcessDirectory(file_info.path().filename(), directory_info.get());
            directory_info->children.push_back(subdir);
        }
        std::ranges::sort(directory_info->children, ResourceEntryLess);
    }

    auto res = directory_info.get();
    directories_[directory_info->global_path] = std::move(directory_info);
    return res;
}

void ResourcePanel::Refresh()
{
    project_path_ = ProjectSettings::GetInstance()->GetProjectPath();
    if (project_path_.empty()) {
        update_navigation_path_ = true;
        directories_.clear();
        last_tree_item_rects_.clear();
        previous_directory_ = nullptr;
        current_dir_ = nullptr;
        selected_resource_ = nullptr;
        base_project_dir_ = nullptr;
        bread_crumb_data_.clear();
        return;
    }

    auto current_path = current_dir_ != nullptr ? current_dir_->global_path : std::string();

    update_navigation_path_ = true;

    directories_.clear();
    last_tree_item_rects_.clear();

    base_project_dir_ = ProcessDirectory("res://", nullptr);
    previous_directory_ = nullptr;
    current_dir_ = nullptr;
    selected_resource_ = nullptr;

    if(!current_path.empty() && directories_.contains(current_path))
        current_dir_ = directories_[current_path].get();
    else
        ChangeDirectory(base_project_dir_);

}

bool ResourcePanel::TryGetLastRenderedTreeItemRect(const std::string& local_path,
                                                   float* out_min_x,
                                                   float* out_min_y,
                                                   float* out_max_x,
                                                   float* out_max_y) const {
    const auto it = last_tree_item_rects_.find(local_path);
    if (it == last_tree_item_rects_.end()) {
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

}
