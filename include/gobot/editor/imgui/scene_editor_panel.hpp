/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * This file is created by Qiqi Wu, 23-3-20
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cstddef>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "gobot/core/object_id.hpp"
#include "gobot/editor/scene_authoring.hpp"
#include "gobot/scene/imgui_window.hpp"

class ImGuiTextFilter;

namespace gobot {

struct SceneTreeNodeDisplayInfo {
    bool is_instance_root{false};
    bool is_outermost_instance_root{false};
    bool is_inherited{false};
    bool is_inside_instance{false};
    bool is_local_child{false};
    std::size_t direct_override_count{0};
    std::size_t subtree_override_count{0};
    std::size_t unresolved_override_count{0};
    std::size_t rejected_override_count{0};
    std::size_t direct_rejected_override_count{0};
    std::size_t unresolved_attachment_count{0};
    std::string source_scene_path;
    std::string relative_override_path;
    std::string enclosing_instance_name;
    std::vector<std::string> override_summaries;
    std::vector<std::string> warning_summaries;
};

enum class SceneTreeBadgeKind {
    Local,
    Override,
    Warning,
};

struct SceneTreeBadgeSpec {
    SceneTreeBadgeKind kind{SceneTreeBadgeKind::Local};
    std::string icon;
    std::string text;
    std::string tooltip_title;
    std::vector<std::string> tooltip_lines;
    std::string tooltip_footer;
};

struct SceneTreeRowLayoutInput {
    float name_start_x{0.0f};
    float row_end_x{0.0f};
    float full_name_width{0.0f};
    float min_name_width{36.0f};
    float item_spacing_x{4.0f};
    float badge_spacing_x{4.0f};
    float button_width{20.0f};
    float button_spacing_x{4.0f};
    bool has_script_button{false};
    bool has_open_instance_button{false};
    bool has_visibility_button{false};
    std::vector<SceneTreeBadgeKind> badge_kinds;
    std::vector<float> badge_widths;
};

struct SceneTreeFilterPlan {
    enum class Mode {
        All,
        NameSubstring,
        Group,
        Type,
    };

    Mode mode{Mode::All};
    std::string argument;
};

struct SceneTreeRowLayout {
    float script_button_x{0.0f};
    float open_instance_button_x{0.0f};
    float visibility_button_x{0.0f};
    float actions_left_x{0.0f};
    float content_max_x{0.0f};
    float badges_left_x{0.0f};
    float name_max_x{0.0f};
    float name_width{0.0f};
    float content_end_x{0.0f};
    bool name_truncated{false};
    std::vector<std::size_t> visible_badge_indices;
    std::vector<float> visible_badge_xs;
};

class GOBOT_EXPORT SceneEditorPanel : public ImGuiWindow {
public:
    SceneEditorPanel();

    ~SceneEditorPanel() override;

    void OnImGuiContent() override;

    bool DrawNode(Node* node);

    bool TryGetLastRenderedNodeRowRect(ObjectID node_id,
                                       float* out_min_x,
                                       float* out_min_y,
                                       float* out_max_x,
                                       float* out_max_y) const;

    bool TryGetLastRenderedNodeRowLayout(ObjectID node_id,
                                         SceneTreeRowLayout* out_layout) const;

    [[nodiscard]] const std::string& GetLastReadOnlyBannerText() const noexcept {
        return last_read_only_banner_text_;
    }

    [[nodiscard]] float GetLastReadOnlyBannerOverflowX() const noexcept {
        return last_read_only_banner_overflow_x_;
    }

    [[nodiscard]] bool IsNodeContextPopupOpen() const { return node_context_popup_open_; }

    [[nodiscard]] ObjectID GetInlineRenameNodeId() const { return double_clicked_id_; }

    void BeginInlineRename(const Node* node);

    void ClearInlineRename();

    void ClearTransientNodeReferences();

    [[nodiscard]] bool HasTransientNodeReferences() const;

    static SceneTreeFilterPlan ParseFilterQuery(std::string_view filter_query);

    static std::vector<Node*> CollectDirectFilterMatches(const Node* scene_root,
                                                         std::string_view filter_query);

    static bool NodeOrDescendantMatchesFilter(const Node* node,
                                              std::string_view filter_query,
                                              const Node* scope_root = nullptr);

    static SceneTreeNodeDisplayInfo DescribeNode(const Node* node, const Node* scene_root);

    static std::vector<SceneTreeBadgeSpec> BuildNodeBadges(const SceneTreeNodeDisplayInfo& display_info,
                                                           bool scene_tree_read_only);

    static SceneTreeRowLayout ComputeNodeRowLayout(const SceneTreeRowLayoutInput& input);

    // Compute the horizontal scroll target to reveal a selected row without jittering
    // already-visible rows. Returns true if horizontal scroll should be updated.
    static bool ComputeRevealScrollTargetX(float arrow_content_x,
                                           float reveal_right_x,
                                           float current_scroll_x,
                                           float visible_width,
                                           float left_margin,
                                           float* out_target_scroll_x);

    static bool CanRenameNode(const Node* node, const Node* scene_root, bool scene_tree_read_only);

    static bool CanAddChildToNode(const Node* node, const Node* scene_root, bool scene_tree_read_only);

    static bool CanDeleteNode(const Node* node, const Node* scene_root, bool scene_tree_read_only);

    static bool CanDragNode(const Node* node, const Node* scene_root, bool scene_tree_read_only);

    static bool CanReparentNode(const Node* node,
                                const Node* new_parent,
                                const Node* scene_root,
                                bool scene_tree_read_only);

    static bool CanFlattenSceneInstance(const Node* node,
                                        const Node* scene_root,
                                        bool scene_tree_read_only);

    bool FlattenSceneInstance(Node* node);

private:
    Node* GetAddChildTarget(Node* scene_root) const;

    void RequestOpenAddChildDialog(Node* parent);

    void DrawAddChildDialog();

    bool CreateSelectedAddNode();

    void RequestOpenAttachScriptDialog(Node* node);

    void DrawAttachScriptDialog();

    bool AttachSelectedScript();

    bool IsSceneInstanceNode(Node* node) const;

    bool CanDeleteNode(Node* node) const;

    bool DeleteNode(Node* node);

    bool AttachScript(Node* node);

    bool AttachScript(Node* node, const std::string& script_path);

    bool AcceptResourceDropOnNode(Node* node);

    bool DetachScript(Node* node);

    void RequestOpenSceneInstance(const std::string& path);

    void RequestOpenScript(const std::string& path);

    void FlushPendingSceneInstanceOpen();

    void FlushPendingScriptOpen();

    void FlushPendingDropAction();

    void FlushPendingFlattenAction();

    void DrawFlattenConfirmDialog();

    void RequestOpenReplaceInstanceDialog(Node* node);

    void DrawReplaceInstanceDialog();

    void RequestOpenSaveBranchDialog(Node* node);

    void DrawSaveBranchDialog();

    struct PendingDropAction {
        enum class Kind {
            None,
            AttachScript,
            AddSceneInstance,
            ReplaceSceneInstance,
            AddMeshInstance,
            ApplyMaterial,
            ImportRobotModel,
            ReparentNode
        };
        Kind kind{Kind::None};
        ObjectID target_node_id{};
        ObjectID source_node_id{};
        std::string resource_path;
    };

    ImGuiTextFilter* filter_{nullptr};
    PendingDropAction pending_drop_action_;
    ObjectID pending_flatten_node_id_{};
    ObjectID confirm_flatten_node_id_{};
    FlattenSceneInstancePreview confirm_flatten_preview_{};
    bool open_flatten_confirm_dialog_{false};
    ObjectID replace_instance_node_id_{};
    bool open_replace_instance_dialog_{false};
    std::string replace_instance_search_;
    std::vector<std::string> replace_instance_candidates_;
    std::string replace_instance_selected_path_;
    ObjectID save_branch_node_id_{};
    bool open_save_branch_dialog_{false};
    std::string save_branch_target_path_;
    SaveBranchAsSceneOptions save_branch_options_{};
    ObjectID double_clicked_id_{};
    std::string rename_buffer_;
    bool rename_focus_pending_{false};
    Node* current_{nullptr};
    ObjectID add_child_parent_id_{};
    std::string pending_open_scene_instance_path_;
    std::string pending_open_script_path_;
    bool open_add_child_dialog_{false};
    std::string add_node_search_;
    std::string selected_add_node_id_;
    ObjectID attach_script_node_id_{};
    bool open_attach_script_dialog_{false};
    bool attach_script_create_new_{true};
    bool attach_script_template_enabled_{true};
    std::string attach_script_path_;
    std::string attach_script_search_;
    std::string attach_selected_script_path_;
    std::vector<std::string> attach_script_candidates_;
    bool select_up_;
    bool select_down_;
    ObjectID last_revealed_selected_id_{};
    Node* pending_reveal_node_{nullptr};
    ObjectID selection_anchor_id_{};
    ObjectID pending_plain_release_id_{};
    struct RowRect {
        float min_x{0.0f};
        float min_y{0.0f};
        float max_x{0.0f};
        float max_y{0.0f};
    };

    std::vector<ObjectID> prev_visible_row_ids_;
    std::vector<ObjectID> visible_row_ids_;
    std::unordered_map<ObjectID, RowRect> last_row_rects_;
    std::unordered_map<ObjectID, SceneTreeRowLayout> last_row_layouts_;
    SceneTreeFilterPlan active_filter_plan_{};
    std::unordered_set<ObjectID> active_filter_direct_match_ids_;
    std::unordered_set<ObjectID> active_filter_visible_ids_;
    bool node_context_popup_open_{false};
    float tree_viewport_right_content_x_{0.0f};
    float frame_max_content_right_x_{0.0f};
    float last_tree_content_right_x_{0.0f};
    std::string last_read_only_banner_text_;
    float last_read_only_banner_overflow_x_{0.0f};

};


}
