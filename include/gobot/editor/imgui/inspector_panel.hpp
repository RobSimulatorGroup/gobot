/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * This file is created by Qiqi Wu, 23-3-20
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <string>
#include <vector>

#include "gobot/core/object_id.hpp"
#include "gobot/scene/imgui_window.hpp"

class ImGuiTextFilter;

namespace gobot {

class EditorInspector;
class Node;

class GOBOT_EXPORT InspectorPanel : public ImGuiWindow {
    GOBCLASS(InspectorPanel, ImGuiWindow)
public:
    InspectorPanel();

    ~InspectorPanel() override;

    void OnImGuiContent() override;

    void End() override;

    void ClearInspectedNodes();

    void SyncSelection(const std::vector<Node*>& selected_nodes);

    void RequestOpenReplaceInstanceDialog(Node* node);

    [[nodiscard]] const std::vector<ObjectID>& GetInspectedNodeIds() const { return inspected_node_ids_; }

    [[nodiscard]] EditorInspector* GetEditorInspector() const { return editor_inspector_; }

    bool TryGetLastProvenanceDropRect(float* out_min_x,
                                      float* out_min_y,
                                      float* out_max_x,
                                      float* out_max_y) const;

private:
    void RebuildInspector(const std::vector<Node*>& selected_nodes);

    void DrawReplaceInstanceDialog();

    std::vector<ObjectID> inspected_node_ids_;
    std::vector<Type> inspected_node_types_;

    ImGuiTextFilter* filter_;

    EditorInspector* editor_inspector_{nullptr};

    std::string pending_open_source_scene_path_;
    ObjectID pending_replace_instance_node_id_{};
    std::string pending_replace_scene_path_;
    ObjectID replace_dialog_node_id_{};
    bool open_replace_dialog_{false};
    std::string replace_dialog_search_;
    std::vector<std::string> replace_dialog_candidates_;
    std::string replace_dialog_selected_path_;
    bool has_last_provenance_drop_rect_{false};
    float last_provenance_drop_min_x_{0.0f};
    float last_provenance_drop_min_y_{0.0f};
    float last_provenance_drop_max_x_{0.0f};
    float last_provenance_drop_max_y_{0.0f};
};


}
