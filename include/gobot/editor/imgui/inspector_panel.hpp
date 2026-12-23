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

    [[nodiscard]] const std::vector<ObjectID>& GetInspectedNodeIds() const { return inspected_node_ids_; }

    [[nodiscard]] EditorInspector* GetEditorInspector() const { return editor_inspector_; }

private:
    void RebuildInspector(const std::vector<Node*>& selected_nodes);

    std::vector<ObjectID> inspected_node_ids_;
    std::vector<Type> inspected_node_types_;

    ImGuiTextFilter* filter_;

    EditorInspector* editor_inspector_{nullptr};

    std::string pending_open_source_scene_path_;
};


}
