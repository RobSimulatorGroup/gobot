/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <string>
#include <unordered_map>

#include "gobot/editor/property_inspector/editor_property_builtin.hpp"

namespace gobot {

class Editor;
class Node;
class Resource;

struct ResourceSharingInfo {
    bool is_shared{false};
    bool is_external{false};
    bool is_inherited_without_override{false};
    bool is_referenced_by_source_scene{false};
    bool is_referenced_elsewhere_in_scene{false};
    std::string reason;
};

class GOBOT_EXPORT EditorPropertyResource : public EditorBuiltInProperty {
    GOBCLASS(EditorPropertyResource, EditorBuiltInProperty)
public:
    using EditorBuiltInProperty::EditorBuiltInProperty;

    void OnImGuiContent() override;

    void End() override;

    static ResourceSharingInfo InspectResourceSharing(const Resource* resource,
                                                      const Node* owner_node,
                                                      const std::string& owner_property,
                                                      const Node* scene_root);

    static ResourceSharingInfo InspectRuntimeResourceSharing(const Resource* resource,
                                                             const Editor* editor);

    static bool CanMakeUnique(const PropertyDataModel* property_data_model);

    static bool MakeUnique(PropertyDataModel* property_data_model);

    static bool ClearResource(PropertyDataModel* property_data_model);

private:
    Type nested_defaults_type_{Type::get<void>()};
    std::unordered_map<std::string, Variant> nested_default_values_;
};

}
