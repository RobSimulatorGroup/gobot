/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <memory>
#include <string>
#include <unordered_map>

#include "gobot/core/object_id.hpp"
#include "gobot/editor/property_inspector/editor_property_builtin.hpp"
#include "gobot/editor/property_inspector/variant_cache.hpp"

namespace gobot {

class Editor;
class Node;
class Resource;
class SceneCommandStack;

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
    ~EditorPropertyResource() override;

    void OnImGuiContent() override;

    void End() override;

    static ResourceSharingInfo InspectResourceSharing(const Resource* resource,
                                                      const Node* owner_node,
                                                      const std::string& owner_property,
                                                      const Node* scene_root,
                                                      const SceneCommandStack* command_stack = nullptr);

    static ResourceSharingInfo InspectRuntimeResourceSharing(const Resource* resource,
                                                             const Editor* editor);

    static bool CanMakeUnique(const PropertyDataModel* property_data_model);

    static bool MakeUnique(PropertyDataModel* property_data_model);

    static bool ClearResource(PropertyDataModel* property_data_model);

    static std::vector<std::string> GetVisibleNestedPropertyNames(const Resource* resource);

private:
    struct NestedEditorEntry {
        ImGuiNode* editor{nullptr};
        bool lock_subfields{false};
        std::string lock_reason;
        bool runtime_mode{false};
    };

    void ClearNestedEditorCache();

    void RenderNestedResourceInspector(Resource* resource, const ResourceSharingInfo& sharing);

    ObjectID nested_resource_id_{};
    Variant nested_resource_variant_;
    std::unique_ptr<VariantCache> nested_variant_cache_;
    std::unordered_map<std::string, NestedEditorEntry> nested_editors_;
    Type nested_defaults_type_{Type::get<void>()};
    std::unordered_map<std::string, Variant> nested_default_values_;
};

}
