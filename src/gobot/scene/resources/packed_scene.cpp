/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * This file is created by Qiqi Wu, 22-12-21
 * SPDX-License-Identifier: Apache-2.0
 */

#include "gobot/scene/resources/packed_scene.hpp"

#include <algorithm>
#include <utility>

#include "gobot/core/object.hpp"
#include "gobot/core/registration.hpp"
#include "gobot/log.hpp"
#include "gobot/scene/node.hpp"

namespace gobot {
namespace {

PropertyInfo GetPropertyInfoForType(const Type& type, const std::string& property_name) {
    PropertyInfo property_info;
    if (!type.is_valid()) {
        return property_info;
    }

    const Property property = type.get_property(property_name);
    if (!property.is_valid()) {
        return property_info;
    }

    const Variant property_metadata = property.get_metadata(PROPERTY_INFO_KEY);
    if (property_metadata.is_valid()) {
        property_info = property_metadata.get_value<PropertyInfo>();
    }
    return property_info;
}

struct ResolvedPropertyData {
    const SceneState::PropertyData* property = nullptr;
    PropertyInfo info;
};

bool ApplyNodeProperties(
        Node* node,
        const std::vector<SceneState::PropertyData>& source_properties,
        std::vector<std::pair<Node*, SceneState::PropertyData>>* deferred_properties,
        std::string* failed_property_name) {
    const Type node_type = Object::GetDerivedTypeByInstance(Instance(node));
    std::vector<ResolvedPropertyData> ordered_properties;
    ordered_properties.reserve(source_properties.size());
    for (const auto& property : source_properties) {
        ordered_properties.push_back({&property, GetPropertyInfoForType(node_type, property.name)});
    }
    std::stable_sort(ordered_properties.begin(),
                     ordered_properties.end(),
                     [](const ResolvedPropertyData& lhs, const ResolvedPropertyData& rhs) {
                         return lhs.info.restore_priority < rhs.info.restore_priority;
                     });

    for (const auto& entry : ordered_properties) {
        const SceneState::PropertyData& property = *entry.property;
        if (entry.info.deferred_restore && deferred_properties != nullptr) {
            deferred_properties->emplace_back(node, property);
            continue;
        }

        if (!node->Set(property.name, property.value)) {
            if (failed_property_name != nullptr) {
                *failed_property_name = property.name;
            }
            return false;
        }
    }
    return true;
}

} // namespace

std::size_t SceneState::GetNodeCount() const {
    return nodes_.size();
}

const SceneState::NodeData* SceneState::GetNodeData(std::size_t idx) const {
    if (idx >= nodes_.size()) {
        return nullptr;
    }

    return &nodes_[idx];
}

Ref<PackedScene> SceneState::GetNodeInstance(std::size_t idx) const {
    if (idx >= nodes_.size()) {
        return {};
    }

    return nodes_[idx].instance;
}

int SceneState::AddNode(const NodeData& node) {
    nodes_.push_back(node);
    return static_cast<int>(nodes_.size() - 1);
}

void SceneState::Clear() {
    nodes_.clear();
}


PackedScene::PackedScene() {
    state_ = Ref<SceneState>(gobot::Object::New<SceneState>());
}

Ref<SceneState> PackedScene::GetState() const {
    return state_;
}

void PackedScene::SetState(const Ref<SceneState>& state) {
    ERR_FAIL_COND(!state.IsValid());
    state_ = state;
    MarkChanged();
}

bool PackedScene::Pack(Node* root, PackMode mode) {
    if (root == nullptr) {
        return false;
    }

    state_->Clear();

    const bool expand_instances = (mode == PackMode::ExpandInstances);

    auto pack_node = [this, expand_instances](Node* node, int parent, auto&& pack_node_ref) -> int {
        SceneState::NodeData node_data;
        node_data.type = node->GetClassStringName();
        node_data.name = node->GetName();
        node_data.parent = parent;
        if (!expand_instances) {
            node_data.instance = node->GetSceneInstance();
        }

        auto type = Object::GetDerivedTypeByInstance(Instance(node));
        for (auto& prop : type.get_properties()) {
            if (prop.is_readonly()) {
                continue;
            }

            const std::string property_name = prop.get_name().data();
            if (property_name == "name") {
                continue;
            }

            PropertyInfo property_info;
            auto property_metadata = prop.get_metadata(PROPERTY_INFO_KEY);
            if (property_metadata.is_valid()) {
                property_info = property_metadata.get_value<PropertyInfo>();
            }

            USING_ENUM_BITWISE_OPERATORS;
            if (static_cast<bool>(property_info.usage & PropertyUsageFlags::Storage)) {
                Variant serialized_value;
                const PropertySerializationAction action =
                        node->ResolveSerializedProperty(property_name, &serialized_value);
                if (action == PropertySerializationAction::Skip) {
                    continue;
                }
                if (action == PropertySerializationAction::Override) {
                    node_data.properties.push_back({property_name, std::move(serialized_value)});
                } else {
                    node_data.properties.push_back({property_name, node->Get(property_name)});
                }
            }
        }

        const int node_index = state_->AddNode(node_data);
        if (!expand_instances && node_data.instance.IsValid()) {
            return node_index;
        }

        for (std::size_t i = 0; i < node->GetChildCount(); ++i) {
            pack_node_ref(node->GetChild(static_cast<int>(i)), node_index, pack_node_ref);
        }

        return node_index;
    };

    pack_node(root, -1, pack_node);
    return true;
}

Node* PackedScene::Instantiate() const {
    if (!state_.IsValid() || state_->GetNodeCount() == 0) {
        LOG_ERROR("PackedScene instantiate failed: empty or invalid SceneState.");
        return nullptr;
    }

    std::vector<Node*> nodes;
    nodes.reserve(state_->GetNodeCount());
    std::vector<std::pair<Node*, SceneState::PropertyData>> deferred_properties;

    auto cleanup = [&nodes]() {
        std::vector<Node*> roots;
        roots.reserve(nodes.size());
        for (Node* node : nodes) {
            if (node != nullptr && node->GetParent() == nullptr) {
                roots.push_back(node);
            }
        }
        for (Node* root : roots) {
            Object::Delete(root);
        }
    };

    int root_index = -1;
    for (std::size_t i = 0; i < state_->GetNodeCount(); ++i) {
        const SceneState::NodeData* node_data = state_->GetNodeData(i);
        if (node_data == nullptr) {
            LOG_ERROR("PackedScene instantiate failed: missing node data at index {}.", i);
            cleanup();
            return nullptr;
        }

        Node* node = nullptr;
        if (node_data->instance.IsValid()) {
            node = node_data->instance->Instantiate();
            if (node == nullptr) {
                LOG_ERROR("PackedScene instantiate failed: cannot instantiate node '{}' from scene instance at index {}.",
                          node_data->name, i);
                cleanup();
                return nullptr;
            }
            node->SetSceneInstance(node_data->instance);
        } else {
            Type node_type = Type::get_by_name(node_data->type);
            if (!node_type.is_valid()) {
                LOG_ERROR("PackedScene instantiate failed: unknown node type '{}' at index {}.",
                          node_data->type, i);
                cleanup();
                return nullptr;
            }

            Variant new_obj = node_type.create();
            bool success = false;
            node = new_obj.convert<Node*>(&success);
            if (!success || node == nullptr) {
                LOG_ERROR("PackedScene instantiate failed: cannot create node '{}' of type '{}' at index {}.",
                          node_data->name, node_data->type, i);
                cleanup();
                return nullptr;
            }
        }

        if (!node_data->name.empty()) {
            node->SetName(node_data->name);
        }

        std::string failed_property_name;
        if (!ApplyNodeProperties(node, node_data->properties, &deferred_properties, &failed_property_name)) {
            LOG_ERROR("Failed to restore property '{}' on node '{}' of type '{}'.",
                      failed_property_name,
                      node_data->name,
                      node_data->type);
            LOG_ERROR("PackedScene instantiate aborted at node index {} while restoring property '{}'.",
                      i,
                      failed_property_name);
            cleanup();
            Object::Delete(node);
            return nullptr;
        }

        if (node_data->parent == -1) {
            if (root_index != -1) {
                LOG_ERROR("PackedScene instantiate failed: multiple root nodes, existing root index {}, duplicate index {}.",
                          root_index, i);
                cleanup();
                Object::Delete(node);
                return nullptr;
            }
            root_index = static_cast<int>(i);
        }

        nodes.push_back(node);
    }

    if (root_index == -1) {
        LOG_ERROR("PackedScene instantiate failed: no root node.");
        cleanup();
        return nullptr;
    }

    for (std::size_t i = 0; i < state_->GetNodeCount(); ++i) {
        const SceneState::NodeData* node_data = state_->GetNodeData(i);
        if (node_data->parent == -1) {
            continue;
        }

        if (node_data->parent < 0 || static_cast<std::size_t>(node_data->parent) >= nodes.size()) {
            LOG_ERROR("PackedScene instantiate failed: node index {} has invalid parent index {}.",
                      i, node_data->parent);
            cleanup();
            return nullptr;
        }

        nodes[static_cast<std::size_t>(node_data->parent)]->AddChild(nodes[i]);
    }

    for (const auto& [node, property] : deferred_properties) {
        if (!node->Set(property.name, property.value)) {
            LOG_ERROR("Failed to restore deferred property '{}' on node '{}' of type '{}'.",
                      property.name,
                      node->GetName(),
                      node->GetClassStringName());
            cleanup();
            return nullptr;
        }
    }

    return nodes[static_cast<std::size_t>(root_index)];
}

} 

GOBOT_REGISTRATION {

    QuickEnumeration_<PackedScene::PackMode>("PackedScenePackMode");

    Class_<SceneState>("SceneState")
            .constructor()(CtorAsRawPtr)
            .method("get_node_count", &SceneState::GetNodeCount);

    Class_<PackedScene>("PackedScene")
            .constructor()(CtorAsRawPtr)
            .property_readonly("state", &PackedScene::GetState)
            .method("pack", &PackedScene::Pack)(
                    rttr::default_arguments(PackedScene::PackMode::Authoring))
            .method("instantiate", &PackedScene::Instantiate);

};
