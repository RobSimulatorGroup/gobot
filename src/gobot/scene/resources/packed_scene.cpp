/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * This file is created by Qiqi Wu, 22-12-21
 * SPDX-License-Identifier: Apache-2.0
 */

#include "gobot/scene/resources/packed_scene.hpp"

#include <algorithm>
#include <limits>
#include <queue>
#include <unordered_map>
#include <unordered_set>
#include <utility>

#include "gobot/core/object.hpp"
#include "gobot/core/registration.hpp"
#include "gobot/log.hpp"
#include "gobot/scene/node.hpp"

namespace gobot {

struct PackedScene::InheritedPropertyCache {
    struct NodeEntry {
        std::string type;
        std::string name;
        std::unordered_map<std::string, Variant> properties;
    };

    struct DependencyVersion {
        Ref<PackedScene> scene;
        std::uint64_t revision = 0;
        const SceneState* state_ptr = nullptr;
        std::uint64_t state_revision = 0;
    };

    bool valid = false;
    std::uint64_t self_revision = 0;
    const SceneState* state_ptr = nullptr;
    std::uint64_t state_revision = 0;
    std::vector<DependencyVersion> dependencies;
    std::unordered_map<std::string, NodeEntry> nodes_by_path;

    static bool IsValid(const PackedScene& scene, const InheritedPropertyCache& cache);
    static void Build(
            const PackedScene& scene,
            InheritedPropertyCache& cache,
            std::unordered_set<const PackedScene*>& visiting);
};

namespace {

std::string CombineRelativePaths(const std::string& base_path, const std::string& sub_path) {
    if (base_path.empty() || base_path == ".") {
        return sub_path.empty() ? std::string(".") : sub_path;
    }
    if (sub_path.empty() || sub_path == ".") {
        return base_path;
    }
    return base_path + "/" + sub_path;
}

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

bool PackedScene::InheritedPropertyCache::IsValid(
        const PackedScene& scene,
        const InheritedPropertyCache& cache) {
    if (!cache.valid) {
        return false;
    }
    if (cache.self_revision != scene.GetRevision()) {
        return false;
    }
    const Ref<SceneState> state = scene.GetState();
    if (cache.state_ptr != state.Get()) {
        return false;
    }
    if (state.IsValid() && cache.state_revision != state->GetRevision()) {
        return false;
    }

    for (const auto& dep : cache.dependencies) {
        if (!dep.scene.IsValid()) {
            return false;
        }
        if (dep.scene->GetRevision() != dep.revision) {
            return false;
        }
        const Ref<SceneState> dep_state = dep.scene->GetState();
        if (dep_state.Get() != dep.state_ptr) {
            return false;
        }
        if (dep_state.IsValid() && dep_state->GetRevision() != dep.state_revision) {
            return false;
        }
    }
    return true;
}

void PackedScene::InheritedPropertyCache::Build(
        const PackedScene& scene,
        InheritedPropertyCache& cache,
        std::unordered_set<const PackedScene*>& visiting) {
    cache.valid = false;
    cache.dependencies.clear();
    cache.nodes_by_path.clear();

    const Ref<SceneState> state = scene.GetState();
    cache.self_revision = scene.GetRevision();
    cache.state_ptr = state.Get();
    cache.state_revision = state.IsValid() ? state->GetRevision() : 0;

    if (!state.IsValid() || state->GetNodeCount() == 0) {
        cache.valid = true;
        return;
    }

    if (!visiting.insert(&scene).second) {
        LOG_ERROR("Cyclic PackedScene dependency detected while resolving inherited properties.");
        return;
    }
    struct VisitingGuard {
        std::unordered_set<const PackedScene*>* set = nullptr;
        const PackedScene* key = nullptr;
        ~VisitingGuard() {
            if (set != nullptr) {
                set->erase(key);
            }
        }
    } visiting_guard{&visiting, &scene};

    const std::size_t node_count = state->GetNodeCount();
    std::vector<std::vector<std::size_t>> children(node_count);
    std::size_t root_index = node_count;
    std::size_t root_count = 0;

    for (std::size_t i = 0; i < node_count; ++i) {
        const SceneState::NodeData* node_data = state->GetNodeData(i);
        if (node_data == nullptr) {
            cache.valid = true;
            return;
        }
        if (node_data->parent == -1) {
            root_index = i;
            ++root_count;
        } else if (node_data->parent >= 0 && static_cast<std::size_t>(node_data->parent) < node_count) {
            children[static_cast<std::size_t>(node_data->parent)].push_back(i);
        } else {
            cache.valid = true;
            return;
        }
    }

    if (root_count != 1 || root_index >= node_count) {
        cache.valid = true;
        return;
    }

    std::unordered_set<const PackedScene*> recorded_dependencies;
    auto record_dependency = [&](const Ref<PackedScene>& dep_scene) {
        if (!dep_scene.IsValid() || !recorded_dependencies.insert(dep_scene.Get()).second) {
            return;
        }
        const Ref<SceneState> dep_state = dep_scene->GetState();
        cache.dependencies.push_back({
                dep_scene,
                dep_scene->GetRevision(),
                dep_state.Get(),
                dep_state.IsValid() ? dep_state->GetRevision() : 0});
    };

    std::vector<bool> visited(node_count, false);
    std::queue<std::pair<std::size_t, std::string>> pending;
    pending.emplace(root_index, ".");
    visited[root_index] = true;

    while (!pending.empty()) {
        const auto [node_idx, node_path] = std::move(pending.front());
        pending.pop();

        const SceneState::NodeData* node_data = state->GetNodeData(node_idx);
        if (node_data == nullptr) {
            continue;
        }

        if (node_data->instance.IsValid()) {
            const Ref<PackedScene> child_scene = node_data->instance;
            record_dependency(child_scene);

            InheritedPropertyCache child_cache;
            Build(*child_scene.Get(), child_cache, visiting);
            for (const auto& nested_dep : child_cache.dependencies) {
                record_dependency(nested_dep.scene);
            }

            for (const auto& [sub_path, sub_entry] : child_cache.nodes_by_path) {
                const std::string combined = CombineRelativePaths(node_path, sub_path);
                cache.nodes_by_path[combined] = sub_entry;
            }

            if (auto root_it = cache.nodes_by_path.find(node_path); root_it != cache.nodes_by_path.end()) {
                if (!node_data->name.empty()) {
                    root_it->second.name = node_data->name;
                }
                for (const auto& property : node_data->properties) {
                    root_it->second.properties[property.name] = property.value;
                }
            }

            for (const auto& property_override : node_data->overrides) {
                if (property_override.property.empty() || property_override.property == "name") {
                    continue;
                }
                NodePath normalized_override_target;
                if (!PackedScene::NormalizeOverrideTarget(property_override.target, &normalized_override_target)) {
                    continue;
                }
                const std::string combined = CombineRelativePaths(
                        node_path,
                        static_cast<std::string>(normalized_override_target));
                if (auto target_it = cache.nodes_by_path.find(combined);
                    target_it != cache.nodes_by_path.end()) {
                    const Type target_type = Type::get_by_name(target_it->second.type);
                    const PropertyInfo override_info =
                            GetPropertyInfoForType(target_type, property_override.property);
                    if (!override_info.instance_overridable) {
                        continue;
                    }
                    target_it->second.properties[property_override.property] = property_override.value;
                }
            }
        } else {
            NodeEntry entry;
            entry.type = node_data->type;
            entry.name = node_data->name;
            for (const auto& property : node_data->properties) {
                entry.properties[property.name] = property.value;
            }
            cache.nodes_by_path[node_path] = std::move(entry);
        }

        for (std::size_t child_idx : children[node_idx]) {
            if (visited[child_idx]) {
                continue;
            }
            visited[child_idx] = true;
            const SceneState::NodeData* child_data = state->GetNodeData(child_idx);
            if (child_data == nullptr) {
                continue;
            }
            pending.emplace(child_idx, CombineRelativePaths(node_path, child_data->name));
        }
    }

    cache.valid = true;
}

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
    ++revision_;
    return static_cast<int>(nodes_.size() - 1);
}

void SceneState::Clear() {
    nodes_.clear();
    ++revision_;
}

std::uint64_t SceneState::GetRevision() const noexcept {
    return revision_;
}


PackedScene::PackedScene() {
    state_ = Ref<SceneState>(gobot::Object::New<SceneState>());
}

PackedScene::~PackedScene() = default;

Ref<SceneState> PackedScene::GetState() const {
    return state_;
}

void PackedScene::SetState(const Ref<SceneState>& state) {
    ERR_FAIL_COND(!state.IsValid());
    state_ = state;
    inherited_property_cache_.reset();
    MarkChanged();
}

bool PackedScene::NormalizeOverrideTarget(const NodePath& target, NodePath* out_normalized) {
    if (target.IsEmpty() || target.IsAbsolute() || target.GetSubNameCount() > 0) {
        return false;
    }

    NodePath simplified = target.Simplified();
    if (simplified.IsEmpty() || simplified.IsAbsolute() || simplified.GetSubNameCount() > 0) {
        return false;
    }

    const std::vector<std::string> names = simplified.GetNames();
    if (names.empty()) {
        return false;
    }

    if (names.size() == 1 && names[0] == ".") {
        if (out_normalized != nullptr) {
            *out_normalized = NodePath(".");
        }
        return true;
    }

    for (const std::string& segment : names) {
        if (segment.empty() || segment == "." || segment == "..") {
            return false;
        }
    }

    if (out_normalized != nullptr) {
        *out_normalized = std::move(simplified);
    }
    return true;
}

const PackedScene::InheritedPropertyCache& PackedScene::EnsureInheritedPropertyCache() const {
    if (!inherited_property_cache_) {
        inherited_property_cache_ = std::make_unique<InheritedPropertyCache>();
    }
    if (!InheritedPropertyCache::IsValid(*this, *inherited_property_cache_)) {
        std::unordered_set<const PackedScene*> visiting;
        InheritedPropertyCache::Build(*this, *inherited_property_cache_, visiting);
    }
    return *inherited_property_cache_;
}

bool PackedScene::HasNodePath(const NodePath& target) const {
    NodePath normalized_target;
    if (!NormalizeOverrideTarget(target, &normalized_target)) {
        return false;
    }
    const InheritedPropertyCache& cache = EnsureInheritedPropertyCache();
    return cache.nodes_by_path.contains(static_cast<std::string>(normalized_target));
}

bool PackedScene::TryGetInheritedProperty(
        const NodePath& target,
        const std::string& property,
        Variant* out_value) const {
    if (out_value != nullptr) {
        *out_value = Variant();
    }
    if (property.empty()) {
        return false;
    }

    NodePath normalized_target;
    if (!NormalizeOverrideTarget(target, &normalized_target)) {
        return false;
    }

    auto& cache = const_cast<InheritedPropertyCache&>(EnsureInheritedPropertyCache());
    const auto node_it = cache.nodes_by_path.find(static_cast<std::string>(normalized_target));
    if (node_it == cache.nodes_by_path.end()) {
        return false;
    }

    InheritedPropertyCache::NodeEntry& entry = node_it->second;
    if (property == "name") {
        if (out_value != nullptr) {
            *out_value = Variant(entry.name);
        }
        return true;
    }

    if (const auto prop_it = entry.properties.find(property); prop_it != entry.properties.end()) {
        if (out_value != nullptr) {
            *out_value = prop_it->second;
        }
        return true;
    }

    const Type node_type = Type::get_by_name(entry.type);
    if (!node_type.is_valid()) {
        return false;
    }
    const Property reflected_property = node_type.get_property(property);
    if (!reflected_property.is_valid()) {
        return false;
    }

    Variant default_obj = node_type.create();
    bool converted = false;
    Node* temp_node = default_obj.convert<Node*>(&converted);
    if (!converted || temp_node == nullptr) {
        return false;
    }

    Variant default_value = temp_node->Get(property);
    Object::Delete(temp_node);
    if (!default_value.is_valid()) {
        return false;
    }

    entry.properties.emplace(property, default_value);
    if (out_value != nullptr) {
        *out_value = std::move(default_value);
    }
    return true;
}

Variant PackedScene::GetInheritedProperty(
        const NodePath& target,
        const std::string& property) const {
    Variant inherited;
    TryGetInheritedProperty(target, property, &inherited);
    return inherited;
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
            if (node_data.instance.IsValid()) {
                node_data.overrides = node->GetPropertyOverrides();
            }
        }

        const bool is_authored_instance = !expand_instances && node_data.instance.IsValid();
        const NodePath self_target(".");

        auto type = Object::GetDerivedTypeByInstance(Instance(node));
        for (auto& prop : type.get_properties()) {
            if (prop.is_readonly()) {
                continue;
            }

            const std::string property_name = prop.get_name().data();
            if (property_name == "name") {
                continue;
            }

            // While .jscn remains v3 during P1.1, legacy instance-root properties stay populated
            // unless explicitly authored via a "." override. P1.2 removes legacy root properties
            // on scene instances when .jscn v4 and command-backed override authoring land.
            if (is_authored_instance && node->HasPropertyOverride(self_target, property_name)) {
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
        if (is_authored_instance) {
            return node_index;
        }

        for (std::size_t i = 0; i < node->GetChildCount(); ++i) {
            pack_node_ref(node->GetChild(static_cast<int>(i)), node_index, pack_node_ref);
        }

        return node_index;
    };

    pack_node(root, -1, pack_node);
    inherited_property_cache_.reset();
    MarkChanged();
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
            // If node_data->instance's own root was itself a nested scene instance, its inner
            // overrides are already applied to the instantiated subtree and belong to the inner
            // scene, not to this outer instance node.
            node->scene_instance_overrides_.reset();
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

        if (node_data->instance.IsValid() && !node_data->overrides.empty()) {
            struct TargetOverrideGroup {
                NodePath target;
                std::vector<PropertyOverride> overrides;
            };
            std::vector<TargetOverrideGroup> groups;
            std::unordered_map<std::string, std::size_t> group_indices;

            for (const auto& raw_override : node_data->overrides) {
                if (raw_override.property.empty() || raw_override.property == "name") {
                    LOG_WARN("Ignoring invalid property override '{}' on scene instance '{}'.",
                             raw_override.property,
                             node->GetName());
                    continue;
                }
                NodePath normalized_target;
                if (!NormalizeOverrideTarget(raw_override.target, &normalized_target)) {
                    LOG_WARN("Ignoring property override '{}' with invalid target '{}' on scene instance '{}'.",
                             raw_override.property,
                             raw_override.target,
                             node->GetName());
                    continue;
                }

                const std::string target_key = static_cast<std::string>(normalized_target);
                auto [it, inserted] = group_indices.emplace(target_key, groups.size());
                if (inserted) {
                    groups.push_back({normalized_target, {}});
                }
                auto& target_overrides = groups[it->second].overrides;
                auto existing = std::find_if(
                        target_overrides.begin(),
                        target_overrides.end(),
                        [&](const PropertyOverride& candidate) {
                            return candidate.property == raw_override.property;
                        });
                if (existing != target_overrides.end()) {
                    existing->value = raw_override.value;
                } else {
                    target_overrides.push_back({normalized_target, raw_override.property, raw_override.value});
                }
            }

            for (const auto& group : groups) {
                Node* target_node = node->GetNodeOrNull(group.target);
                if (target_node == nullptr) {
                    for (const auto& property_override : group.overrides) {
                        LOG_WARN("Preserving unresolved property override '{}' on missing target '{}' in scene instance '{}'.",
                                 property_override.property,
                                 group.target,
                                 node->GetName());
                        node->StorePropertyOverrideRecord(
                                group.target,
                                property_override.property,
                                property_override.value);
                    }
                    continue;
                }

                const Type target_type = Object::GetDerivedTypeByInstance(Instance(target_node));
                std::vector<SceneState::PropertyData> applicable_properties;
                std::unordered_set<std::string> applicable_names;
                applicable_properties.reserve(group.overrides.size());
                int min_applied_priority = std::numeric_limits<int>::max();
                bool any_non_deferred_applied = false;

                for (const auto& property_override : group.overrides) {
                    const Property reflected_property = target_type.get_property(property_override.property);
                    PropertyInfo property_info;
                    if (reflected_property.is_valid()) {
                        const Variant metadata = reflected_property.get_metadata(PROPERTY_INFO_KEY);
                        if (metadata.is_valid()) {
                            property_info = metadata.get_value<PropertyInfo>();
                        }
                    }
                    USING_ENUM_BITWISE_OPERATORS;
                    if (!reflected_property.is_valid() ||
                        reflected_property.is_readonly() ||
                        !static_cast<bool>(property_info.usage & PropertyUsageFlags::Storage) ||
                        !property_info.instance_overridable) {
                        LOG_WARN("Preserving unresolved property override '{}' on target '{}' (type '{}') in scene instance '{}': property is missing, not writable, or not overridable.",
                                 property_override.property,
                                 group.target,
                                 target_node->GetClassStringName(),
                                 node->GetName());
                        node->StorePropertyOverrideRecord(
                                group.target,
                                property_override.property,
                                property_override.value);
                        continue;
                    }

                    Variant stored_value = property_override.value;
                    const Type property_type = reflected_property.get_type();
                    if (stored_value.is_valid() &&
                        property_type.is_valid() &&
                        stored_value.get_type() != property_type) {
                        Variant converted = stored_value;
                        if (converted.convert(property_type)) {
                            stored_value = std::move(converted);
                        }
                    }

                    if (!target_node->ValidatePropertyValue(property_override.property, stored_value, nullptr)) {
                        LOG_WARN("Preserving rejected property override '{}' on target '{}' (type '{}') in scene instance '{}': value is not valid for target node.",
                                 property_override.property,
                                 group.target,
                                 target_node->GetClassStringName(),
                                 node->GetName());
                        node->StorePropertyOverrideRecord(
                                group.target,
                                property_override.property,
                                property_override.value);
                        continue;
                    }

                    applicable_names.insert(property_override.property);
                    if (!property_info.deferred_restore) {
                        any_non_deferred_applied = true;
                        min_applied_priority = std::min(min_applied_priority, property_info.restore_priority);
                    }
                    applicable_properties.push_back({property_override.property, std::move(stored_value)});
                }

                if (!applicable_properties.empty()) {
                    std::vector<SceneState::PropertyData> properties_to_apply = applicable_properties;
                    if (any_non_deferred_applied) {
                        USING_ENUM_BITWISE_OPERATORS;
                        for (const auto& reflected : target_type.get_properties()) {
                            if (reflected.is_readonly()) {
                                continue;
                            }
                            const std::string dep_name = reflected.get_name().data();
                            if (dep_name == "name" || applicable_names.contains(dep_name)) {
                                continue;
                            }
                            const PropertyInfo dep_info = GetPropertyInfoForType(target_type, dep_name);
                            if (!static_cast<bool>(dep_info.usage & PropertyUsageFlags::Storage) ||
                                !dep_info.instance_overridable) {
                                continue;
                            }
                            if (dep_info.deferred_restore || dep_info.restore_priority <= min_applied_priority) {
                                continue;
                            }
                            Variant inherited_dep;
                            if (node_data->instance->TryGetInheritedProperty(group.target, dep_name, &inherited_dep) &&
                                inherited_dep.is_valid()) {
                                properties_to_apply.push_back({dep_name, std::move(inherited_dep)});
                            }
                        }
                    }

                    std::string failed_override_name;
                    if (!ApplyNodeProperties(
                            target_node,
                            properties_to_apply,
                            &deferred_properties,
                            &failed_override_name)) {
                        LOG_ERROR("Failed to restore property override '{}' on target '{}' (type '{}') in scene instance '{}'.",
                                  failed_override_name,
                                  group.target,
                                  target_node->GetClassStringName(),
                                  node->GetName());
                        cleanup();
                        Object::Delete(node);
                        return nullptr;
                    }

                    for (const auto& applied : applicable_properties) {
                        node->StorePropertyOverrideRecord(group.target, applied.name, applied.value);
                    }
                }
            }
        } else if (!node_data->instance.IsValid() && !node_data->overrides.empty()) {
            LOG_WARN("Ignoring {} property override(s) on non-instance node '{}'.",
                     node_data->overrides.size(),
                     node_data->name);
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
