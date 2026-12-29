/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * This file is created by Qiqi Wu, 22-12-21
 * SPDX-License-Identifier: Apache-2.0
 */

#include "gobot/scene/resources/packed_scene.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <queue>
#include <sstream>
#include <unordered_map>
#include <unordered_set>
#include <utility>

#include "gobot/core/config/project_setting.hpp"
#include "gobot/core/io/resource_saver.hpp"
#include "gobot/core/io/scene_document_migration.hpp"
#include "gobot/core/io/variant_serializer.hpp"
#include "gobot/core/math/math_defs.hpp"
#include "gobot/core/object.hpp"
#include "gobot/core/registration.hpp"
#include "gobot/core/string_utils.hpp"
#include "gobot/log.hpp"
#include "gobot/scene/node.hpp"
#include "gobot/scene/scene_identity.hpp"

namespace gobot {

struct PackedScene::InheritedPropertyCache {
    struct NodeEntry {
        std::string type;
        std::string name;
        std::unordered_map<std::string, Variant> authored_properties;
        std::unordered_set<std::string> explicitly_authored_properties;
        std::unordered_map<std::string, Variant> effective_properties;
        bool effective_coupled_resolved = false;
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
    static void EnsureEffectiveCoupledProperties(NodeEntry& entry);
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

bool ComparePropertyRestoreOrder(const PropertyInfo& lhs, const PropertyInfo& rhs) {
    if (lhs.deferred_restore != rhs.deferred_restore) {
        return !lhs.deferred_restore && rhs.deferred_restore;
    }
    return lhs.restore_priority < rhs.restore_priority;
}

std::vector<std::string> CollectExplicitDependentProperties(
        const Node* target_node,
        const std::unordered_set<std::string>& applicable_names) {
    std::vector<std::string> explicit_dependents;
    if (target_node == nullptr || applicable_names.empty()) {
        return explicit_dependents;
    }

    std::queue<std::string> pending_triggers;
    std::unordered_set<std::string> visited_triggers;
    std::unordered_set<std::string> seen_dependents;
    for (const auto& prop_name : applicable_names) {
        if (!prop_name.empty() && visited_triggers.insert(prop_name).second) {
            pending_triggers.push(prop_name);
        }
    }

    while (!pending_triggers.empty()) {
        const std::string current = std::move(pending_triggers.front());
        pending_triggers.pop();
        std::vector<std::string> dependents;
        target_node->CollectDependentProperties(current, &dependents);
        for (const auto& dep : dependents) {
            if (dep.empty() || dep == "name") {
                continue;
            }
            if (!applicable_names.contains(dep) && seen_dependents.insert(dep).second) {
                explicit_dependents.push_back(dep);
            }
            if (visited_triggers.insert(dep).second) {
                pending_triggers.push(dep);
            }
        }
    }

    return explicit_dependents;
}

struct ResolvedPropertyData {
    const SceneState::PropertyData* property = nullptr;
    PropertyInfo info;
};

struct DeferredPropertyRestore {
    Node* instance_node = nullptr;
    Node* target_node = nullptr;
    NodePath target_path;
    SceneState::PropertyData property;
    std::optional<Json> raw_json;
    int restore_priority = PropertyInfo::kDefaultRestorePriority;
    bool is_override = false;
};

bool ApplyNodeProperties(
        Node* node,
        const std::vector<SceneState::PropertyData>& source_properties,
        std::vector<DeferredPropertyRestore>* deferred_properties,
        std::string* failed_property_name,
        bool skip_non_overridable = false) {
    const Type node_type = Object::GetDerivedTypeByInstance(Instance(node));
    std::vector<ResolvedPropertyData> ordered_properties;
    ordered_properties.reserve(source_properties.size());
    for (const auto& property : source_properties) {
        const PropertyInfo info = GetPropertyInfoForType(node_type, property.name);
        if (skip_non_overridable && !info.instance_overridable) {
            continue;
        }
        ordered_properties.push_back({&property, info});
    }
    std::stable_sort(ordered_properties.begin(),
                     ordered_properties.end(),
                     [](const ResolvedPropertyData& lhs, const ResolvedPropertyData& rhs) {
                         return lhs.info.restore_priority < rhs.info.restore_priority;
                     });

    for (const auto& entry : ordered_properties) {
        const SceneState::PropertyData& property = *entry.property;
        if (entry.info.deferred_restore && deferred_properties != nullptr) {
            deferred_properties->push_back({
                    nullptr,
                    node,
                    NodePath(),
                    property,
                    std::nullopt,
                    entry.info.restore_priority,
                    false});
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

void PackedScene::InheritedPropertyCache::EnsureEffectiveCoupledProperties(NodeEntry& entry) {
    if (entry.effective_coupled_resolved) {
        return;
    }

    entry.effective_coupled_resolved = true;

    const Type node_type = Type::get_by_name(entry.type);
    if (!node_type.is_valid()) {
        return;
    }

    USING_ENUM_BITWISE_OPERATORS;
    std::vector<std::string> coupled_properties;
    std::unordered_set<std::string> eval_properties;
    std::queue<std::string> pending_deps;

    for (const auto& prop : node_type.get_properties()) {
        if (prop.is_readonly()) {
            continue;
        }
        const std::string prop_name = prop.get_name().data();
        if (prop_name.empty() || prop_name == "name") {
            continue;
        }
        const PropertyInfo info = GetPropertyInfoForType(node_type, prop_name);
        if (!static_cast<bool>(info.usage & PropertyUsageFlags::Storage) ||
            !info.instance_overridable ||
            info.depends_on.empty()) {
            continue;
        }
        coupled_properties.push_back(prop_name);
        if (eval_properties.insert(prop_name).second) {
            pending_deps.push(prop_name);
        }
    }

    if (coupled_properties.empty()) {
        return;
    }

    while (!pending_deps.empty()) {
        const std::string current = std::move(pending_deps.front());
        pending_deps.pop();
        const PropertyInfo info = GetPropertyInfoForType(node_type, current);
        for (const auto& dep : info.depends_on) {
            if (!dep.empty() && eval_properties.insert(dep).second) {
                pending_deps.push(dep);
            }
        }
    }

    Variant default_obj = node_type.create();
    bool converted = false;
    Node* temp_node = default_obj.convert<Node*>(&converted);
    if (!converted || temp_node == nullptr) {
        return;
    }

    struct OrderedEvalProp {
        std::string name;
        Variant value;
        PropertyInfo info;
    };
    std::vector<OrderedEvalProp> ordered;
    ordered.reserve(eval_properties.size());

    for (const auto& prop_name : eval_properties) {
        const Variant* source_val = nullptr;
        if (const auto eff_it = entry.effective_properties.find(prop_name);
            eff_it != entry.effective_properties.end() && eff_it->second.is_valid()) {
            source_val = &eff_it->second;
        } else if (const auto authored_it = entry.authored_properties.find(prop_name);
                   authored_it != entry.authored_properties.end() && authored_it->second.is_valid()) {
            source_val = &authored_it->second;
        }
        if (source_val == nullptr) {
            continue;
        }
        const Property reflected = node_type.get_property(prop_name);
        if (!reflected.is_valid() || reflected.is_readonly()) {
            continue;
        }
        const PropertyInfo info = GetPropertyInfoForType(node_type, prop_name);
        if (!static_cast<bool>(info.usage & PropertyUsageFlags::Storage) ||
            !info.instance_overridable) {
            continue;
        }

        Variant val = *source_val;
        const Type prop_type = reflected.get_type();
        if (prop_type.is_valid() && val.get_type() != prop_type) {
            Variant converted_val = val;
            if (converted_val.convert(prop_type)) {
                val = std::move(converted_val);
            }
        }
        ordered.push_back({prop_name, std::move(val), info});
    }

    std::stable_sort(ordered.begin(),
                     ordered.end(),
                     [](const OrderedEvalProp& lhs, const OrderedEvalProp& rhs) {
                         return ComparePropertyRestoreOrder(lhs.info, rhs.info);
                     });

    for (auto& item : ordered) {
        temp_node->Set(item.name, std::move(item.value));
    }

    for (const auto& prop_name : coupled_properties) {
        Variant effective = temp_node->Get(prop_name);
        if (effective.is_valid()) {
            entry.effective_properties[prop_name] = std::move(effective);
        }
    }

    Object::Delete(temp_node);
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

    struct PendingCacheNode {
        std::size_t node_idx = 0;
        std::string node_path;
        std::string assigned_name;
    };

    auto resolve_initial_candidate_name = [&](const SceneState::NodeData& data) -> std::string {
        const std::string normalized = Node::NormalizeSerializedNodeName(data.name);
        if (!normalized.empty()) {
            return normalized;
        }
        if (data.instance.IsValid()) {
            const Ref<SceneState> inst_state = data.instance->GetState();
            if (inst_state.IsValid()) {
                for (std::size_t k = 0; k < inst_state->GetNodeCount(); ++k) {
                    const SceneState::NodeData* inst_root = inst_state->GetNodeData(k);
                    if (inst_root != nullptr && inst_root->parent == -1) {
                        const std::string inst_name = Node::NormalizeSerializedNodeName(inst_root->name);
                        return inst_name.empty() ? inst_root->name : inst_name;
                    }
                }
            }
        }
        return {};
    };

    std::vector<bool> visited(node_count, false);
    std::unordered_set<std::string> reserved_paths;
    std::queue<PendingCacheNode> pending;
    const SceneState::NodeData* root_data = state->GetNodeData(root_index);
    pending.push({root_index, ".", root_data != nullptr ? resolve_initial_candidate_name(*root_data) : std::string()});
    reserved_paths.insert(".");
    visited[root_index] = true;

    while (!pending.empty()) {
        const PendingCacheNode current_item = std::move(pending.front());
        pending.pop();
        const std::size_t node_idx = current_item.node_idx;
        const std::string& node_path = current_item.node_path;
        const std::string& assigned_name = current_item.assigned_name;

        const SceneState::NodeData* node_data = state->GetNodeData(node_idx);
        if (node_data == nullptr) {
            continue;
        }

        std::unordered_set<std::string> owned_instance_paths;
        std::unordered_map<std::string, std::unordered_set<std::string>> instance_child_names_by_parent;
        if (node_data->instance.IsValid()) {
            const Ref<PackedScene> child_scene = node_data->instance;
            record_dependency(child_scene);

            InheritedPropertyCache child_cache;
            Build(*child_scene.Get(), child_cache, visiting);
            for (const auto& nested_dep : child_cache.dependencies) {
                record_dependency(nested_dep.scene);
            }

            auto apply_materialized_base = [&](const Type& node_type,
                                               const NodeEntry& entry,
                                               Node* temp_node) {
                struct OrderedBaseProp {
                    std::string name;
                    Variant value;
                    PropertyInfo info;
                };
                std::vector<OrderedBaseProp> base_props;
                std::unordered_set<std::string> seen_names;
                USING_ENUM_BITWISE_OPERATORS;
                auto add_prop = [&](const std::string& prop_name, const Variant& prop_val) {
                    if (prop_name.empty() || prop_name == "name" || !prop_val.is_valid() ||
                        !seen_names.insert(prop_name).second) {
                        return;
                    }
                    const Property reflected = node_type.get_property(prop_name);
                    if (!reflected.is_valid() || reflected.is_readonly()) {
                        return;
                    }
                    const PropertyInfo info = GetPropertyInfoForType(node_type, prop_name);
                    if (!static_cast<bool>(info.usage & PropertyUsageFlags::Storage) ||
                        !info.instance_overridable) {
                        return;
                    }
                    Variant val = prop_val;
                    const Type prop_type = reflected.get_type();
                    if (prop_type.is_valid() && val.get_type() != prop_type) {
                        Variant converted = val;
                        if (converted.convert(prop_type)) {
                            val = std::move(converted);
                        }
                    }
                    base_props.push_back({prop_name, std::move(val), info});
                };
                // Prefer materialized effective values from child scenes while preserving raw authored values.
                for (const auto& [prop_name, prop_val] : entry.effective_properties) {
                    add_prop(prop_name, prop_val);
                }
                for (const auto& [prop_name, prop_val] : entry.authored_properties) {
                    add_prop(prop_name, prop_val);
                }
                std::stable_sort(
                        base_props.begin(),
                        base_props.end(),
                        [](const OrderedBaseProp& lhs, const OrderedBaseProp& rhs) {
                            return ComparePropertyRestoreOrder(lhs.info, rhs.info);
                        });
                for (auto& prop_item : base_props) {
                    temp_node->Set(prop_item.name, std::move(prop_item.value));
                }
            };

            auto capture_effective_after_apply = [&](const Type& node_type,
                                                     const Node* temp_node,
                                                     const std::vector<std::string>& applied_props,
                                                     NodeEntry& entry) {
                for (const auto& prop_name : applied_props) {
                    if (Variant eff = temp_node->Get(prop_name); eff.is_valid()) {
                        entry.effective_properties[prop_name] = std::move(eff);
                    }
                }
                for (auto& [eff_name, eff_value] : entry.effective_properties) {
                    if (Variant refreshed = temp_node->Get(eff_name); refreshed.is_valid()) {
                        eff_value = std::move(refreshed);
                    }
                }
                USING_ENUM_BITWISE_OPERATORS;
                for (const auto& prop : node_type.get_properties()) {
                    if (prop.is_readonly()) {
                        continue;
                    }
                    const std::string prop_name = prop.get_name().data();
                    if (prop_name.empty() || prop_name == "name") {
                        continue;
                    }
                    const PropertyInfo info = GetPropertyInfoForType(node_type, prop_name);
                    if (!static_cast<bool>(info.usage & PropertyUsageFlags::Storage) ||
                        !info.instance_overridable ||
                        info.depends_on.empty()) {
                        continue;
                    }
                    if (Variant eff = temp_node->Get(prop_name); eff.is_valid()) {
                        entry.effective_properties[prop_name] = std::move(eff);
                    }
                }
                entry.effective_coupled_resolved = true;
            };

            for (auto& [sub_path, sub_entry] : child_cache.nodes_by_path) {
                EnsureEffectiveCoupledProperties(sub_entry);
                NodeEntry merged_entry;
                merged_entry.type = sub_entry.type;
                merged_entry.name = sub_entry.name;
                merged_entry.authored_properties = sub_entry.authored_properties;
                merged_entry.explicitly_authored_properties = sub_entry.explicitly_authored_properties;
                merged_entry.effective_properties = sub_entry.effective_properties;
                merged_entry.effective_coupled_resolved = sub_entry.effective_coupled_resolved;
                const std::string combined = CombineRelativePaths(node_path, sub_path);
                owned_instance_paths.insert(combined);
                reserved_paths.insert(combined);
                if (sub_path != ".") {
                    const std::size_t slash = combined.rfind('/');
                    const std::string parent_key = (slash == std::string::npos) ? std::string(".") : combined.substr(0, slash);
                    const std::string child_segment = (slash == std::string::npos) ? combined : combined.substr(slash + 1);
                    if (!child_segment.empty()) {
                        instance_child_names_by_parent[parent_key].insert(child_segment);
                    }
                }
                cache.nodes_by_path[combined] = std::move(merged_entry);
            }

            if (auto root_it = cache.nodes_by_path.find(node_path); root_it != cache.nodes_by_path.end()) {
                if (!assigned_name.empty()) {
                    root_it->second.name = assigned_name;
                }
            }

            if (!node_data->overrides.empty()) {
                struct CacheTargetGroup {
                    std::string combined_path;
                    std::vector<PropertyOverride> overrides;
                };
                std::vector<CacheTargetGroup> groups;
                std::unordered_map<std::string, std::size_t> group_indices;

                auto get_or_create_group = [&](const std::string& combined) -> CacheTargetGroup& {
                    auto [it, inserted] = group_indices.emplace(combined, groups.size());
                    if (inserted) {
                        groups.push_back({combined, {}});
                    }
                    return groups[it->second];
                };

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
                    auto& entries = get_or_create_group(combined).overrides;
                    auto existing = std::find_if(
                            entries.begin(),
                            entries.end(),
                            [&](const PropertyOverride& candidate) {
                                return candidate.property == property_override.property;
                            });
                    if (existing != entries.end()) {
                        existing->target = normalized_override_target;
                        existing->value = property_override.value;
                        existing->raw_json = property_override.raw_json;
                        existing->status = property_override.status;
                    } else {
                        entries.push_back({
                                normalized_override_target,
                                property_override.property,
                                property_override.value,
                                property_override.raw_json,
                                property_override.status});
                    }
                }

                USING_ENUM_BITWISE_OPERATORS;
                for (const auto& group : groups) {
                    auto target_it = cache.nodes_by_path.find(group.combined_path);
                    if (target_it == cache.nodes_by_path.end()) {
                        continue;
                    }
                    const Type target_type = Type::get_by_name(target_it->second.type);
                    if (!target_type.is_valid()) {
                        continue;
                    }

                    struct CandidateOverride {
                        PropertyOverride record;
                        PropertyInfo info;
                    };
                    std::vector<CandidateOverride> candidates;
                    candidates.reserve(group.overrides.size());

                    for (const auto& entry : group.overrides) {
                        const Property reflected_property = target_type.get_property(entry.property);
                        const PropertyInfo override_info = GetPropertyInfoForType(target_type, entry.property);
                        if (!reflected_property.is_valid() ||
                            reflected_property.is_readonly() ||
                            !static_cast<bool>(override_info.usage & PropertyUsageFlags::Storage) ||
                            !override_info.instance_overridable) {
                            continue;
                        }
                        candidates.push_back({entry, override_info});
                    }

                    if (candidates.empty()) {
                        continue;
                    }

                    Variant temp_obj = target_type.create();
                    bool converted_node = false;
                    Node* temp_node = temp_obj.convert<Node*>(&converted_node);
                    if (!converted_node || temp_node == nullptr) {
                        continue;
                    }

                    apply_materialized_base(target_type, target_it->second, temp_node);

                    enum class CacheRestoreKind {
                        Override,
                        DependentReplay
                    };
                    struct CacheRestoreItem {
                        CacheRestoreKind kind = CacheRestoreKind::Override;
                        std::string property;
                        Variant value;
                        PropertyInfo info;
                    };
                    std::vector<CacheRestoreItem> restore_items;
                    restore_items.reserve(candidates.size());
                    std::unordered_set<std::string> applicable_names;

                    for (const auto& candidate : candidates) {
                        Variant resolved_value;
                        if (!PackedScene::ResolvePropertyOverrideValueForTarget(
                                temp_node,
                                candidate.record.property,
                                candidate.record,
                                &resolved_value,
                                nullptr)) {
                            continue;
                        }
                        applicable_names.insert(candidate.record.property);
                        restore_items.push_back({
                                CacheRestoreKind::Override,
                                candidate.record.property,
                                std::move(resolved_value),
                                candidate.info});
                    }

                    if (!restore_items.empty()) {
                        const std::vector<std::string> explicit_dependents =
                                CollectExplicitDependentProperties(temp_node, applicable_names);
                        for (const auto& dep_name : explicit_dependents) {
                            const Property reflected = target_type.get_property(dep_name);
                            if (!reflected.is_valid() || reflected.is_readonly()) {
                                continue;
                            }
                            const PropertyInfo dep_info = GetPropertyInfoForType(target_type, dep_name);
                            if (!static_cast<bool>(dep_info.usage & PropertyUsageFlags::Storage) ||
                                !dep_info.instance_overridable) {
                                continue;
                            }
                            if (Variant inherited_dep = temp_node->Get(dep_name); inherited_dep.is_valid()) {
                                restore_items.push_back({
                                        CacheRestoreKind::DependentReplay,
                                        dep_name,
                                        std::move(inherited_dep),
                                        dep_info});
                            }
                        }

                        std::stable_sort(
                                restore_items.begin(),
                                restore_items.end(),
                                [](const CacheRestoreItem& lhs, const CacheRestoreItem& rhs) {
                                    return ComparePropertyRestoreOrder(lhs.info, rhs.info);
                                });

                        std::vector<std::string> applied_candidate_props;
                        applied_candidate_props.reserve(applicable_names.size());
                        for (auto& item : restore_items) {
                            if (item.kind == CacheRestoreKind::DependentReplay) {
                                temp_node->Set(item.property, std::move(item.value));
                                continue;
                            }
                            Variant effective_value;
                            if (!Node::ApplyValidatedOverrideValue(
                                    temp_node,
                                    item.property,
                                    item.value,
                                    &effective_value)) {
                                continue;
                            }
                            target_it->second.authored_properties[item.property] = std::move(item.value);
                            target_it->second.explicitly_authored_properties.insert(item.property);
                            if (effective_value.is_valid()) {
                                target_it->second.effective_properties[item.property] =
                                        std::move(effective_value);
                            } else {
                                target_it->second.effective_properties.erase(item.property);
                            }
                            applied_candidate_props.push_back(item.property);
                        }

                        if (!applied_candidate_props.empty()) {
                            capture_effective_after_apply(
                                    target_type, temp_node, applied_candidate_props, target_it->second);
                        }
                    }

                    Object::Delete(temp_node);
                }
            }
        } else {
            NodeEntry entry;
            entry.type = node_data->type;
            entry.name = assigned_name;
            for (const auto& property : node_data->properties) {
                if (property.name == "groups") {
                    if (!property.value.is_valid() || !property.value.is_type<std::vector<std::string>>()) {
                        continue;
                    }
                    std::vector<std::string> canonical;
                    if (!Node::CanonicalizeGroupNames(
                                property.value.get_value<std::vector<std::string>>(), &canonical, nullptr)) {
                        continue;
                    }
                    entry.authored_properties[property.name] = Variant(std::move(canonical));
                    entry.explicitly_authored_properties.insert(property.name);
                    continue;
                }
                entry.authored_properties[property.name] = property.value;
                entry.explicitly_authored_properties.insert(property.name);
            }
            reserved_paths.insert(node_path);
            cache.nodes_by_path[node_path] = std::move(entry);
        }

        std::unordered_set<std::string> ordinary_sibling_names;
        std::size_t ordinary_sibling_count = 0;

        for (std::size_t child_idx : children[node_idx]) {
            if (visited[child_idx]) {
                continue;
            }
            visited[child_idx] = true;
            const SceneState::NodeData* child_data = state->GetNodeData(child_idx);
            if (child_data == nullptr) {
                continue;
            }
            if (node_data->instance.IsValid()) {
                NodePath normalized_subpath;
                if (child_data->parent_subpath.IsEmpty() ||
                    !PackedScene::NormalizeLocalAttachmentParentSubpath(
                            child_data->parent_subpath, &normalized_subpath)) {
                    continue;
                }
                const std::string attach_parent_path = CombineRelativePaths(
                        node_path, static_cast<std::string>(normalized_subpath));
                if (!owned_instance_paths.contains(attach_parent_path)) {
                    // MissingParent: unresolved local attachment is excluded from inherited cache.
                    continue;
                }
                std::string effective_name = Node::NormalizeSerializedNodeName(child_data->name);
                auto& sibling_names = instance_child_names_by_parent[attach_parent_path];
                if (effective_name.empty() || sibling_names.contains(effective_name)) {
                    // NameConflict with inherited sibling or an earlier local attachment at the same slot.
                    continue;
                }
                const std::string child_path = CombineRelativePaths(attach_parent_path, effective_name);
                if (cache.nodes_by_path.contains(child_path) || reserved_paths.contains(child_path)) {
                    continue;
                }
                const std::string final_child_path = child_path;
                sibling_names.insert(effective_name);
                reserved_paths.insert(final_child_path);
                pending.push({child_idx, final_child_path, effective_name});
            } else {
                const std::string candidate_name = resolve_initial_candidate_name(*child_data);
                const std::string final_name = Node::ResolveFastUniqueChildName(
                        candidate_name,
                        ordinary_sibling_names,
                        ordinary_sibling_count);
                ordinary_sibling_names.insert(final_name);
                ++ordinary_sibling_count;
                const std::string child_path = CombineRelativePaths(node_path, final_name);
                reserved_paths.insert(child_path);
                pending.push({child_idx, child_path, final_name});
            }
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

bool SceneState::HasLocalInstanceAttachments() const {
    for (const auto& node : nodes_) {
        if (!node.parent_subpath.IsEmpty()) {
            return true;
        }
    }
    return false;
}

int SceneState::AddNode(const NodeData& node) {
    NodeData normalized = node;
    if (normalized.instance.IsValid() && !normalized.properties.empty()) {
        Type root_type = Type::get_by_name(normalized.type);
        if (!root_type.is_valid()) {
            std::string resolved_type;
            if (normalized.instance->TryGetNodeType(NodePath("."), &resolved_type)) {
                root_type = Type::get_by_name(resolved_type);
            }
        }

        std::vector<PropertyOverride> merged_overrides;
        merged_overrides.reserve(normalized.properties.size() + normalized.overrides.size());

        for (const auto& property : normalized.properties) {
            if (property.name.empty() || property.name == "name") {
                continue;
            }
            if (root_type.is_valid()) {
                const Property reflected = root_type.get_property(property.name);
                if (reflected.is_valid() &&
                    !GetPropertyInfoForType(root_type, property.name).instance_overridable) {
                    continue;
                }
            }
            auto existing = std::find_if(
                    merged_overrides.begin(),
                    merged_overrides.end(),
                    [&](const PropertyOverride& candidate) {
                        return candidate.target == NodePath(".") && candidate.property == property.name;
                    });
            if (existing != merged_overrides.end()) {
                existing->value = property.value;
                existing->raw_json.reset();
                existing->status = PropertyOverrideStatus::Applied;
            } else {
                merged_overrides.push_back({
                        NodePath("."),
                        property.name,
                        property.value,
                        std::nullopt,
                        PropertyOverrideStatus::Applied});
            }
        }

        for (auto& property_override : normalized.overrides) {
            NodePath normalized_target;
            if (PackedScene::NormalizeOverrideTarget(property_override.target, &normalized_target) &&
                normalized_target == NodePath(".")) {
                auto existing = std::find_if(
                        merged_overrides.begin(),
                        merged_overrides.end(),
                        [&](const PropertyOverride& candidate) {
                            return candidate.target == NodePath(".") &&
                                   candidate.property == property_override.property;
                        });
                if (existing != merged_overrides.end()) {
                    *existing = std::move(property_override);
                    continue;
                }
            }
            merged_overrides.push_back(std::move(property_override));
        }

        normalized.properties.clear();
        normalized.overrides = std::move(merged_overrides);
    }

    nodes_.push_back(std::move(normalized));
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

bool PackedScene::NormalizeLocalAttachmentParentSubpath(
        const std::string& raw_subpath,
        NodePath* out_normalized) {
    if (!IsValidSceneDocumentLocalAttachmentParentSubpath(raw_subpath)) {
        return false;
    }
    if (raw_subpath == ".") {
        if (out_normalized != nullptr) {
            *out_normalized = NodePath(".");
        }
        return true;
    }

    std::vector<std::string> segments = Split(raw_subpath, "/", StringSplitBehavior::SkipEmptyParts);
    if (segments.empty()) {
        return false;
    }
    if (out_normalized != nullptr) {
        *out_normalized = NodePath(segments, false);
    }
    return true;
}

bool PackedScene::NormalizeLocalAttachmentParentSubpath(
        const NodePath& subpath,
        NodePath* out_normalized) {
    if (subpath.IsEmpty() || subpath.IsAbsolute() || subpath.GetSubNameCount() > 0) {
        return false;
    }

    // Inspect raw segments BEFORE any simplification so paths like "arm/../wrist" are rejected.
    const std::vector<std::string> names = subpath.GetNames();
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
        *out_normalized = NodePath(names, false);
    }
    return true;
}

Ref<PackedScene> PackedScene::SliceSubtreeState(
        const SceneState& source_state,
        std::size_t root_index) {
    const std::size_t node_count = source_state.GetNodeCount();
    if (root_index >= node_count || source_state.GetNodeData(root_index) == nullptr) {
        return {};
    }

    std::vector<std::vector<std::size_t>> children(node_count);
    for (std::size_t i = 0; i < node_count; ++i) {
        const SceneState::NodeData* data = source_state.GetNodeData(i);
        if (data == nullptr) {
            return {};
        }
        if (data->parent >= 0 && static_cast<std::size_t>(data->parent) < node_count) {
            children[static_cast<std::size_t>(data->parent)].push_back(i);
        }
    }

    std::vector<bool> in_subtree(node_count, false);
    std::queue<std::size_t> pending;
    in_subtree[root_index] = true;
    pending.push(root_index);
    while (!pending.empty()) {
        const std::size_t current = pending.front();
        pending.pop();
        for (std::size_t child_idx : children[current]) {
            if (!in_subtree[child_idx]) {
                in_subtree[child_idx] = true;
                pending.push(child_idx);
            }
        }
    }

    // Preserve original node ordering while mapping root_index to index 0.
    std::vector<std::size_t> selected_indices;
    selected_indices.push_back(root_index);
    for (std::size_t i = 0; i < node_count; ++i) {
        if (i != root_index && in_subtree[i]) {
            selected_indices.push_back(i);
        }
    }

    std::vector<int> index_remap(node_count, -1);
    for (std::size_t new_idx = 0; new_idx < selected_indices.size(); ++new_idx) {
        index_remap[selected_indices[new_idx]] = static_cast<int>(new_idx);
    }

    auto sliced_state = Ref<SceneState>(Object::New<SceneState>());
    for (std::size_t old_idx : selected_indices) {
        SceneState::NodeData copied = *source_state.GetNodeData(old_idx);
        if (old_idx == root_index) {
            copied.parent = -1;
            copied.parent_subpath = NodePath();
        } else {
            copied.parent = (copied.parent >= 0 && static_cast<std::size_t>(copied.parent) < node_count)
                                    ? index_remap[static_cast<std::size_t>(copied.parent)]
                                    : -1;
            if (copied.parent < 0) {
                return {};
            }
        }
        sliced_state->AddNode(copied);
    }

    auto sliced_scene = MakeRef<PackedScene>();
    sliced_scene->SetState(sliced_state);
    return sliced_scene;
}

namespace {

bool IsRefWrapperType(const Type& t) {
    if (t.is_wrapper() && t.get_wrapper_holder_type() == WrapperHolderType::Ref) {
        return true;
    }
    const Type raw_type = t.get_raw_type();
    return raw_type.is_wrapper() && raw_type.get_wrapper_holder_type() == WrapperHolderType::Ref;
}

Variant DefaultConstructType(const Type& type) {
    if (!type.is_valid()) {
        return {};
    }
    rttr::constructor ctor = type.get_constructor();
    for (const auto& candidate : type.get_constructors()) {
        if (candidate.get_instantiated_type() == type && candidate.get_parameter_infos().empty()) {
            ctor = candidate;
            break;
        }
    }
    if (!ctor.is_valid() || !ctor.get_parameter_infos().empty()) {
        return {};
    }
    return ctor.invoke();
}

Variant MakePrimitiveSeedVariant(const Type& type) {
    if (type == Type::get<bool>()) return false;
    if (type == Type::get<int8_t>()) return int8_t{0};
    if (type == Type::get<int16_t>()) return int16_t{0};
    if (type == Type::get<int32_t>()) return int32_t{0};
    if (type == Type::get<int64_t>()) return int64_t{0};
    if (type == Type::get<uint8_t>()) return uint8_t{0};
    if (type == Type::get<uint16_t>()) return uint16_t{0};
    if (type == Type::get<uint32_t>()) return uint32_t{0};
    if (type == Type::get<uint64_t>()) return uint64_t{0};
    if (type == Type::get<float>()) return 0.0f;
    if (type == Type::get<double>()) return 0.0;
    if (type == Type::get<std::string>()) return std::string{};
    if (type.is_enumeration()) {
        const auto values = type.get_enumeration().get_values();
        if (!values.empty()) {
            return *values.begin();
        }
    }
    return {};
}

bool JsonMatchesStrictRoundTrip(const Json& expected, const Json& actual) {
    if (expected.is_null() || actual.is_null()) {
        return expected.is_null() && actual.is_null();
    }
    if (expected.is_boolean() || actual.is_boolean()) {
        return expected.is_boolean() && actual.is_boolean() &&
               expected.get<bool>() == actual.get<bool>();
    }
    if (expected.is_string() || actual.is_string()) {
        return expected.is_string() && actual.is_string() &&
               expected.get<std::string>() == actual.get<std::string>();
    }
    if (expected.is_number() || actual.is_number()) {
        if (!expected.is_number() || !actual.is_number()) {
            return false;
        }
        const bool expected_int = expected.is_number_integer() || expected.is_number_unsigned();
        const bool actual_int = actual.is_number_integer() || actual.is_number_unsigned();
        if (expected_int && actual_int) {
            if (expected.is_number_unsigned() && actual.is_number_unsigned()) {
                return expected.get<std::uint64_t>() == actual.get<std::uint64_t>();
            }
            if (expected.is_number_integer() && actual.is_number_integer()) {
                return expected.get<std::int64_t>() == actual.get<std::int64_t>();
            }
            if (expected.is_number_unsigned()) {
                const auto b = actual.get<std::int64_t>();
                return b >= 0 && expected.get<std::uint64_t>() == static_cast<std::uint64_t>(b);
            }
            const auto a = expected.get<std::int64_t>();
            return a >= 0 && static_cast<std::uint64_t>(a) == actual.get<std::uint64_t>();
        }
        const double a = expected.get<double>();
        const double b = actual.get<double>();
        if (!std::isfinite(a) || !std::isfinite(b)) {
            return false;
        }
        const double scale = std::max({1.0, std::abs(a), std::abs(b)});
        return std::abs(a - b) <= 1.0e-4 * scale;
    }
    if (expected.is_array() || actual.is_array()) {
        if (!expected.is_array() || !actual.is_array() || expected.size() != actual.size()) {
            return false;
        }
        for (std::size_t i = 0; i < expected.size(); ++i) {
            if (!JsonMatchesStrictRoundTrip(expected[i], actual[i])) {
                return false;
            }
        }
        return true;
    }
    if (expected.is_object() || actual.is_object()) {
        if (!expected.is_object() || !actual.is_object() || expected.size() != actual.size()) {
            return false;
        }
        for (const auto& [key, val] : expected.items()) {
            const auto it = actual.find(key);
            if (it == actual.end() || !JsonMatchesStrictRoundTrip(val, *it)) {
                return false;
            }
        }
        return true;
    }
    return false;
}

template <typename Scalar>
bool IsValidStrictMatrixDataDimensions(const MatrixData<Scalar>& data) {
    if (data.rows < 0 || data.cols < 0) {
        return false;
    }
    const std::size_t rows = static_cast<std::size_t>(data.rows);
    const std::size_t cols = static_cast<std::size_t>(data.cols);
    if (rows == 0 || cols == 0) {
        return data.storage.empty();
    }
    return data.storage.size() % cols == 0 && data.storage.size() / cols == rows;
}

bool ValidateStrictMatrixDataInstance(const Type& derived_type, const Instance& obj) {
    if (derived_type == Type::get<MatrixData<int>>()) {
        const auto* data = obj.try_convert<MatrixData<int>>();
        return data != nullptr && IsValidStrictMatrixDataDimensions(*data);
    }
    if (derived_type == Type::get<MatrixData<float>>()) {
        const auto* data = obj.try_convert<MatrixData<float>>();
        return data != nullptr && IsValidStrictMatrixDataDimensions(*data);
    }
    if (derived_type == Type::get<MatrixData<double>>()) {
        const auto* data = obj.try_convert<MatrixData<double>>();
        return data != nullptr && IsValidStrictMatrixDataDimensions(*data);
    }
    return true;
}

bool TypeContainsRefWrapper(const Type& type, int depth = 0) {
    if (!type.is_valid() || depth > 8) {
        return false;
    }
    if (IsRefWrapperType(type)) {
        return true;
    }
    if (type.is_arithmetic() || type.is_enumeration() || type == Type::get<std::string>()) {
        return false;
    }
    if (type.is_sequential_container() || type.is_associative_container()) {
        for (const auto& arg : type.get_template_arguments()) {
            if (TypeContainsRefWrapper(arg, depth + 1)) {
                return true;
            }
        }
        return false;
    }
    const Type raw_type = type.is_wrapper() ? type.get_wrapped_type() : type;
    USING_ENUM_BITWISE_OPERATORS;
    for (const auto& prop : raw_type.get_properties()) {
        if (prop.is_readonly()) {
            continue;
        }
        PropertyInfo info;
        if (const Variant meta = prop.get_metadata(PROPERTY_INFO_KEY); meta.is_valid()) {
            info = meta.get_value<PropertyInfo>();
        }
        if (!static_cast<bool>(info.usage & PropertyUsageFlags::Storage)) {
            continue;
        }
        if (TypeContainsRefWrapper(prop.get_type(), depth + 1)) {
            return true;
        }
    }
    return false;
}

bool DeserializeStrictJsonValue(
        const Type& target_type,
        const Json& raw,
        Variant* out_value,
        const Variant* fallback_prototype = nullptr,
        ResourceFormatLoaderSceneInstance* resource_format_loader = nullptr,
        Ref<Resource>* out_incompatible_resource = nullptr) {
    if (out_incompatible_resource != nullptr) {
        *out_incompatible_resource = Ref<Resource>();
    }
    if (!target_type.is_valid() || out_value == nullptr) {
        return false;
    }

    if (raw.is_null()) {
        if (!IsRefWrapperType(target_type)) {
            return false;
        }
        Variant null_ref{Ref<Resource>()};
        if (!null_ref.convert(target_type)) {
            return false;
        }
        *out_value = std::move(null_ref);
        return true;
    }

    if (IsRefWrapperType(target_type)) {
        if (resource_format_loader == nullptr) {
            return false;
        }
        Variant ref_value{Ref<Resource>()};
        if (!VariantSerializer::JsonToVariant(ref_value, raw, resource_format_loader)) {
            return false;
        }
        bool src_ok = false;
        const Ref<Resource> loaded_res = ref_value.convert<Ref<Resource>>(&src_ok);
        const bool was_non_null = src_ok && loaded_res.IsValid();
        if (!ref_value.convert(target_type)) {
            if (was_non_null && out_incompatible_resource != nullptr) {
                *out_incompatible_resource = loaded_res;
            }
            return false;
        }
        if (was_non_null) {
            bool dst_ok = false;
            const Ref<Resource> converted_res = ref_value.convert<Ref<Resource>>(&dst_ok);
            if (!dst_ok || !converted_res.IsValid()) {
                if (out_incompatible_resource != nullptr) {
                    *out_incompatible_resource = loaded_res;
                }
                return false;
            }
        }
        *out_value = std::move(ref_value);
        return true;
    }

    if (target_type.is_arithmetic() || target_type.is_enumeration() ||
        target_type == Type::get<std::string>()) {
        Variant value = MakePrimitiveSeedVariant(target_type);
        if (!value.is_valid() && fallback_prototype != nullptr && fallback_prototype->is_valid()) {
            value = *fallback_prototype;
        }
        if (!value.is_valid() || !VariantSerializer::JsonToVariant(value, raw, resource_format_loader)) {
            return false;
        }
        if (value.get_type() != target_type && !value.convert(target_type)) {
            return false;
        }
        if (target_type == Type::get<float>() && !std::isfinite(value.get_value<float>())) {
            return false;
        }
        if (target_type == Type::get<double>() && !std::isfinite(value.get_value<double>())) {
            return false;
        }
        *out_value = std::move(value);
        return true;
    }

    if (target_type.is_sequential_container()) {
        if (!raw.is_array()) {
            return false;
        }
        Variant value = DefaultConstructType(target_type);
        if (!value.is_valid() && fallback_prototype != nullptr && fallback_prototype->is_valid()) {
            value = *fallback_prototype;
        }
        if (!value.is_valid()) {
            return false;
        }
        auto view = value.create_sequential_view();
        if (!view.is_valid()) {
            return false;
        }
        if (view.get_size() != raw.size() && !view.set_size(raw.size())) {
            return false;
        }
        const Type element_type = view.get_value_type();
        for (std::size_t i = 0; i < raw.size(); ++i) {
            Variant elem_proto = view.get_value(i);
            Variant unwrapped = (elem_proto.get_type() != element_type &&
                                 elem_proto.get_type().is_wrapper() &&
                                 !IsRefWrapperType(elem_proto.get_type()))
                                        ? elem_proto.extract_wrapped_value()
                                        : elem_proto;
            Variant parsed;
            if (!DeserializeStrictJsonValue(
                        element_type, raw[i], &parsed, &unwrapped, resource_format_loader) ||
                (parsed.get_type() != element_type && !parsed.convert(element_type)) ||
                !view.set_value(i, parsed)) {
                return false;
            }
        }
        *out_value = std::move(value);
        return true;
    }

    if (target_type.is_associative_container()) {
        if (!raw.is_array()) {
            return false;
        }
        Variant value = DefaultConstructType(target_type);
        if (!value.is_valid() && fallback_prototype != nullptr && fallback_prototype->is_valid()) {
            value = *fallback_prototype;
        }
        if (!value.is_valid()) {
            return false;
        }
        auto view = value.create_associative_view();
        if (!view.is_valid()) {
            return false;
        }
        view.clear();
        for (const Json& entry : raw) {
            if (view.is_key_only_type()) {
                Variant key;
                if (!DeserializeStrictJsonValue(
                            view.get_key_type(), entry, &key, nullptr, resource_format_loader) ||
                    !view.insert(key).second) {
                    return false;
                }
            } else {
                if (!entry.is_object() || entry.size() != 2 ||
                    !entry.contains("key") || !entry.contains("value")) {
                    return false;
                }
                Variant key;
                Variant val;
                if (!DeserializeStrictJsonValue(
                            view.get_key_type(), entry["key"], &key, nullptr, resource_format_loader) ||
                    !DeserializeStrictJsonValue(
                            view.get_value_type(), entry["value"], &val, nullptr, resource_format_loader) ||
                    !view.insert(key, val).second) {
                    return false;
                }
            }
        }
        *out_value = std::move(value);
        return true;
    }

    if (!raw.is_object()) {
        return false;
    }

    Variant value = DefaultConstructType(target_type);
    if (!value.is_valid() && fallback_prototype != nullptr && fallback_prototype->is_valid()) {
        value = *fallback_prototype;
    }
    if (!value.is_valid()) {
        return false;
    }

    Instance instance(value);
    const Type raw_type = instance.get_type().get_raw_type();
    Instance obj = raw_type.is_wrapper() ? instance.get_wrapped_instance() : instance;
    if (!obj.is_valid()) {
        return false;
    }

    const Type derived_type = obj.get_derived_type();
    std::unordered_map<std::string, Property> storage_props;
    for (const auto& prop : derived_type.get_properties()) {
        if (prop.is_readonly()) {
            continue;
        }
        PropertyInfo info;
        if (const Variant meta = prop.get_metadata(PROPERTY_INFO_KEY); meta.is_valid()) {
            info = meta.get_value<PropertyInfo>();
        }
        USING_ENUM_BITWISE_OPERATORS;
        if (static_cast<bool>(info.usage & PropertyUsageFlags::Storage)) {
            storage_props.emplace(prop.get_name().to_string(), prop);
        }
    }
    if (storage_props.empty()) {
        if (!raw.empty()) {
            return false;
        }
        if (value.get_type() != target_type && !value.convert(target_type)) {
            return false;
        }
        *out_value = std::move(value);
        return true;
    }
    if (raw.size() != storage_props.size()) {
        return false;
    }

    for (const auto& [key, child_json] : raw.items()) {
        const auto prop_it = storage_props.find(key);
        if (prop_it == storage_props.end()) {
            return false;
        }
        const Property& prop = prop_it->second;
        const Type field_type = prop.get_type();
        Variant field_proto = prop.get_value(obj);
        Variant parsed_field;
        if (!DeserializeStrictJsonValue(
                    field_type, child_json, &parsed_field, &field_proto, resource_format_loader)) {
            return false;
        }
        if (parsed_field.get_type() != field_type && !parsed_field.convert(field_type)) {
            return false;
        }
        if (!prop.set_value(obj, parsed_field)) {
            return false;
        }
        if (!field_type.is_associative_container() && !TypeContainsRefWrapper(field_type)) {
            const Variant readback = prop.get_value(obj);
            const Json readback_json = VariantSerializer::VariantToJson(readback, nullptr);
            if (!JsonMatchesStrictRoundTrip(child_json, readback_json)) {
                return false;
            }
        }
    }

    if (!ValidateStrictMatrixDataInstance(derived_type, obj)) {
        return false;
    }

    if (value.get_type() != target_type && !value.convert(target_type)) {
        return false;
    }
    *out_value = std::move(value);
    return true;
}

template <typename Target, typename Source>
bool StrictIntegerInRange(Source value) {
    using TargetLimits = std::numeric_limits<Target>;
    if constexpr (std::is_signed_v<Source> == std::is_signed_v<Target>) {
        return value >= static_cast<Source>(TargetLimits::min()) &&
               value <= static_cast<Source>(TargetLimits::max());
    } else if constexpr (std::is_signed_v<Source>) {
        if (value < 0) {
            return false;
        }
        using UnsignedSource = std::make_unsigned_t<Source>;
        return static_cast<UnsignedSource>(value) <= static_cast<UnsignedSource>(TargetLimits::max());
    } else {
        if constexpr (std::is_signed_v<Target>) {
            using UnsignedTarget = std::make_unsigned_t<Target>;
            return value <= static_cast<UnsignedTarget>(TargetLimits::max());
        } else {
            return value <= static_cast<Source>(TargetLimits::max());
        }
    }
}

template <typename Source>
bool ConvertIntegerToNumericType(Source value, const Type& dst_type, Variant* out_value) {
    if (dst_type == Type::get<int8_t>()) {
        if (!StrictIntegerInRange<int8_t>(value)) return false;
        *out_value = static_cast<int8_t>(value);
        return true;
    }
    if (dst_type == Type::get<int16_t>()) {
        if (!StrictIntegerInRange<int16_t>(value)) return false;
        *out_value = static_cast<int16_t>(value);
        return true;
    }
    if (dst_type == Type::get<int32_t>()) {
        if (!StrictIntegerInRange<int32_t>(value)) return false;
        *out_value = static_cast<int32_t>(value);
        return true;
    }
    if (dst_type == Type::get<int64_t>()) {
        if (!StrictIntegerInRange<int64_t>(value)) return false;
        *out_value = static_cast<int64_t>(value);
        return true;
    }
    if (dst_type == Type::get<uint8_t>()) {
        if (!StrictIntegerInRange<uint8_t>(value)) return false;
        *out_value = static_cast<uint8_t>(value);
        return true;
    }
    if (dst_type == Type::get<uint16_t>()) {
        if (!StrictIntegerInRange<uint16_t>(value)) return false;
        *out_value = static_cast<uint16_t>(value);
        return true;
    }
    if (dst_type == Type::get<uint32_t>()) {
        if (!StrictIntegerInRange<uint32_t>(value)) return false;
        *out_value = static_cast<uint32_t>(value);
        return true;
    }
    if (dst_type == Type::get<uint64_t>()) {
        if (!StrictIntegerInRange<uint64_t>(value)) return false;
        *out_value = static_cast<uint64_t>(value);
        return true;
    }
    if (dst_type == Type::get<float>()) {
        const float narrowed = static_cast<float>(value);
        if (!std::isfinite(narrowed)) return false;
        *out_value = narrowed;
        return true;
    }
    if (dst_type == Type::get<double>()) {
        const double widened = static_cast<double>(value);
        if (!std::isfinite(widened)) return false;
        *out_value = widened;
        return true;
    }
    return false;
}

bool ConvertFloatToNumericType(double value, const Type& dst_type, Variant* out_value) {
    if (!std::isfinite(value)) {
        return false;
    }
    if (dst_type == Type::get<double>()) {
        *out_value = value;
        return true;
    }
    if (dst_type == Type::get<float>()) {
        const double overflow_threshold = std::ldexp(1.0, 128) - std::ldexp(1.0, 103);
        if (value <= -overflow_threshold || value >= overflow_threshold) {
            return false;
        }
        const double max_float = static_cast<double>(std::numeric_limits<float>::max());
        float narrowed = 0.0f;
        if (value > max_float) {
            narrowed = std::numeric_limits<float>::max();
        } else if (value < -max_float) {
            narrowed = -std::numeric_limits<float>::max();
        } else {
            narrowed = static_cast<float>(value);
        }
        if (!std::isfinite(narrowed)) {
            return false;
        }
        *out_value = narrowed;
        return true;
    }
    if (std::trunc(value) != value) {
        return false;
    }
    if (dst_type == Type::get<int8_t>()) {
        if (value < static_cast<double>(std::numeric_limits<int8_t>::min()) ||
            value > static_cast<double>(std::numeric_limits<int8_t>::max())) {
            return false;
        }
        *out_value = static_cast<int8_t>(value);
        return true;
    }
    if (dst_type == Type::get<int16_t>()) {
        if (value < static_cast<double>(std::numeric_limits<int16_t>::min()) ||
            value > static_cast<double>(std::numeric_limits<int16_t>::max())) {
            return false;
        }
        *out_value = static_cast<int16_t>(value);
        return true;
    }
    if (dst_type == Type::get<int32_t>()) {
        if (value < static_cast<double>(std::numeric_limits<int32_t>::min()) ||
            value > static_cast<double>(std::numeric_limits<int32_t>::max())) {
            return false;
        }
        *out_value = static_cast<int32_t>(value);
        return true;
    }
    if (dst_type == Type::get<int64_t>()) {
        const double two_pow_63 = std::ldexp(1.0, 63);
        if (value < -two_pow_63 || value >= two_pow_63) {
            return false;
        }
        *out_value = static_cast<int64_t>(value);
        return true;
    }
    if (dst_type == Type::get<uint8_t>()) {
        if (value < 0.0 || value > static_cast<double>(std::numeric_limits<uint8_t>::max())) {
            return false;
        }
        *out_value = static_cast<uint8_t>(value);
        return true;
    }
    if (dst_type == Type::get<uint16_t>()) {
        if (value < 0.0 || value > static_cast<double>(std::numeric_limits<uint16_t>::max())) {
            return false;
        }
        *out_value = static_cast<uint16_t>(value);
        return true;
    }
    if (dst_type == Type::get<uint32_t>()) {
        if (value < 0.0 || value > static_cast<double>(std::numeric_limits<uint32_t>::max())) {
            return false;
        }
        *out_value = static_cast<uint32_t>(value);
        return true;
    }
    if (dst_type == Type::get<uint64_t>()) {
        const double two_pow_64 = std::ldexp(1.0, 64);
        if (value < 0.0 || value >= two_pow_64) {
            return false;
        }
        *out_value = static_cast<uint64_t>(value);
        return true;
    }
    return false;
}

bool ConvertNumericVariantStrict(const Variant& src, const Type& dst_type, Variant* out_value) {
    if (!src.is_valid() || out_value == nullptr) {
        return false;
    }
    const Type src_type = src.get_type();
    if (src_type == Type::get<float>()) {
        return ConvertFloatToNumericType(static_cast<double>(src.get_value<float>()), dst_type, out_value);
    }
    if (src_type == Type::get<double>()) {
        return ConvertFloatToNumericType(src.get_value<double>(), dst_type, out_value);
    }
    if (src_type == Type::get<int8_t>() || src_type == Type::get<int16_t>() ||
        src_type == Type::get<int32_t>() || src_type == Type::get<int64_t>()) {
        bool ok = false;
        const int64_t val = src.to_int64(&ok);
        return ok && ConvertIntegerToNumericType(val, dst_type, out_value);
    }
    if (src_type == Type::get<uint8_t>() || src_type == Type::get<uint16_t>() ||
        src_type == Type::get<uint32_t>() || src_type == Type::get<uint64_t>()) {
        bool ok = false;
        const uint64_t val = src.to_uint64(&ok);
        return ok && ConvertIntegerToNumericType(val, dst_type, out_value);
    }
    return false;
}

bool VariantHasOnlyFiniteNumbers(const Variant& value, int depth = 0) {
    if (!value.is_valid() || depth > 32) {
        return true;
    }
    const Type type = value.get_type();
    if (!type.is_valid() || IsRefWrapperType(type)) {
        return true;
    }
    if (type.is_wrapper()) {
        return VariantHasOnlyFiniteNumbers(value.extract_wrapped_value(), depth + 1);
    }
    if (type == Type::get<float>()) {
        return std::isfinite(value.get_value<float>());
    }
    if (type == Type::get<double>()) {
        return std::isfinite(value.get_value<double>());
    }
    if (type == Type::get<long double>()) {
        return std::isfinite(value.get_value<long double>());
    }
    if (type.is_arithmetic() || type.is_enumeration() || type == Type::get<std::string>()) {
        return true;
    }
    if (value.is_sequential_container()) {
        const auto view = value.create_sequential_view();
        if (!view.is_valid()) {
            return true;
        }
        for (const auto& item : view) {
            if (!VariantHasOnlyFiniteNumbers(item, depth + 1)) {
                return false;
            }
        }
        return true;
    }
    if (value.is_associative_container()) {
        const auto view = value.create_associative_view();
        if (!view.is_valid()) {
            return true;
        }
        for (const auto& item : view) {
            if (!VariantHasOnlyFiniteNumbers(item.first, depth + 1)) {
                return false;
            }
            if (!view.is_key_only_type() &&
                !VariantHasOnlyFiniteNumbers(item.second, depth + 1)) {
                return false;
            }
        }
        return true;
    }

    Instance instance(value);
    const Type raw_type = instance.get_type().get_raw_type();
    Instance obj = raw_type.is_wrapper() ? instance.get_wrapped_instance() : instance;
    if (!obj.is_valid()) {
        return true;
    }
    for (const auto& prop : obj.get_derived_type().get_properties()) {
        if (prop.is_readonly()) {
            continue;
        }
        PropertyInfo info;
        if (const Variant meta = prop.get_metadata(PROPERTY_INFO_KEY); meta.is_valid()) {
            info = meta.get_value<PropertyInfo>();
        }
        USING_ENUM_BITWISE_OPERATORS;
        if (!static_cast<bool>(info.usage & PropertyUsageFlags::Storage)) {
            continue;
        }
        if (IsRefWrapperType(prop.get_type())) {
            continue;
        }
        const Variant field_value = prop.get_value(obj);
        if (field_value.is_valid() && !VariantHasOnlyFiniteNumbers(field_value, depth + 1)) {
            return false;
        }
    }
    return true;
}

} // namespace

bool PackedScene::DeserializeStrictOverrideJson(
        const Type& target_type,
        const Json& raw,
        Variant* out_value,
        const Variant* fallback_prototype,
        ResourceFormatLoaderSceneInstance* resource_format_loader,
        Ref<Resource>* out_incompatible_resource) {
    return DeserializeStrictJsonValue(
            target_type,
            raw,
            out_value,
            fallback_prototype,
            resource_format_loader,
            out_incompatible_resource);
}

bool PackedScene::ConvertNumericVariantStrict(
        const Variant& src,
        const Type& dst_type,
        Variant* out_value) {
    return gobot::ConvertNumericVariantStrict(src, dst_type, out_value);
}

bool PackedScene::VariantHasOnlyFiniteNumbers(const Variant& value) {
    return gobot::VariantHasOnlyFiniteNumbers(value, 0);
}

bool PackedScene::ResolvePropertyOverrideValueForTarget(
        const Node* target_node,
        const std::string& property_name,
        const PropertyOverride& source_record,
        Variant* out_value,
        std::string* out_error) {
    if (out_value != nullptr) {
        *out_value = Variant();
    }
    auto fail = [&](std::string message) {
        if (out_error != nullptr) {
            *out_error = std::move(message);
        }
        return false;
    };

    if (target_node == nullptr || property_name.empty() || property_name == "name") {
        return fail("Invalid target node or property name.");
    }

    const Type target_type = Object::GetDerivedTypeByInstance(Instance(const_cast<Node*>(target_node)));
    const Property reflected = target_type.get_property(property_name);
    if (!reflected.is_valid() || reflected.is_readonly()) {
        return fail("Target node '" + target_node->GetName() +
                    "' does not have writable property '" + property_name + "'.");
    }

    PropertyInfo prop_info;
    if (const Variant meta = reflected.get_metadata(PROPERTY_INFO_KEY); meta.is_valid()) {
        prop_info = meta.get_value<PropertyInfo>();
    }
    USING_ENUM_BITWISE_OPERATORS;
    if (!static_cast<bool>(prop_info.usage & PropertyUsageFlags::Storage) ||
        !prop_info.instance_overridable) {
        return fail("Property '" + property_name + "' on '" + target_node->GetName() +
                    "' is not instance-overridable.");
    }

    const Type prop_type = reflected.get_type();
    if (!prop_type.is_valid()) {
        return fail("Property '" + property_name + "' has an invalid reflected type.");
    }

    auto is_numeric_non_bool = [](const Type& t) {
        return t.is_arithmetic() && t != Type::get<bool>();
    };

    Variant candidate;
    if (source_record.value.is_valid()) {
        const Type src_type = source_record.value.get_type();
        candidate = source_record.value;

        if (is_numeric_non_bool(src_type) && is_numeric_non_bool(prop_type)) {
            if (!ConvertNumericVariantStrict(source_record.value, prop_type, &candidate)) {
                return fail("Numeric value is out of range or non-finite for target property '" +
                            property_name + "'.");
            }
        } else if (src_type != prop_type) {
            if (IsRefWrapperType(src_type) && IsRefWrapperType(prop_type)) {
                bool src_conv = false;
                const Ref<Resource> src_res = source_record.value.convert<Ref<Resource>>(&src_conv);
                const bool was_non_null = src_conv && src_res.IsValid();
                if (!candidate.convert(prop_type)) {
                    return fail("Incompatible resource type for property '" + property_name + "'.");
                }
                if (was_non_null) {
                    bool dst_conv = false;
                    const Ref<Resource> dst_res = candidate.convert<Ref<Resource>>(&dst_conv);
                    if (!dst_conv || !dst_res.IsValid()) {
                        return fail("Resource value is incompatible with target property '" + property_name + "'.");
                    }
                }
            } else {
                return fail("Override value type '" + src_type.get_name().to_string() +
                            "' does not match target property '" + property_name + "' type '" +
                            prop_type.get_name().to_string() + "'.");
            }
        }
    } else if (source_record.raw_json.has_value()) {
        const Json& raw = *source_record.raw_json;
        const Variant prototype = target_node->Get(property_name);
        if (!DeserializeStrictJsonValue(prop_type, raw, &candidate, prototype.is_valid() ? &prototype : nullptr)) {
            return fail("Saved JSON payload is structurally incompatible with property '" + property_name + "'.");
        }
    } else {
        return fail("Override record has neither a typed value nor a raw JSON payload.");
    }

    if (!VariantHasOnlyFiniteNumbers(candidate)) {
        return fail("Override value contains non-finite floating-point value(s) for property '" +
                    property_name + "'.");
    }

    Variant accepted_value;
    if (!target_node->ValidatePropertyValue(property_name, candidate, &accepted_value)) {
        return fail("Target node '" + target_node->GetName() +
                    "' rejected the override value for property '" + property_name + "'.");
    }
    if (property_name == "groups" && accepted_value.is_valid()) {
        candidate = std::move(accepted_value);
    }

    if (out_value != nullptr) {
        *out_value = std::move(candidate);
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

bool PackedScene::TryGetNodeType(const NodePath& target, std::string* out_type) const {
    if (out_type != nullptr) {
        out_type->clear();
    }
    NodePath normalized_target;
    if (!NormalizeOverrideTarget(target, &normalized_target)) {
        return false;
    }
    const InheritedPropertyCache& cache = EnsureInheritedPropertyCache();
    const auto it = cache.nodes_by_path.find(static_cast<std::string>(normalized_target));
    if (it == cache.nodes_by_path.end()) {
        return false;
    }
    if (out_type != nullptr) {
        *out_type = it->second.type;
    }
    return true;
}

bool PackedScene::TryGetAuthoredInheritedProperty(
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

    if (const auto prop_it = entry.authored_properties.find(property);
        prop_it != entry.authored_properties.end()) {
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

    entry.authored_properties.emplace(property, default_value);
    if (out_value != nullptr) {
        *out_value = std::move(default_value);
    }
    return true;
}

bool PackedScene::HasExplicitlyAuthoredInheritedProperty(
        const NodePath& target,
        const std::string& property) const {
    if (property.empty()) {
        return false;
    }
    NodePath normalized_target;
    if (!NormalizeOverrideTarget(target, &normalized_target)) {
        return false;
    }
    const auto& cache = EnsureInheritedPropertyCache();
    const auto node_it = cache.nodes_by_path.find(static_cast<std::string>(normalized_target));
    if (node_it == cache.nodes_by_path.end()) {
        return false;
    }
    if (property == "name") {
        return true;
    }
    return node_it->second.explicitly_authored_properties.contains(property);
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

    const Type node_type = Type::get_by_name(entry.type);
    if (node_type.is_valid()) {
        const PropertyInfo prop_info = GetPropertyInfoForType(node_type, property);
        if (!prop_info.depends_on.empty()) {
            InheritedPropertyCache::EnsureEffectiveCoupledProperties(entry);
        }
        if (const auto eff_it = entry.effective_properties.find(property);
            eff_it != entry.effective_properties.end()) {
            if (out_value != nullptr) {
                *out_value = eff_it->second;
            }
            return true;
        }
    }

    return TryGetAuthoredInheritedProperty(target, property, out_value);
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

    auto pack_node = [this, root, expand_instances](
                             Node* node,
                             int parent,
                             const NodePath& parent_subpath,
                             auto&& pack_node_ref) -> int {
        SceneState::NodeData node_data;
        node_data.type = node->GetClassStringName();
        node_data.name = node->GetName();
        node_data.parent = parent;
        node_data.parent_subpath = parent_subpath;
        if (expand_instances) {
            const ResolvedStableIdentity resolved = ResolveNodeStableIdentity(node, root);
            if (resolved.source == StableIdentitySource::InstanceScoped) {
                node_data.expanded_stable_key = resolved.stable_key;
            }
        } else {
            node_data.instance = node->GetSceneInstance();
            if (node_data.instance.IsValid()) {
                node_data.overrides = node->GetPropertyOverrides();
            }
        }

        const bool is_authored_instance = !expand_instances && node_data.instance.IsValid();
        if (is_authored_instance) {
            const int instance_index = state_->AddNode(node_data);

            auto pack_local_children = [&](Node* current, auto&& self_ref) -> void {
                for (std::size_t i = 0; i < current->GetChildCount(); ++i) {
                    Node* child = current->GetChild(static_cast<int>(i));
                    if (child == nullptr) {
                        continue;
                    }
                    if (child->IsInheritedFromSceneInstance()) {
                        self_ref(child, self_ref);
                        continue;
                    }
                    const NodePath raw_subpath =
                            (current == node) ? NodePath(".") : node->GetPathTo(current);
                    NodePath normalized_subpath;
                    if (!NormalizeLocalAttachmentParentSubpath(raw_subpath, &normalized_subpath)) {
                        LOG_WARN("Skipping local child '{}' under scene instance '{}': invalid mount path '{}'.",
                                 child->GetName(),
                                 node->GetName(),
                                 raw_subpath);
                        continue;
                    }
                    pack_node_ref(child, instance_index, normalized_subpath, pack_node_ref);
                }
            };
            pack_local_children(node, pack_local_children);

            for (const auto& attachment : node->GetUnresolvedInstanceAttachments()) {
                if (!attachment.subtree.IsValid() || !attachment.subtree->GetState().IsValid()) {
                    continue;
                }
                NodePath normalized_subpath;
                if (!NormalizeLocalAttachmentParentSubpath(attachment.parent_subpath, &normalized_subpath)) {
                    LOG_WARN("Skipping unresolved attachment '{}' under scene instance '{}': invalid parent_subpath '{}'.",
                             attachment.node_name,
                             node->GetName(),
                             attachment.parent_subpath);
                    continue;
                }
                const Ref<SceneState> sub_state = attachment.subtree->GetState();
                const std::size_t sub_count = sub_state->GetNodeCount();
                if (sub_count == 0) {
                    continue;
                }
                std::size_t sub_root_count = 0;
                bool sub_valid = true;
                for (std::size_t k = 0; k < sub_count; ++k) {
                    const SceneState::NodeData* sub_node = sub_state->GetNodeData(k);
                    if (sub_node == nullptr) {
                        sub_valid = false;
                        break;
                    }
                    if (sub_node->parent < 0) {
                        ++sub_root_count;
                    } else if (static_cast<std::size_t>(sub_node->parent) >= sub_count) {
                        sub_valid = false;
                        break;
                    }
                }
                if (!sub_valid || sub_root_count != 1) {
                    LOG_WARN("Skipping malformed unresolved attachment '{}' under scene instance '{}'.",
                             attachment.node_name,
                             node->GetName());
                    continue;
                }
                const int base_offset = static_cast<int>(state_->GetNodeCount());
                for (std::size_t k = 0; k < sub_count; ++k) {
                    SceneState::NodeData copied = *sub_state->GetNodeData(k);
                    if (copied.parent < 0) {
                        copied.parent = instance_index;
                        copied.parent_subpath = normalized_subpath;
                    } else {
                        copied.parent = base_offset + copied.parent;
                    }
                    state_->AddNode(copied);
                }
            }

            return instance_index;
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

        for (std::size_t i = 0; i < node->GetChildCount(); ++i) {
            pack_node_ref(node->GetChild(static_cast<int>(i)), node_index, NodePath(), pack_node_ref);
        }

        return node_index;
    };

    pack_node(root, -1, NodePath(), pack_node);
    inherited_property_cache_.reset();
    MarkChanged();
    return true;
}

namespace {

std::string FormatHexStableId(std::uint64_t stable_id) {
    std::ostringstream oss;
    oss << "0x" << std::hex << std::setw(16) << std::setfill('0') << stable_id;
    return oss.str();
}

std::string FormatFlattenedIdentityConflictsError(
        const std::vector<FlattenedIdentityConflict>& conflicts) {
    if (conflicts.empty()) {
        return {};
    }
    constexpr std::size_t kMaxListed = 8;
    std::ostringstream oss;
    oss << "Flattened snapshot export rejected: detected " << conflicts.size()
        << " stable_id conflict(s) in flattened output "
           "(flattened scenes do not preserve scene-instance scoping; assign unique stable_id values "
           "or overrides before exporting):";
    const std::size_t listed = std::min(conflicts.size(), kMaxListed);
    for (std::size_t i = 0; i < listed; ++i) {
        const FlattenedIdentityConflict& c = conflicts[i];
        oss << "\n- stable_id '" << c.stable_key << "' (" << FormatHexStableId(c.stable_id)
            << ") conflicts between '" << c.first_node_path
            << "' and '" << c.second_node_path << "'";
    }
    if (conflicts.size() > kMaxListed) {
        oss << "\n... and " << (conflicts.size() - kMaxListed) << " more conflict(s).";
    }
    return oss.str();
}

} // namespace

FlattenedExportReport PackedScene::CollectFlattenedExportReport(const Node* root) {
    FlattenedExportReport report;
    if (root == nullptr) {
        return report;
    }

    struct SeenIdentity {
        std::string node_path;
        std::string stable_key;
    };
    std::unordered_map<std::string, SeenIdentity> seen_flat_by_key;
    std::unordered_map<std::uint64_t, SeenIdentity> seen_flat_by_id;
    std::unordered_map<std::string, SeenIdentity> seen_live_by_key;
    std::unordered_map<std::uint64_t, SeenIdentity> seen_live_by_id;

    auto visit = [&](const Node* node, const std::string& parent_path, auto&& self_ref) -> void {
        if (node == nullptr) {
            return;
        }
        const std::string raw_name = node->GetName();
        const std::string normalized_name = Node::NormalizeSerializedNodeName(raw_name);
        const std::string& effective_name = normalized_name.empty() ? raw_name : normalized_name;
        const std::string node_path = parent_path + "/" + effective_name;

        // Compute the exact identity this node will resolve to after being flattened and reloaded
        // from disk (where scene-instance bindings and in-memory expanded keys are absent).
        const std::string& authored_id = node->GetStableId();
        std::string flat_key;
        std::uint64_t flat_id = 0;
        if (!authored_id.empty()) {
            flat_key = authored_id;
            flat_id = HashStableIdentityFnv1a64("uid:" + flat_key);
        } else {
            flat_key = node_path;
            flat_id = HashStableIdentityFnv1a64(flat_key);
        }

        bool recorded_conflict = false;
        if (const auto key_it = seen_flat_by_key.find(flat_key); key_it != seen_flat_by_key.end()) {
            report.identity_conflicts.push_back({
                    flat_key,
                    flat_id,
                    key_it->second.node_path,
                    node_path});
            recorded_conflict = true;
        } else if (const auto id_it = seen_flat_by_id.find(flat_id); id_it != seen_flat_by_id.end()) {
            report.identity_conflicts.push_back({
                    id_it->second.stable_key + " / " + flat_key,
                    flat_id,
                    id_it->second.node_path,
                    node_path});
            recorded_conflict = true;
        } else {
            seen_flat_by_key.emplace(flat_key, SeenIdentity{node_path, flat_key});
            seen_flat_by_id.emplace(flat_id, SeenIdentity{node_path, flat_key});
        }

        // Also catch live resolved-identity collisions that may not collide solely on raw local IDs
        // (for example, an inherited node with authored "/x" colliding with sibling path fallback "x"
        // under the same enclosing instance).
        const ResolvedStableIdentity live_resolved = ResolveNodeStableIdentity(node, root);
        if (!recorded_conflict && !live_resolved.stable_key.empty() && live_resolved.stable_id != 0) {
            if (const auto live_key_it = seen_live_by_key.find(live_resolved.stable_key);
                live_key_it != seen_live_by_key.end()) {
                report.identity_conflicts.push_back({
                        live_resolved.stable_key,
                        live_resolved.stable_id,
                        live_key_it->second.node_path,
                        node_path});
            } else if (const auto live_id_it = seen_live_by_id.find(live_resolved.stable_id);
                       live_id_it != seen_live_by_id.end()) {
                report.identity_conflicts.push_back({
                        live_id_it->second.stable_key + " / " + live_resolved.stable_key,
                        live_resolved.stable_id,
                        live_id_it->second.node_path,
                        node_path});
            }
        }
        if (!live_resolved.stable_key.empty() && live_resolved.stable_id != 0) {
            seen_live_by_key.try_emplace(
                    live_resolved.stable_key, SeenIdentity{node_path, live_resolved.stable_key});
            seen_live_by_id.try_emplace(
                    live_resolved.stable_id, SeenIdentity{node_path, live_resolved.stable_key});
        }

        if (node->GetSceneInstance().IsValid()) {
            ++report.flattened_instance_count;
            for (const auto& entry : node->GetPropertyOverrides()) {
                if (entry.status == PropertyOverrideStatus::Unresolved) {
                    ++report.excluded_unresolved_overrides;
                } else if (entry.status == PropertyOverrideStatus::Rejected) {
                    ++report.excluded_rejected_overrides;
                }
            }
            report.excluded_unresolved_attachments += node->GetUnresolvedInstanceAttachments().size();
        }
        for (std::size_t i = 0; i < node->GetChildCount(); ++i) {
            self_ref(node->GetChild(static_cast<int>(i)), node_path, self_ref);
        }
    };

    visit(root, std::string{}, visit);
    return report;
}

bool PackedScene::ExportFlattenedSnapshot(Node* root,
                                          const std::string& path,
                                          FlattenedExportReport* out_report) {
    if (out_report != nullptr) {
        *out_report = FlattenedExportReport{};
    }
    if (root == nullptr || path.empty()) {
        const std::string err = (root == nullptr)
                ? "Cannot export flattened snapshot: scene root is null."
                : "Cannot export flattened snapshot: target path is empty.";
        if (out_report != nullptr) {
            out_report->error = err;
        }
        LOG_ERROR("{}", err);
        return false;
    }

    FlattenedExportReport report = CollectFlattenedExportReport(root);
    if (report.HasIdentityConflicts()) {
        report.error = FormatFlattenedIdentityConflictsError(report.identity_conflicts);
        if (out_report != nullptr) {
            *out_report = report;
        }
        LOG_ERROR("Export flattened snapshot '{}' aborted: {}", path, report.error);
        return false;
    }

    Ref<PackedScene> packed_scene = MakeRef<PackedScene>();
    if (!packed_scene->Pack(root, PackMode::ExpandInstances)) {
        report.error = "Failed to pack scene for flattened snapshot export.";
        if (out_report != nullptr) {
            *out_report = report;
        }
        LOG_ERROR("Export flattened snapshot '{}' failed: {}", path, report.error);
        return false;
    }

    if (!ResourceSaver::Save(packed_scene, path, ResourceSaverFlags::None)) {
        report.error = "Failed to save flattened snapshot to '" + path + "'.";
        if (out_report != nullptr) {
            *out_report = report;
        }
        return false;
    }

    if (out_report != nullptr) {
        *out_report = report;
    }

    if (report.HasWarnings()) {
        LOG_WARN("Exported flattened snapshot '{}' with excluded non-active entries: "
                 "{} unresolved override(s), {} rejected override(s), {} unresolved local attachment(s).",
                 path,
                 report.excluded_unresolved_overrides,
                 report.excluded_rejected_overrides,
                 report.excluded_unresolved_attachments);
    }

    return true;
}

struct PackedScene::InstantiationContext {
    struct ValidLocalMount {
        std::size_t mount_idx = 0;
        Node* instance_node = nullptr;
        Node* attach_parent = nullptr;
        std::string exact_name;
        Node* local_root = nullptr;
        bool attached = false;
    };

    struct ApplicableOverrideEntry {
        Node* instance_node = nullptr;
        Node* target_node = nullptr;
        NodePath target_path;
        SceneState::PropertyData property;
        std::optional<Json> raw_json;
        PropertyInfo info;
        bool is_override = true;
    };

    struct ScopedComponentCleanup {
        std::unordered_map<std::size_t, Node*>& component_nodes;
        std::vector<ValidLocalMount>& valid_mounts;
        bool committed = false;

        void Commit() { committed = true; }

        ~ScopedComponentCleanup() {
            if (committed) {
                return;
            }
            for (auto& mount : valid_mounts) {
                if (mount.local_root != nullptr && !mount.attached) {
                    Object::Delete(mount.local_root);
                    mount.local_root = nullptr;
                }
            }
            std::vector<Node*> roots;
            roots.reserve(component_nodes.size());
            for (const auto& [idx, node] : component_nodes) {
                if (node != nullptr && node->GetParent() == nullptr) {
                    roots.push_back(node);
                }
            }
            for (Node* root : roots) {
                Object::Delete(root);
            }
            component_nodes.clear();
        }
    };

    struct ScopedBulkPropertyRestore {
        std::vector<Node*> nodes;
        bool active = false;

        void Begin() {
            if (active) {
                return;
            }
            for (Node* node : nodes) {
                node->OnBeforeBulkPropertyRestore();
            }
            active = true;
        }

        void End() {
            if (!active) {
                return;
            }
            active = false;
            for (auto it = nodes.rbegin(); it != nodes.rend(); ++it) {
                (*it)->OnAfterBulkPropertyRestore();
            }
        }

        ~ScopedBulkPropertyRestore() {
            End();
        }
    };

    const SceneState* state_ = nullptr;
    std::unordered_set<const PackedScene*>* visiting_ = nullptr;
    int root_index = -1;
    std::vector<std::vector<std::size_t>> ordinary_children;
    std::vector<std::vector<std::size_t>> local_mount_children;
    std::vector<NodePath> normalized_mount_subpaths;

    bool ValidateAndPartitionTopology() {
        const std::size_t node_count = state_->GetNodeCount();
        root_index = -1;
        ordinary_children.assign(node_count, {});
        local_mount_children.assign(node_count, {});
        normalized_mount_subpaths.assign(node_count, NodePath());

        for (std::size_t i = 0; i < node_count; ++i) {
            const SceneState::NodeData* node_data = state_->GetNodeData(i);
            if (node_data == nullptr) {
                LOG_ERROR("PackedScene instantiate failed: missing node data at index {}.", i);
                return false;
            }
            if (node_data->parent == -1) {
                if (root_index != -1) {
                    LOG_ERROR("PackedScene instantiate failed: multiple root nodes, existing root index {}, duplicate index {}.",
                              root_index, i);
                    return false;
                }
                if (!node_data->parent_subpath.IsEmpty()) {
                    LOG_ERROR("PackedScene instantiate failed: root node '{}' must not specify parent_subpath.",
                              node_data->name);
                    return false;
                }
                root_index = static_cast<int>(i);
                continue;
            }
            if (node_data->parent < 0 || static_cast<std::size_t>(node_data->parent) >= node_count) {
                LOG_ERROR("PackedScene instantiate failed: node index {} has invalid parent index {}.",
                          i, node_data->parent);
                return false;
            }
            const std::size_t parent_idx = static_cast<std::size_t>(node_data->parent);
            const SceneState::NodeData* parent_data = state_->GetNodeData(parent_idx);
            if (parent_data == nullptr) {
                LOG_ERROR("PackedScene instantiate failed: missing parent node data at index {}.", parent_idx);
                return false;
            }
            if (parent_data->instance.IsValid()) {
                NodePath normalized_subpath;
                if (node_data->parent_subpath.IsEmpty() ||
                    !PackedScene::NormalizeLocalAttachmentParentSubpath(node_data->parent_subpath, &normalized_subpath)) {
                    LOG_ERROR("PackedScene instantiate failed: local child '{}' under scene instance '{}' has missing or invalid parent_subpath '{}'.",
                              node_data->name,
                              parent_data->name,
                              node_data->parent_subpath);
                    return false;
                }
                normalized_mount_subpaths[i] = std::move(normalized_subpath);
                local_mount_children[parent_idx].push_back(i);
            } else {
                if (!node_data->parent_subpath.IsEmpty()) {
                    LOG_ERROR("PackedScene instantiate failed: node '{}' specifies parent_subpath '{}' under non-instance parent '{}'.",
                              node_data->name,
                              node_data->parent_subpath,
                              parent_data->name);
                    return false;
                }
                ordinary_children[parent_idx].push_back(i);
            }
        }

        if (root_index == -1) {
            LOG_ERROR("PackedScene instantiate failed: no root node.");
            return false;
        }

        std::vector<bool> reachable(node_count, false);
        std::queue<std::size_t> q;
        reachable[static_cast<std::size_t>(root_index)] = true;
        q.push(static_cast<std::size_t>(root_index));
        std::size_t visited_count = 0;
        while (!q.empty()) {
            const std::size_t cur = q.front();
            q.pop();
            ++visited_count;
            for (std::size_t child_idx : ordinary_children[cur]) {
                if (reachable[child_idx]) {
                    LOG_ERROR("PackedScene instantiate failed: cycle detected in SceneState.");
                    return false;
                }
                reachable[child_idx] = true;
                q.push(child_idx);
            }
            for (std::size_t child_idx : local_mount_children[cur]) {
                if (reachable[child_idx]) {
                    LOG_ERROR("PackedScene instantiate failed: cycle detected in SceneState.");
                    return false;
                }
                reachable[child_idx] = true;
                q.push(child_idx);
            }
        }
        if (visited_count != node_count) {
            LOG_ERROR("PackedScene instantiate failed: disconnected cycle or unreachable nodes in SceneState.");
            return false;
        }
        return true;
    }

    void CollectInstanceOverrides(
            const std::vector<std::size_t>& component_indices,
            const std::unordered_map<std::size_t, Node*>& component_nodes,
            std::vector<ApplicableOverrideEntry>& non_deferred_override_entries,
            std::vector<DeferredPropertyRestore>& deferred_properties,
            std::vector<Node*>& bulk_restore_instances,
            std::unordered_set<Node*>& bulk_restore_instance_set) const {
        auto mark_instance_for_bulk_restore = [&](Node* inst_node) {
            if (inst_node != nullptr && bulk_restore_instance_set.insert(inst_node).second) {
                bulk_restore_instances.push_back(inst_node);
            }
        };

        for (std::size_t idx : component_indices) {
            const SceneState::NodeData* node_data = state_->GetNodeData(idx);
            if (node_data == nullptr || !node_data->instance.IsValid() || node_data->overrides.empty()) {
                continue;
            }

            Node* node = component_nodes.at(idx);
            struct TargetOverrideGroup {
                NodePath target;
                std::vector<PropertyOverride> overrides;
            };
            std::vector<TargetOverrideGroup> groups;
            std::unordered_map<std::string, std::size_t> group_indices;

            auto get_or_create_target_group = [&](const NodePath& target) -> TargetOverrideGroup& {
                const std::string target_key = static_cast<std::string>(target);
                auto [it, inserted] = group_indices.emplace(target_key, groups.size());
                if (inserted) {
                    groups.push_back({target, {}});
                }
                return groups[it->second];
            };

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

                auto& target_overrides = get_or_create_target_group(normalized_target).overrides;
                auto existing = std::find_if(
                        target_overrides.begin(),
                        target_overrides.end(),
                        [&](const PropertyOverride& candidate) {
                            return candidate.property == raw_override.property;
                        });
                if (existing != target_overrides.end()) {
                    existing->value = raw_override.value;
                    existing->raw_json = raw_override.raw_json;
                    existing->status = raw_override.status;
                } else {
                    target_overrides.push_back({
                            normalized_target,
                            raw_override.property,
                            raw_override.value,
                            raw_override.raw_json,
                            raw_override.status});
                }
            }

            std::vector<ApplicableOverrideEntry> instance_non_deferred_entries;
            bool instance_has_applicable = false;

            for (const auto& group : groups) {
                Node* target_node = node->ResolveOwnedOverrideTarget(group.target);
                if (target_node == nullptr) {
                    for (const auto& property_override : group.overrides) {
                        LOG_WARN("Preserving unresolved property override '{}' on missing target '{}' in scene instance '{}'.",
                                 property_override.property,
                                 group.target,
                                 node->GetName());
                        node->StorePropertyOverrideRecord(
                                group.target,
                                property_override.property,
                                property_override.value,
                                property_override.raw_json,
                                PropertyOverrideStatus::Unresolved);
                    }
                    continue;
                }

                const Type target_type = Object::GetDerivedTypeByInstance(Instance(target_node));
                std::unordered_set<std::string> group_applicable_names;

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
                                property_override.value,
                                property_override.raw_json,
                                PropertyOverrideStatus::Unresolved);
                        continue;
                    }

                    Variant stored_value;
                    std::string resolve_error;
                    if (!ResolvePropertyOverrideValueForTarget(
                            target_node,
                            property_override.property,
                            property_override,
                            &stored_value,
                            &resolve_error)) {
                        LOG_WARN("Preserving rejected property override '{}' on target '{}' (type '{}') in scene instance '{}': {}",
                                 property_override.property,
                                 group.target,
                                 target_node->GetClassStringName(),
                                 node->GetName(),
                                 resolve_error);
                        node->StorePropertyOverrideRecord(
                                group.target,
                                property_override.property,
                                property_override.value,
                                property_override.raw_json,
                                PropertyOverrideStatus::Rejected);
                        continue;
                    }

                    group_applicable_names.insert(property_override.property);
                    instance_has_applicable = true;
                    if (property_info.deferred_restore) {
                        deferred_properties.push_back({
                                node,
                                target_node,
                                group.target,
                                {property_override.property, std::move(stored_value)},
                                property_override.raw_json,
                                property_info.restore_priority,
                                true});
                    } else {
                        instance_non_deferred_entries.push_back({
                                node,
                                target_node,
                                group.target,
                                {property_override.property, std::move(stored_value)},
                                property_override.raw_json,
                                property_info,
                                true});
                    }
                }

                if (!group_applicable_names.empty()) {
                    const std::vector<std::string> explicit_dependents =
                            CollectExplicitDependentProperties(target_node, group_applicable_names);

                    USING_ENUM_BITWISE_OPERATORS;
                    for (const auto& dep_name : explicit_dependents) {
                        const Property reflected = target_type.get_property(dep_name);
                        if (!reflected.is_valid() || reflected.is_readonly()) {
                            continue;
                        }
                        const PropertyInfo dep_info = GetPropertyInfoForType(target_type, dep_name);
                        if (!static_cast<bool>(dep_info.usage & PropertyUsageFlags::Storage) ||
                            !dep_info.instance_overridable) {
                            continue;
                        }
                        Variant inherited_dep;
                        if (node_data->instance->TryGetInheritedProperty(group.target, dep_name, &inherited_dep) &&
                            inherited_dep.is_valid()) {
                            instance_has_applicable = true;
                            if (dep_info.deferred_restore) {
                                deferred_properties.push_back({
                                        node,
                                        target_node,
                                        group.target,
                                        {dep_name, std::move(inherited_dep)},
                                        std::nullopt,
                                        dep_info.restore_priority,
                                        false});
                            } else {
                                instance_non_deferred_entries.push_back({
                                        node,
                                        target_node,
                                        group.target,
                                        {dep_name, std::move(inherited_dep)},
                                        std::nullopt,
                                        dep_info,
                                        false});
                            }
                        }
                    }
                }
            }

            if (instance_has_applicable) {
                mark_instance_for_bulk_restore(node);
            }

            std::stable_sort(
                    instance_non_deferred_entries.begin(),
                    instance_non_deferred_entries.end(),
                    [](const ApplicableOverrideEntry& lhs, const ApplicableOverrideEntry& rhs) {
                        return lhs.info.restore_priority < rhs.info.restore_priority;
                    });
            for (auto& entry : instance_non_deferred_entries) {
                non_deferred_override_entries.push_back(std::move(entry));
            }
        }
    }

    void ResolveLocalMounts(
            const std::vector<std::size_t>& component_indices,
            const std::unordered_map<std::size_t, Node*>& component_nodes,
            std::vector<ValidLocalMount>& valid_mounts,
            std::vector<Node*>& bulk_restore_instances,
            std::unordered_set<Node*>& bulk_restore_instance_set) const {
        auto mark_instance_for_bulk_restore = [&](Node* inst_node) {
            if (inst_node != nullptr && bulk_restore_instance_set.insert(inst_node).second) {
                bulk_restore_instances.push_back(inst_node);
            }
        };

        for (std::size_t idx : component_indices) {
            if (local_mount_children[idx].empty()) {
                continue;
            }
            Node* inst_node = component_nodes.at(idx);
            std::unordered_map<Node*, std::unordered_set<std::string>> claimed_child_names;

            for (std::size_t mount_idx : local_mount_children[idx]) {
                const SceneState::NodeData* mount_data = state_->GetNodeData(mount_idx);
                const NodePath& mount_subpath = normalized_mount_subpaths[mount_idx];

                Node* attach_parent = inst_node->ResolveOwnedOverrideTarget(mount_subpath);
                if (attach_parent == nullptr) {
                    LOG_WARN("Preserving unresolved local attachment '{}' (type '{}') under missing mount path '{}' in scene instance '{}'.",
                             mount_data->name,
                             mount_data->type,
                             mount_subpath,
                             inst_node->GetName());
                    UnresolvedInstanceAttachment record;
                    record.parent_subpath = mount_subpath;
                    record.node_name = mount_data->name;
                    record.node_type = mount_data->type;
                    record.reason = UnresolvedAttachmentReason::MissingParent;
                    record.subtree = PackedScene::SliceSubtreeState(*state_, mount_idx);
                    inst_node->AddUnresolvedInstanceAttachment(std::move(record));
                    continue;
                }

                std::string effective_name = Node::NormalizeSerializedNodeName(mount_data->name);
                auto& claimed_names = claimed_child_names[attach_parent];
                const bool name_conflict =
                        effective_name.empty() ||
                        !attach_parent->IsChildNameAvailable(nullptr, effective_name) ||
                        claimed_names.contains(effective_name);
                if (name_conflict) {
                    LOG_WARN("Preserving unresolved local attachment '{}' (type '{}') under '{}' in scene instance '{}': sibling name conflict.",
                             mount_data->name,
                             mount_data->type,
                             mount_subpath,
                             inst_node->GetName());
                    UnresolvedInstanceAttachment record;
                    record.parent_subpath = mount_subpath;
                    record.node_name = mount_data->name;
                    record.node_type = mount_data->type;
                    record.reason = UnresolvedAttachmentReason::NameConflict;
                    record.subtree = PackedScene::SliceSubtreeState(*state_, mount_idx);
                    inst_node->AddUnresolvedInstanceAttachment(std::move(record));
                    continue;
                }

                claimed_names.insert(effective_name);
                mark_instance_for_bulk_restore(inst_node);
                valid_mounts.push_back({
                        mount_idx,
                        inst_node,
                        attach_parent,
                        effective_name,
                        nullptr,
                        false});
            }
        }
    }

    static bool ApplyOverridesAndDeferredProperties(
            const std::vector<ApplicableOverrideEntry>& non_deferred_override_entries,
            std::vector<DeferredPropertyRestore>& deferred_properties) {
        for (const auto& entry : non_deferred_override_entries) {
            if (!entry.is_override) {
                if (!entry.target_node->Set(entry.property.name, entry.property.value)) {
                    LOG_ERROR("Failed to restore dependent property '{}' on target '{}' (type '{}') in scene instance '{}'.",
                              entry.property.name,
                              entry.target_path,
                              entry.target_node->GetClassStringName(),
                              entry.instance_node->GetName());
                    return false;
                }
                continue;
            }

            if (!Node::ApplyValidatedOverrideValue(
                    entry.target_node,
                    entry.property.name,
                    entry.property.value,
                    nullptr)) {
                LOG_WARN("Preserving rejected property override '{}' on target '{}' (type '{}') in scene instance '{}': setter rejected value.",
                         entry.property.name,
                         entry.target_path,
                         entry.target_node->GetClassStringName(),
                         entry.instance_node->GetName());
                entry.instance_node->StorePropertyOverrideRecord(
                        entry.target_path,
                        entry.property.name,
                        entry.property.value,
                        entry.raw_json,
                        PropertyOverrideStatus::Rejected);
                continue;
            }

            entry.instance_node->StorePropertyOverrideRecord(
                    entry.target_path,
                    entry.property.name,
                    entry.property.value,
                    std::nullopt,
                    PropertyOverrideStatus::Applied);
        }

        std::stable_sort(
                deferred_properties.begin(),
                deferred_properties.end(),
                [](const DeferredPropertyRestore& lhs, const DeferredPropertyRestore& rhs) {
                    return lhs.restore_priority < rhs.restore_priority;
                });

        for (const auto& deferred : deferred_properties) {
            if (deferred.instance_node == nullptr) {
                if (!deferred.target_node->Set(deferred.property.name, deferred.property.value)) {
                    LOG_ERROR("Failed to restore deferred property '{}' on node '{}' of type '{}'.",
                              deferred.property.name,
                              deferred.target_node->GetName(),
                              deferred.target_node->GetClassStringName());
                    return false;
                }
                continue;
            }

            if (!deferred.is_override) {
                if (!deferred.target_node->Set(deferred.property.name, deferred.property.value)) {
                    LOG_ERROR("Failed to restore deferred dependent property '{}' on target '{}' (type '{}') in scene instance '{}'.",
                              deferred.property.name,
                              deferred.target_path,
                              deferred.target_node->GetClassStringName(),
                              deferred.instance_node->GetName());
                    return false;
                }
                continue;
            }

            if (!Node::ApplyValidatedOverrideValue(
                    deferred.target_node,
                    deferred.property.name,
                    deferred.property.value,
                    nullptr)) {
                LOG_WARN("Preserving rejected deferred property override '{}' on target '{}' (type '{}') in scene instance '{}': setter rejected value.",
                         deferred.property.name,
                         deferred.target_path,
                         deferred.target_node->GetClassStringName(),
                         deferred.instance_node->GetName());
                deferred.instance_node->StorePropertyOverrideRecord(
                        deferred.target_path,
                        deferred.property.name,
                        deferred.property.value,
                        deferred.raw_json,
                        PropertyOverrideStatus::Rejected);
                continue;
            }

            deferred.instance_node->StorePropertyOverrideRecord(
                    deferred.target_path,
                    deferred.property.name,
                    deferred.property.value,
                    std::nullopt,
                    PropertyOverrideStatus::Applied);
        }

        return true;
    }

    Node* InstantiateSubtree(
            std::size_t subtree_root_idx,
            std::vector<Node*>* out_pending_instantiated) const {
        std::vector<std::size_t> component_indices;
        {
            std::queue<std::size_t> q;
            q.push(subtree_root_idx);
            while (!q.empty()) {
                const std::size_t cur = q.front();
                q.pop();
                component_indices.push_back(cur);
                for (std::size_t child_idx : ordinary_children[cur]) {
                    q.push(child_idx);
                }
            }
        }

        std::unordered_map<std::size_t, Node*> component_nodes;
        component_nodes.reserve(component_indices.size());
        std::vector<DeferredPropertyRestore> deferred_properties;
        std::vector<ValidLocalMount> valid_mounts;
        std::vector<Node*> nested_instance_pending;

        // Declared BEFORE ScopedBulkPropertyRestore so unwind always ends bulk restore before deleting nodes.
        ScopedComponentCleanup cleanup_guard{component_nodes, valid_mounts};

        // 2.1 Create nodes for this ordinary component (including host scene instances).
        for (std::size_t idx : component_indices) {
            const SceneState::NodeData* node_data = state_->GetNodeData(idx);
            Node* node = nullptr;
            if (node_data->instance.IsValid()) {
                node = node_data->instance->InstantiateInternal(*visiting_, &nested_instance_pending);
                if (node == nullptr) {
                    LOG_ERROR("PackedScene instantiate failed: cannot instantiate node '{}' from scene instance at index {}.",
                              node_data->name, idx);
                    return nullptr;
                }
                node->BindInstantiatedSceneInstance(node_data->instance);
            } else {
                Type node_type = Type::get_by_name(node_data->type);
                if (!node_type.is_valid()) {
                    LOG_ERROR("PackedScene instantiate failed: unknown node type '{}' at index {}.",
                              node_data->type, idx);
                    return nullptr;
                }

                Variant new_obj = node_type.create();
                bool success = false;
                node = new_obj.convert<Node*>(&success);
                if (!success || node == nullptr) {
                    LOG_ERROR("PackedScene instantiate failed: cannot create node '{}' of type '{}' at index {}.",
                              node_data->name, node_data->type, idx);
                    return nullptr;
                }
            }

            const std::string resolved_name = Node::NormalizeSerializedNodeName(node_data->name);
            if (!resolved_name.empty()) {
                if (!node->RestoreExactName(resolved_name)) {
                    node->SetName(resolved_name);
                }
            }

            if (!node_data->instance.IsValid()) {
                std::string failed_property_name;
                if (!ApplyNodeProperties(
                        node,
                        node_data->properties,
                        &deferred_properties,
                        &failed_property_name,
                        false)) {
                    LOG_ERROR("Failed to restore property '{}' on node '{}' of type '{}'.",
                              failed_property_name,
                              node_data->name,
                              node_data->type);
                    LOG_ERROR("PackedScene instantiate aborted at node index {} while restoring property '{}'.",
                              idx,
                              failed_property_name);
                    Object::Delete(node);
                    return nullptr;
                }
                if (!node_data->expanded_stable_key.empty()) {
                    node->SetResolvedStableKeyOverride(node_data->expanded_stable_key);
                }
            }

            if (!node_data->instance.IsValid() && !node_data->overrides.empty()) {
                LOG_WARN("Ignoring {} property override(s) on non-instance node '{}'.",
                         node_data->overrides.size(),
                         node_data->name);
            }

            component_nodes.emplace(idx, node);
        }

        // 2.2 Connect ordinary parent-child edges within this component.
        for (std::size_t idx : component_indices) {
            if (idx == subtree_root_idx) {
                continue;
            }
            const SceneState::NodeData* node_data = state_->GetNodeData(idx);
            Node* parent_node = component_nodes.at(static_cast<std::size_t>(node_data->parent));
            Node* child_node = component_nodes.at(idx);
            parent_node->AddChild(child_node);
        }

        // 2.3 Collect overrides and 2.4 validate local mounts BEFORE instantiating local subtrees.
        std::vector<Node*> bulk_restore_instances;
        std::unordered_set<Node*> bulk_restore_instance_set;
        std::vector<ApplicableOverrideEntry> non_deferred_override_entries;
        CollectInstanceOverrides(
                component_indices,
                component_nodes,
                non_deferred_override_entries,
                deferred_properties,
                bulk_restore_instances,
                bulk_restore_instance_set);
        ResolveLocalMounts(
                component_indices,
                component_nodes,
                valid_mounts,
                bulk_restore_instances,
                bulk_restore_instance_set);

        // 2.5 Instantiate only validated local child subtrees, deferring OnSceneInstantiated()
        // until after they are attached to their real parent in 2.6.
        std::vector<Node*> local_pending_instantiated;
        for (auto& mount : valid_mounts) {
            mount.local_root = InstantiateSubtree(mount.mount_idx, &local_pending_instantiated);
            if (mount.local_root == nullptr) {
                return nullptr;
            }
        }

        // 2.6 Freeze host inherited nodes BEFORE mounting local subtrees so Before/After bulk
        // property restore notifications are strictly paired 1:1 on ALL paths via RAII.
        std::vector<Node*> bulk_restore_nodes;
        std::unordered_set<Node*> bulk_restore_node_set;
        auto collect_host_subtree = [&](Node* current, auto&& collect_ref) -> void {
            if (current == nullptr || !bulk_restore_node_set.insert(current).second) {
                return;
            }
            bulk_restore_nodes.push_back(current);
            for (std::size_t c = 0; c < current->GetChildCount(); ++c) {
                collect_ref(current->GetChild(static_cast<int>(c)), collect_ref);
            }
        };
        for (Node* inst_node : bulk_restore_instances) {
            collect_host_subtree(inst_node, collect_host_subtree);
        }

        ScopedBulkPropertyRestore bulk_restore{std::move(bulk_restore_nodes), false};
        bulk_restore.Begin();

        // Mount validated local child subtrees while host robots/joints are in assembly pose.
        for (auto& mount : valid_mounts) {
            if (!mount.attach_parent->AttachChild(mount.local_root, false, mount.exact_name)) {
                LOG_ERROR("PackedScene instantiate failed: could not attach validated local child '{}' under '{}'.",
                          mount.exact_name,
                          mount.attach_parent->GetName());
                return nullptr;
            }
            mount.attached = true;
        }

        if (!ApplyOverridesAndDeferredProperties(non_deferred_override_entries, deferred_properties)) {
            return nullptr;
        }

        bulk_restore.End();

        // Collect pending OnSceneInstantiated() notifications (fired at top-level after full mount).
        if (out_pending_instantiated != nullptr) {
            for (Node* nested_node : nested_instance_pending) {
                if (nested_node != nullptr) {
                    out_pending_instantiated->push_back(nested_node);
                }
            }
            for (std::size_t idx : component_indices) {
                const SceneState::NodeData* node_data = state_->GetNodeData(idx);
                Node* node = component_nodes.at(idx);
                if (node_data != nullptr && !node_data->instance.IsValid() && node != nullptr) {
                    out_pending_instantiated->push_back(node);
                }
            }
            for (Node* local_node : local_pending_instantiated) {
                if (local_node != nullptr) {
                    out_pending_instantiated->push_back(local_node);
                }
            }
        }

        cleanup_guard.Commit();
        return component_nodes.at(subtree_root_idx);
    }
};

namespace {

std::string CanonicalizeSceneDependencyPath(const std::string& raw_path) {
    if (raw_path.empty()) {
        return {};
    }
    std::string global_path = NormalizeResourcePath(raw_path);
    if (ProjectSettings::HasInstance()) {
        global_path = ProjectSettings::GetInstance()->GlobalizePath(global_path);
    }
    if (global_path.empty()) {
        return {};
    }
    std::error_code ec;
    const std::filesystem::path fs_path(global_path);
    const std::filesystem::path canonical = std::filesystem::weakly_canonical(fs_path, ec);
    if (!ec && !canonical.empty()) {
        return canonical.lexically_normal().generic_string();
    }
    return fs_path.lexically_normal().generic_string();
}

std::string FormatSceneDependencyLabel(const std::string& raw_path, const std::string& canonical_path) {
    if (!raw_path.empty()) {
        const std::string normalized = NormalizeResourcePath(raw_path);
        if (!normalized.empty()) {
            return normalized;
        }
        return raw_path;
    }
    return canonical_path;
}

bool IsSceneFormatPath(const std::string& path) {
    const std::string normalized = SimplifyPath(path);
    const std::string ext = ToLower(std::filesystem::path(normalized).extension().string());
    return ext == ".jscn" || ext == ".jres";
}

constexpr std::size_t kMaxSceneDependencyDepth = 128;
constexpr std::size_t kMaxSceneDependencyVisits = 4096;

enum class OnDiskSceneDependencyReadStatus {
    Ok,
    NotFound,
    Error
};

struct SceneDocumentResolvedType {
    SceneDocumentKind kind = SceneDocumentKind::Scene;
    std::string resource_type;
};

struct OnDiskSceneDependencyEdge {
    std::string raw_path;
    std::string resolved_path;
    bool is_relative = false;
    std::size_t up_dip = 0;
    bool must_be_scene = false;
    std::vector<std::string> required_types;
};

bool CheckResolvedDocumentTypeRequirements(
        const std::string& logical_path,
        const SceneDocumentResolvedType& actual,
        bool must_be_scene,
        const std::vector<std::string>& required_types,
        std::string* out_error) {
    if (must_be_scene && actual.kind != SceneDocumentKind::Scene) {
        if (out_error != nullptr) {
            *out_error = "scene instance dependency '" + logical_path + "' is not a SCENE document";
        }
        return false;
    }
    for (const std::string& required_type : required_types) {
        if (!IsSceneDocumentResourceTypeCompatible(actual.resource_type, required_type)) {
            if (out_error != nullptr) {
                *out_error = "dependency '" + logical_path + "' of type '" + actual.resource_type +
                             "' is incompatible with required type '" + required_type + "'";
            }
            return false;
        }
    }
    return true;
}

struct ActiveSceneFrame {
    std::string logical_path;
    std::string canonical_file;
    std::string root_prefix;
    std::vector<std::string> dir_segments;
    bool incoming_is_relative = false;
    bool incoming_clamped = false;
    std::size_t incoming_min_depth = 0;
};

struct ScopedActiveFrameGuard {
    std::vector<ActiveSceneFrame>* stack = nullptr;

    ~ScopedActiveFrameGuard() {
        if (stack != nullptr && !stack->empty()) {
            stack->pop_back();
        }
    }
};

struct ScopedChainLabelGuard {
    std::vector<std::string>* chain = nullptr;
    bool active = false;

    ~ScopedChainLabelGuard() {
        if (active && chain != nullptr && !chain->empty()) {
            chain->pop_back();
        }
    }
};

template <typename SetType, typename KeyType>
struct ScopedSetEntryGuard {
    SetType* set = nullptr;
    KeyType key{};
    bool active = false;

    ~ScopedSetEntryGuard() {
        if (active && set != nullptr) {
            set->erase(key);
        }
    }
};

struct SceneCycleSearchState {
    std::string canonical_target;
    std::unordered_set<const PackedScene*> active_scenes;
    std::unordered_set<const PackedScene*> completed_scenes;
    std::unordered_set<std::string> active_logical_paths;
    std::unordered_map<std::string, SceneDocumentResolvedType> completed_logical_paths;
    std::vector<ActiveSceneFrame> active_stack;
    std::size_t visit_count = 0;
};

struct SceneDependencyScanState {
    std::unordered_set<const PackedScene*> active_scenes;
    std::unordered_set<const PackedScene*> finished_scenes;
    std::unordered_set<std::string> active_logical_paths;
    std::unordered_map<std::string, SceneDocumentResolvedType> finished_logical_paths;
    std::unordered_set<std::string> failed_logical_paths;
    std::vector<ActiveSceneFrame> active_stack;
    std::size_t visit_count = 0;
    bool complete = true;
    std::string error;

    void MarkIncomplete(const std::string& reason) {
        complete = false;
        if (error.empty()) {
            error = reason;
        }
    }
};

std::size_t ComputeRelativeUpDip(const std::string& raw_path) {
    const std::string normalized_slashes = ReplaceAll(raw_path, "\\", "/");
    const auto segments = Split(normalized_slashes, "/", StringSplitBehavior::SkipEmptyParts);
    int depth = 0;
    int min_depth = 0;
    for (const std::string& seg : segments) {
        if (seg == ".") {
            continue;
        }
        if (seg == "..") {
            --depth;
            min_depth = std::min(min_depth, depth);
        } else {
            ++depth;
        }
    }
    return static_cast<std::size_t>(-min_depth);
}

void DecomposeLogicalDir(
        const std::string& logical_path,
        std::string* out_root_prefix,
        std::vector<std::string>* out_dir_segments) {
    if (out_root_prefix != nullptr) {
        out_root_prefix->clear();
    }
    if (out_dir_segments != nullptr) {
        out_dir_segments->clear();
    }
    if (logical_path.empty()) {
        return;
    }

    const std::string path = ReplaceAll(logical_path, "\\", "/");
    std::string root_prefix;
    std::string remainder;
    if (const std::size_t scheme_pos = path.find("://"); scheme_pos != std::string::npos) {
        root_prefix = path.substr(0, scheme_pos + 3);
        remainder = path.substr(scheme_pos + 3);
    } else if (path.starts_with("/")) {
        root_prefix = "/";
        remainder = path.substr(1);
    } else if (path.size() >= 3 &&
               std::isalpha(static_cast<unsigned char>(path[0])) &&
               path[1] == ':' && path[2] == '/') {
        root_prefix = path.substr(0, 3);
        remainder = path.substr(3);
    } else {
        remainder = path;
    }

    auto segments = Split(remainder, "/", StringSplitBehavior::SkipEmptyParts);
    if (!segments.empty()) {
        segments.pop_back(); // Strip filename to keep parent directory segments only.
    }
    if (out_root_prefix != nullptr) {
        *out_root_prefix = std::move(root_prefix);
    }
    if (out_dir_segments != nullptr) {
        *out_dir_segments = std::move(segments);
    }
}

std::string JoinLogicalDir(
        const std::string& root_prefix,
        const std::vector<std::string>& dir_segments,
        std::size_t count) {
    std::string result = root_prefix;
    const std::size_t limit = std::min(count, dir_segments.size());
    for (std::size_t i = 0; i < limit; ++i) {
        if (i > 0) {
            result += '/';
        }
        result += dir_segments[i];
    }
    return result;
}

std::string CanonicalizeDirectoryPath(const std::string& logical_dir) {
    if (logical_dir.empty()) {
        return {};
    }
    std::string global_dir = logical_dir;
    if (ProjectSettings::HasInstance()) {
        global_dir = ProjectSettings::GetInstance()->GlobalizePath(logical_dir);
    }
    if (global_dir.empty() || global_dir.find("://") != std::string::npos) {
        return {};
    }
    std::error_code ec;
    const std::filesystem::path fs_dir(global_dir);
    const std::filesystem::path abs_dir = std::filesystem::absolute(fs_dir, ec);
    const std::filesystem::path& base_dir = (!ec && !abs_dir.empty()) ? abs_dir : fs_dir;
    ec.clear();
    const std::filesystem::path canonical = std::filesystem::weakly_canonical(base_dir, ec);
    if (ec || canonical.empty()) {
        return {};
    }
    const std::filesystem::path resolved = canonical.lexically_normal();
    std::string text = resolved.generic_string();
    while (text.size() > 1 && text.back() == '/') {
        if (text.size() == 3 &&
            std::isalpha(static_cast<unsigned char>(text[0])) &&
            text[1] == ':') {
            break;
        }
        text.pop_back();
    }
    return text;
}

ActiveSceneFrame BuildActiveSceneFrame(
        const std::string& logical_path,
        const std::string& canonical_file,
        const std::vector<ActiveSceneFrame>& active_stack,
        bool incoming_is_relative,
        std::size_t incoming_up_dip) {
    ActiveSceneFrame frame;
    frame.logical_path = logical_path;
    frame.canonical_file = canonical_file;
    DecomposeLogicalDir(logical_path, &frame.root_prefix, &frame.dir_segments);
    if (!active_stack.empty() && incoming_is_relative &&
        active_stack.back().root_prefix == frame.root_prefix) {
        const std::size_t parent_depth = active_stack.back().dir_segments.size();
        frame.incoming_is_relative = true;
        if (incoming_up_dip > parent_depth) {
            frame.incoming_clamped = true;
            frame.incoming_min_depth = 0;
        } else {
            frame.incoming_clamped = false;
            frame.incoming_min_depth = parent_depth - incoming_up_dip;
        }
    }
    return frame;
}

// Generalized prefix-preserving symlink pumping check:
// Returns true ONLY when the active relative path from an ancestor frame to `current` is
// mathematically guaranteed to pump infinitely (same physical file, strictly deeper logical dir,
// no root-clamped `..`, identical preserved prefix + popped suffix, and identical canonical
// directory for the expanded prefix). Finite nested directory aliases using `..` (e.g.
// X/Y/link/Robot.jscn -> X/Next/Robot.jscn -> Next/Robot.jscn) never trigger this check.
bool IsProvenInfiniteSymlinkRecursion(
        const std::vector<ActiveSceneFrame>& active_stack,
        const ActiveSceneFrame& current) {
    if (active_stack.empty() || current.canonical_file.empty() || current.root_prefix.empty()) {
        return false;
    }
    std::size_t min_depth_along_chain = std::numeric_limits<std::size_t>::max();
    for (std::size_t i = active_stack.size(); i-- > 0;) {
        const ActiveSceneFrame& next_frame =
                (i + 1 == active_stack.size()) ? current : active_stack[i + 1];
        if (!next_frame.incoming_is_relative || next_frame.incoming_clamped) {
            break;
        }
        min_depth_along_chain = std::min(min_depth_along_chain, next_frame.incoming_min_depth);

        const ActiveSceneFrame& ancestor = active_stack[i];
        if (ancestor.canonical_file != current.canonical_file ||
            ancestor.root_prefix != current.root_prefix ||
            current.dir_segments.size() <= ancestor.dir_segments.size()) {
            continue;
        }
        const std::size_t keep_len = std::min(min_depth_along_chain, ancestor.dir_segments.size());
        const std::size_t suffix_len = ancestor.dir_segments.size() - keep_len;
        const std::size_t current_prefix_len = current.dir_segments.size() - suffix_len;
        if (current_prefix_len <= keep_len) {
            continue;
        }

        bool matches = true;
        for (std::size_t k = 0; k < keep_len; ++k) {
            if (current.dir_segments[k] != ancestor.dir_segments[k]) {
                matches = false;
                break;
            }
        }
        if (!matches) {
            continue;
        }
        for (std::size_t k = 0; k < suffix_len; ++k) {
            if (current.dir_segments[current_prefix_len + k] != ancestor.dir_segments[keep_len + k]) {
                matches = false;
                break;
            }
        }
        if (!matches) {
            continue;
        }

        const std::string ancestor_prefix =
                JoinLogicalDir(ancestor.root_prefix, ancestor.dir_segments, keep_len);
        const std::string current_prefix =
                JoinLogicalDir(current.root_prefix, current.dir_segments, current_prefix_len);
        const std::string canonical_ancestor_prefix = CanonicalizeDirectoryPath(ancestor_prefix);
        const std::string canonical_current_prefix = CanonicalizeDirectoryPath(current_prefix);
        if (!canonical_ancestor_prefix.empty() &&
            canonical_ancestor_prefix == canonical_current_prefix) {
            return true;
        }
    }
    return false;
}

OnDiskSceneDependencyReadStatus TryReadOnDiskSceneDependencies(
        const std::string& raw_path,
        std::vector<OnDiskSceneDependencyEdge>* out_edges,
        SceneDocumentResolvedType* out_resolved_type = nullptr,
        std::string* out_error = nullptr) {
    if (out_edges != nullptr) {
        out_edges->clear();
    }
    if (out_resolved_type != nullptr) {
        *out_resolved_type = SceneDocumentResolvedType{};
    }
    if (out_error != nullptr) {
        out_error->clear();
    }
    if (raw_path.empty()) {
        return OnDiskSceneDependencyReadStatus::NotFound;
    }
    const std::string owner_local_path = NormalizeResourcePath(raw_path);
    std::string global_path = owner_local_path;
    if (ProjectSettings::HasInstance()) {
        global_path = ProjectSettings::GetInstance()->GlobalizePath(owner_local_path);
    }
    if (global_path.empty() || !IsSceneFormatPath(global_path)) {
        return OnDiskSceneDependencyReadStatus::NotFound;
    }
    std::error_code ec;
    const std::filesystem::file_status st = std::filesystem::status(global_path, ec);
    if (ec) {
        if (ec == std::errc::no_such_file_or_directory) {
            std::error_code sym_ec;
            const std::filesystem::file_status sym_st =
                    std::filesystem::symlink_status(global_path, sym_ec);
            if (!sym_ec && std::filesystem::is_symlink(sym_st)) {
                if (out_error != nullptr) {
                    *out_error = "Scene dependency '" + owner_local_path + "' is a broken symlink.";
                }
                return OnDiskSceneDependencyReadStatus::Error;
            }
            return OnDiskSceneDependencyReadStatus::NotFound;
        }
        if (ec == std::errc::not_a_directory) {
            return OnDiskSceneDependencyReadStatus::NotFound;
        }
        if (out_error != nullptr) {
            *out_error = "Cannot inspect scene dependency '" + owner_local_path + "': " + ec.message();
        }
        return OnDiskSceneDependencyReadStatus::Error;
    }
    if (!std::filesystem::exists(st)) {
        return OnDiskSceneDependencyReadStatus::NotFound;
    }
    if (!std::filesystem::is_regular_file(st)) {
        if (out_error != nullptr) {
            *out_error = "Scene dependency '" + owner_local_path + "' is not a regular file.";
        }
        return OnDiskSceneDependencyReadStatus::Error;
    }
    std::ifstream input(global_path);
    if (!input.is_open()) {
        if (out_error != nullptr) {
            *out_error = "Cannot open scene dependency '" + owner_local_path + "'.";
        }
        return OnDiskSceneDependencyReadStatus::Error;
    }
    Json doc;
    try {
        doc = Json::parse(input);
    } catch (const Json::exception& e) {
        if (out_error != nullptr) {
            *out_error = "Failed to parse scene dependency '" + owner_local_path + "': " + e.what();
        }
        return OnDiskSceneDependencyReadStatus::Error;
    }
    SceneDocumentValidatedSummary summary;
    std::string doc_error;
    if (!ValidateSceneDocument(doc, owner_local_path, &summary, &doc_error, true)) {
        if (out_error != nullptr) {
            *out_error = std::move(doc_error);
        }
        return OnDiskSceneDependencyReadStatus::Error;
    }
    if (out_resolved_type != nullptr) {
        out_resolved_type->kind = summary.kind;
        out_resolved_type->resource_type = summary.resource_type;
    }
    for (const SceneDocumentExternalResourceEntry& entry : summary.ext_resources) {
        if (!IsSceneFormatPath(entry.resolved_path)) {
            continue;
        }
        if (out_edges != nullptr) {
            const bool is_relative =
                    entry.raw_path.find("://") == std::string::npos && IsRelativePath(entry.raw_path);
            const std::size_t up_dip = is_relative ? ComputeRelativeUpDip(entry.raw_path) : 0;
            std::vector<std::string> required_types;
            if (const auto req_it = summary.ext_required_types.find(entry.id);
                req_it != summary.ext_required_types.end()) {
                required_types = req_it->second;
            }
            out_edges->push_back(OnDiskSceneDependencyEdge{
                    entry.raw_path,
                    entry.resolved_path,
                    is_relative,
                    up_dip,
                    summary.instance_ext_ids.contains(entry.id),
                    std::move(required_types)});
        }
    }
    return OnDiskSceneDependencyReadStatus::Ok;
}

std::string FormatCycleChain(const std::vector<std::string>& chain, const std::string& terminal_label) {
    std::string formatted;
    for (const auto& step : chain) {
        if (!formatted.empty()) {
            formatted += " -> ";
        }
        formatted += step;
    }
    if (!formatted.empty()) {
        formatted += " -> ";
    }
    formatted += terminal_label;
    return formatted;
}

bool SearchSceneDependencyCycleByPath(
        SceneCycleSearchState& state,
        const std::string& raw_path,
        bool incoming_is_relative,
        std::size_t incoming_up_dip,
        bool require_exists,
        bool must_be_scene,
        const std::vector<std::string>& required_types,
        std::vector<std::string>& chain,
        std::string* out_cycle_chain) {
    if (raw_path.empty() || !IsSceneFormatPath(raw_path)) {
        return false;
    }
    const std::string logical_path = NormalizeResourcePath(raw_path);
    if (logical_path.empty()) {
        return false;
    }
    const std::string current_canonical = CanonicalizeSceneDependencyPath(logical_path);
    if (current_canonical.empty()) {
        return false;
    }
    const std::string current_label = FormatSceneDependencyLabel(logical_path, current_canonical);
    if (current_canonical == state.canonical_target) {
        if (out_cycle_chain != nullptr) {
            *out_cycle_chain = FormatCycleChain(chain, current_label);
        }
        return true;
    }
    if (state.active_logical_paths.contains(logical_path)) {
        if (out_cycle_chain != nullptr) {
            *out_cycle_chain = FormatCycleChain(chain, current_label);
        }
        return true;
    }
    if (const auto completed_it = state.completed_logical_paths.find(logical_path);
        completed_it != state.completed_logical_paths.end()) {
        std::string type_error;
        if (!CheckResolvedDocumentTypeRequirements(
                    logical_path, completed_it->second, must_be_scene, required_types, &type_error)) {
            if (out_cycle_chain != nullptr) {
                *out_cycle_chain = FormatCycleChain(chain, current_label + " [" + type_error + "]");
            }
            return true;
        }
        return false;
    }

    ActiveSceneFrame frame = BuildActiveSceneFrame(
            logical_path, current_canonical, state.active_stack, incoming_is_relative, incoming_up_dip);
    if (IsProvenInfiniteSymlinkRecursion(state.active_stack, frame)) {
        if (out_cycle_chain != nullptr) {
            *out_cycle_chain = FormatCycleChain(
                    chain, current_label + " [unbounded symlink recursion]");
        }
        return true;
    }
    if (state.active_stack.size() >= kMaxSceneDependencyDepth) {
        if (out_cycle_chain != nullptr) {
            *out_cycle_chain = FormatCycleChain(
                    chain, current_label + " [dependency depth limit exceeded]");
        }
        return true;
    }
    if (state.visit_count >= kMaxSceneDependencyVisits) {
        if (out_cycle_chain != nullptr) {
            *out_cycle_chain = FormatCycleChain(
                    chain, current_label + " [dependency scan limit exceeded]");
        }
        return true;
    }

    state.active_logical_paths.insert(logical_path);
    ScopedSetEntryGuard<std::unordered_set<std::string>, std::string> active_path_guard{
            &state.active_logical_paths, logical_path, true};
    ++state.visit_count;
    state.active_stack.push_back(std::move(frame));
    ScopedActiveFrameGuard frame_guard{&state.active_stack};
    chain.push_back(current_label);
    ScopedChainLabelGuard chain_guard{&chain, true};

    std::vector<OnDiskSceneDependencyEdge> disk_edges;
    SceneDocumentResolvedType resolved_type;
    std::string read_error;
    const OnDiskSceneDependencyReadStatus read_status =
            TryReadOnDiskSceneDependencies(logical_path, &disk_edges, &resolved_type, &read_error);
    if (read_status == OnDiskSceneDependencyReadStatus::Error) {
        if (out_cycle_chain != nullptr) {
            *out_cycle_chain = FormatCycleChain(
                    chain, "[" + (read_error.empty() ? std::string("unreadable dependency") : read_error) + "]");
        }
        return true;
    }
    if (read_status == OnDiskSceneDependencyReadStatus::NotFound) {
        if (require_exists) {
            if (out_cycle_chain != nullptr) {
                *out_cycle_chain = FormatCycleChain(
                        chain, "[missing scene/resource dependency '" + logical_path + "']");
            }
            return true;
        }
        return false;
    }
    {
        std::string type_error;
        if (!CheckResolvedDocumentTypeRequirements(
                    logical_path, resolved_type, must_be_scene, required_types, &type_error)) {
            if (out_cycle_chain != nullptr) {
                *out_cycle_chain = FormatCycleChain(chain, "[" + type_error + "]");
            }
            return true;
        }
    }
    for (const OnDiskSceneDependencyEdge& edge : disk_edges) {
        if (SearchSceneDependencyCycleByPath(
                    state,
                    edge.resolved_path,
                    edge.is_relative,
                    edge.up_dip,
                    true,
                    edge.must_be_scene,
                    edge.required_types,
                    chain,
                    out_cycle_chain)) {
            return true;
        }
    }
    state.completed_logical_paths.emplace(logical_path, std::move(resolved_type));
    return false;
}

bool SearchSceneDependencyCycle(
        SceneCycleSearchState& state,
        const Ref<PackedScene>& current_scene,
        std::vector<std::string>& chain,
        std::string* out_cycle_chain) {
    if (!current_scene.IsValid()) {
        return false;
    }
    const std::string& resolved_path = current_scene->GetResolvedPath();
    const std::string clean_resolved_path =
            (!resolved_path.empty() && resolved_path.find("::") == std::string::npos)
                    ? resolved_path
                    : std::string();
    const std::string raw_scene_path = current_scene->GetPath();
    const std::string clean_logical_scene_path =
            (!raw_scene_path.empty() && raw_scene_path.find("::") == std::string::npos)
                    ? raw_scene_path
                    : std::string();
    std::string current_raw_path = clean_resolved_path;
    if (!clean_logical_scene_path.empty()) {
        if (clean_resolved_path.empty() ||
            CanonicalizeSceneDependencyPath(clean_logical_scene_path) ==
                    CanonicalizeSceneDependencyPath(clean_resolved_path)) {
            current_raw_path = clean_logical_scene_path;
        }
    }
    const std::string current_logical =
            !current_raw_path.empty() ? NormalizeResourcePath(current_raw_path) : std::string();
    const std::string current_canonical = CanonicalizeSceneDependencyPath(
            current_logical.empty() ? current_raw_path : current_logical);
    const std::string current_label = FormatSceneDependencyLabel(
            current_logical.empty() ? current_raw_path : current_logical, current_canonical);

    if (!current_canonical.empty() && current_canonical == state.canonical_target) {
        if (out_cycle_chain != nullptr) {
            *out_cycle_chain = FormatCycleChain(chain, current_label);
        }
        return true;
    }
    if (state.active_scenes.contains(current_scene.Get())) {
        if (out_cycle_chain != nullptr) {
            *out_cycle_chain = FormatCycleChain(
                    chain, current_label.empty() ? std::string("<scene>") : current_label);
        }
        return true;
    }
    if (!current_logical.empty() && state.active_logical_paths.contains(current_logical)) {
        if (out_cycle_chain != nullptr) {
            *out_cycle_chain = FormatCycleChain(chain, current_label);
        }
        return true;
    }
    if (state.completed_scenes.contains(current_scene.Get())) {
        return false;
    }
    if (!current_logical.empty()) {
        if (const auto completed_it = state.completed_logical_paths.find(current_logical);
            completed_it != state.completed_logical_paths.end()) {
            std::string type_error;
            if (!CheckResolvedDocumentTypeRequirements(
                        current_logical, completed_it->second, true, {"PackedScene"}, &type_error)) {
                if (out_cycle_chain != nullptr) {
                    *out_cycle_chain = FormatCycleChain(chain, current_label + " [" + type_error + "]");
                }
                return true;
            }
            return false;
        }
    }
    if (state.active_stack.size() >= kMaxSceneDependencyDepth ||
        state.active_scenes.size() >= kMaxSceneDependencyDepth) {
        if (out_cycle_chain != nullptr) {
            *out_cycle_chain = FormatCycleChain(
                    chain,
                    (current_label.empty() ? std::string("<scene>") : current_label) +
                            " [dependency depth limit exceeded]");
        }
        return true;
    }
    if (state.visit_count >= kMaxSceneDependencyVisits) {
        if (out_cycle_chain != nullptr) {
            *out_cycle_chain = FormatCycleChain(
                    chain,
                    (current_label.empty() ? std::string("<scene>") : current_label) +
                            " [dependency scan limit exceeded]");
        }
        return true;
    }

    state.active_scenes.insert(current_scene.Get());
    ScopedSetEntryGuard<std::unordered_set<const PackedScene*>, const PackedScene*> active_scene_guard{
            &state.active_scenes, current_scene.Get(), true};
    ScopedSetEntryGuard<std::unordered_set<std::string>, std::string> active_path_guard;
    if (!current_logical.empty()) {
        state.active_logical_paths.insert(current_logical);
        active_path_guard.set = &state.active_logical_paths;
        active_path_guard.key = current_logical;
        active_path_guard.active = true;
    }
    ++state.visit_count;

    ScopedActiveFrameGuard frame_guard;
    if (!current_logical.empty() && !current_canonical.empty()) {
        state.active_stack.push_back(BuildActiveSceneFrame(
                current_logical, current_canonical, state.active_stack, false, 0));
        frame_guard.stack = &state.active_stack;
    }

    const bool pushed_label = !current_label.empty();
    if (pushed_label) {
        chain.push_back(current_label);
    }
    ScopedChainLabelGuard chain_guard{&chain, pushed_label};

    // Prefer the authoritative on-disk dependency graph when the referenced scene file exists so
    // stale in-memory PackedScene caches (e.g. from another EngineContext saving a mutual link)
    // cannot miss a cycle that would fail on reload.
    std::vector<OnDiskSceneDependencyEdge> disk_edges;
    SceneDocumentResolvedType resolved_type;
    std::string read_error;
    const OnDiskSceneDependencyReadStatus read_status =
            !current_logical.empty()
                    ? TryReadOnDiskSceneDependencies(current_logical, &disk_edges, &resolved_type, &read_error)
                    : OnDiskSceneDependencyReadStatus::NotFound;
    if (read_status == OnDiskSceneDependencyReadStatus::Error) {
        if (out_cycle_chain != nullptr) {
            *out_cycle_chain = FormatCycleChain(
                    chain, "[" + (read_error.empty() ? std::string("unreadable dependency") : read_error) + "]");
        }
        return true;
    }
    if (read_status == OnDiskSceneDependencyReadStatus::Ok) {
        std::string type_error;
        if (!CheckResolvedDocumentTypeRequirements(
                    current_logical, resolved_type, true, {"PackedScene"}, &type_error)) {
            if (out_cycle_chain != nullptr) {
                *out_cycle_chain = FormatCycleChain(chain, "[" + type_error + "]");
            }
            return true;
        }
        for (const OnDiskSceneDependencyEdge& edge : disk_edges) {
            if (SearchSceneDependencyCycleByPath(
                        state,
                        edge.resolved_path,
                        edge.is_relative,
                        edge.up_dip,
                        true,
                        edge.must_be_scene,
                        edge.required_types,
                        chain,
                        out_cycle_chain)) {
                return true;
            }
        }
        state.completed_logical_paths.emplace(current_logical, std::move(resolved_type));
    } else {
        const Ref<SceneState> scene_state = current_scene->GetState();
        if (scene_state.IsValid()) {
            for (std::size_t i = 0; i < scene_state->GetNodeCount(); ++i) {
                const Ref<PackedScene> dep = scene_state->GetNodeInstance(i);
                if (!dep.IsValid()) {
                    continue;
                }
                if (SearchSceneDependencyCycle(
                            state,
                            dep,
                            chain,
                            out_cycle_chain)) {
                    return true;
                }
            }
        }
    }

    state.completed_scenes.insert(current_scene.Get());
    return false;
}

void CollectOnDiskSceneDependenciesRecursive(
        const std::string& raw_path,
        bool incoming_is_relative,
        std::size_t incoming_up_dip,
        bool require_exists,
        bool must_be_scene,
        const std::vector<std::string>& required_types,
        SceneDependencyScanState& state,
        std::unordered_set<std::string>* out_resolved_paths) {
    if (raw_path.empty() || out_resolved_paths == nullptr || !IsSceneFormatPath(raw_path)) {
        return;
    }
    const std::string logical_path = NormalizeResourcePath(raw_path);
    if (logical_path.empty()) {
        return;
    }
    const std::string canonical = ResolveAbsoluteResourcePath(logical_path);
    if (canonical.empty()) {
        return;
    }
    out_resolved_paths->insert(canonical);

    if (state.active_logical_paths.contains(logical_path)) {
        state.MarkIncomplete("Cyclic scene dependency detected at '" + logical_path + "'.");
        return;
    }
    if (state.failed_logical_paths.contains(logical_path)) {
        return;
    }
    if (const auto finished_it = state.finished_logical_paths.find(logical_path);
        finished_it != state.finished_logical_paths.end()) {
        std::string type_error;
        if (!CheckResolvedDocumentTypeRequirements(
                    logical_path, finished_it->second, must_be_scene, required_types, &type_error)) {
            state.MarkIncomplete(type_error);
        }
        return;
    }

    ActiveSceneFrame frame = BuildActiveSceneFrame(
            logical_path, canonical, state.active_stack, incoming_is_relative, incoming_up_dip);
    if (IsProvenInfiniteSymlinkRecursion(state.active_stack, frame)) {
        state.MarkIncomplete("Unbounded symlink recursion detected at '" + logical_path + "'.");
        return;
    }
    if (state.active_stack.size() >= kMaxSceneDependencyDepth) {
        state.MarkIncomplete("Scene dependency recursion depth limit exceeded at '" + logical_path + "'.");
        return;
    }
    if (state.visit_count >= kMaxSceneDependencyVisits) {
        state.MarkIncomplete("Scene dependency scan limit exceeded at '" + logical_path + "'.");
        return;
    }

    state.active_logical_paths.insert(logical_path);
    ScopedSetEntryGuard<std::unordered_set<std::string>, std::string> active_path_guard{
            &state.active_logical_paths, logical_path, true};
    ++state.visit_count;
    state.active_stack.push_back(std::move(frame));
    ScopedActiveFrameGuard frame_guard{&state.active_stack};

    std::vector<OnDiskSceneDependencyEdge> disk_edges;
    SceneDocumentResolvedType resolved_type;
    std::string read_error;
    const OnDiskSceneDependencyReadStatus read_status =
            TryReadOnDiskSceneDependencies(logical_path, &disk_edges, &resolved_type, &read_error);
    if (read_status == OnDiskSceneDependencyReadStatus::Error) {
        state.MarkIncomplete(read_error.empty()
                                     ? ("Failed to read scene dependency '" + logical_path + "'.")
                                     : read_error);
        state.failed_logical_paths.insert(logical_path);
        return;
    }
    if (read_status == OnDiskSceneDependencyReadStatus::NotFound) {
        if (require_exists) {
            state.MarkIncomplete(
                    "Referenced scene/resource dependency '" + logical_path + "' does not exist on disk.");
            state.failed_logical_paths.insert(logical_path);
        }
        return;
    }
    {
        std::string type_error;
        if (!CheckResolvedDocumentTypeRequirements(
                    logical_path, resolved_type, must_be_scene, required_types, &type_error)) {
            state.MarkIncomplete(type_error);
        }
    }
    for (const OnDiskSceneDependencyEdge& edge : disk_edges) {
        CollectOnDiskSceneDependenciesRecursive(
                edge.resolved_path,
                edge.is_relative,
                edge.up_dip,
                true,
                edge.must_be_scene,
                edge.required_types,
                state,
                out_resolved_paths);
    }
    state.finished_logical_paths.emplace(logical_path, std::move(resolved_type));
}

void CollectReferencedScenePathsFromScene(
        const Ref<PackedScene>& scene,
        SceneDependencyScanState& state,
        std::unordered_set<std::string>* out_resolved_paths) {
    if (!scene.IsValid() || out_resolved_paths == nullptr) {
        return;
    }
    if (state.active_scenes.contains(scene.Get())) {
        state.MarkIncomplete("Cyclic in-memory scene dependency detected.");
        return;
    }
    if (state.finished_scenes.contains(scene.Get())) {
        return;
    }
    state.active_scenes.insert(scene.Get());
    ScopedSetEntryGuard<std::unordered_set<const PackedScene*>, const PackedScene*> active_scene_guard{
            &state.active_scenes, scene.Get(), true};

    const std::string raw_scene_path = scene->GetPath();
    const std::string logical_scene_path =
            (!raw_scene_path.empty() && raw_scene_path.find("::") == std::string::npos)
                    ? raw_scene_path
                    : std::string();
    const std::string& resolved_key = scene->GetResolvedPath();
    const std::string clean_resolved_key =
            (!resolved_key.empty() && resolved_key.find("::") == std::string::npos)
                    ? resolved_key
                    : std::string();

    const std::string canonical_from_logical =
            !logical_scene_path.empty()
                    ? ResolveAbsoluteResourcePath(logical_scene_path)
                    : std::string();
    const std::string canonical_from_key =
            !clean_resolved_key.empty()
                    ? ResolveAbsoluteResourcePath(clean_resolved_key)
                    : std::string();

    if (!logical_scene_path.empty()) {
        if (!canonical_from_logical.empty()) {
            out_resolved_paths->insert(canonical_from_logical);
        }
        // Scan via the logical resource path first so relative __EXT_RESOURCES__ resolve from
        // the symlink's directory, matching ResourceFormatLoaderSceneInstance.
        CollectOnDiskSceneDependenciesRecursive(
                logical_scene_path, false, 0, false, true, {"PackedScene"}, state, out_resolved_paths);
    }
    if (!clean_resolved_key.empty()) {
        if (!canonical_from_key.empty()) {
            out_resolved_paths->insert(canonical_from_key);
        }
        if (logical_scene_path.empty() || canonical_from_key != canonical_from_logical) {
            CollectOnDiskSceneDependenciesRecursive(
                    clean_resolved_key, false, 0, false, true, {"PackedScene"}, state, out_resolved_paths);
        }
    }
    const Ref<SceneState> scene_state = scene->GetState();
    if (scene_state.IsValid()) {
        for (std::size_t i = 0; i < scene_state->GetNodeCount(); ++i) {
            const SceneState::NodeData* node_data = scene_state->GetNodeData(i);
            if (node_data != nullptr && node_data->instance.IsValid()) {
                CollectReferencedScenePathsFromScene(
                        node_data->instance, state, out_resolved_paths);
            }
        }
    }
    state.finished_scenes.insert(scene.Get());
}

} // namespace

bool PackedScene::CollectReferencedScenePaths(
        const Ref<PackedScene>& scene,
        std::unordered_set<std::string>* out_resolved_paths,
        std::string* out_error) {
    if (out_error != nullptr) {
        out_error->clear();
    }
    if (out_resolved_paths == nullptr) {
        if (out_error != nullptr) {
            *out_error = "Output resolved path set is null.";
        }
        return false;
    }
    if (!scene.IsValid()) {
        return true;
    }
    SceneDependencyScanState state;
    CollectReferencedScenePathsFromScene(scene, state, out_resolved_paths);
    if (!state.complete && out_error != nullptr) {
        *out_error = state.error;
    }
    return state.complete;
}

bool PackedScene::CollectReferencedScenePaths(
        const std::string& scene_path,
        std::unordered_set<std::string>* out_resolved_paths,
        std::string* out_error) {
    if (out_error != nullptr) {
        out_error->clear();
    }
    if (out_resolved_paths == nullptr) {
        if (out_error != nullptr) {
            *out_error = "Output resolved path set is null.";
        }
        return false;
    }
    if (scene_path.empty()) {
        return true;
    }
    SceneDependencyScanState state;
    CollectOnDiskSceneDependenciesRecursive(
            scene_path, false, 0, false, false, {}, state, out_resolved_paths);
    if (!state.complete && out_error != nullptr) {
        *out_error = state.error;
    }
    return state.complete;
}

bool PackedScene::CollectReferencedScenePaths(
        const Node* root,
        std::unordered_set<std::string>* out_resolved_paths,
        std::string* out_error) {
    if (out_error != nullptr) {
        out_error->clear();
    }
    if (out_resolved_paths == nullptr) {
        if (out_error != nullptr) {
            *out_error = "Output resolved path set is null.";
        }
        return false;
    }
    if (root == nullptr) {
        return true;
    }
    SceneDependencyScanState state;

    auto visit_node = [&](const Node* node, auto&& self_ref) -> void {
        if (node == nullptr) {
            return;
        }
        if (const Ref<PackedScene> inst = node->GetSceneInstance(); inst.IsValid()) {
            CollectReferencedScenePathsFromScene(inst, state, out_resolved_paths);
        }
        for (const auto& attachment : node->GetUnresolvedInstanceAttachments()) {
            if (attachment.subtree.IsValid()) {
                CollectReferencedScenePathsFromScene(attachment.subtree, state, out_resolved_paths);
            }
        }
        for (std::size_t i = 0; i < node->GetChildCount(); ++i) {
            self_ref(node->GetChild(static_cast<int>(i)), self_ref);
        }
    };

    visit_node(root, visit_node);
    if (!state.complete && out_error != nullptr) {
        *out_error = state.error;
    }
    return state.complete;
}

bool PackedScene::WouldCreateSceneDependencyCycle(
        const std::string& target_scene_path,
        const Ref<PackedScene>& candidate_scene,
        std::string* out_cycle_chain) {
    if (out_cycle_chain != nullptr) {
        out_cycle_chain->clear();
    }
    if (target_scene_path.empty() || !candidate_scene.IsValid()) {
        return false;
    }
    const std::string canonical_target = CanonicalizeSceneDependencyPath(target_scene_path);
    if (canonical_target.empty()) {
        return false;
    }

    SceneCycleSearchState state;
    state.canonical_target = canonical_target;
    std::vector<std::string> chain;
    chain.push_back(FormatSceneDependencyLabel(target_scene_path, canonical_target));
    return SearchSceneDependencyCycle(
            state,
            candidate_scene,
            chain,
            out_cycle_chain);
}

bool PackedScene::WouldDependencyPathCreateSceneCycle(
        const std::string& target_scene_path,
        const std::string& dependency_path,
        std::string* out_cycle_chain,
        bool require_exists) {
    if (out_cycle_chain != nullptr) {
        out_cycle_chain->clear();
    }
    if (target_scene_path.empty() || dependency_path.empty() || !IsSceneFormatPath(dependency_path)) {
        return false;
    }
    const std::string canonical_target = CanonicalizeSceneDependencyPath(target_scene_path);
    if (canonical_target.empty()) {
        return false;
    }

    SceneCycleSearchState state;
    state.canonical_target = canonical_target;
    std::vector<std::string> chain;
    chain.push_back(FormatSceneDependencyLabel(target_scene_path, canonical_target));
    return SearchSceneDependencyCycleByPath(
            state,
            dependency_path,
            false,
            0,
            require_exists,
            false,
            {},
            chain,
            out_cycle_chain);
}

bool PackedScene::HasSceneDependencyCycleForSaveTarget(
        const std::string& target_scene_path,
        const Ref<PackedScene>& packed_scene,
        std::string* out_cycle_chain) {
    if (out_cycle_chain != nullptr) {
        out_cycle_chain->clear();
    }
    if (target_scene_path.empty() || !packed_scene.IsValid() || !packed_scene->GetState().IsValid()) {
        return false;
    }
    const std::string canonical_target = CanonicalizeSceneDependencyPath(target_scene_path);
    if (canonical_target.empty()) {
        return false;
    }

    const Ref<SceneState> scene_state = packed_scene->GetState();
    const std::string target_local_path = NormalizeResourcePath(target_scene_path);
    const std::string target_label = FormatSceneDependencyLabel(target_scene_path, canonical_target);
    SceneCycleSearchState search_state;
    search_state.canonical_target = canonical_target;
    for (std::size_t i = 0; i < scene_state->GetNodeCount(); ++i) {
        const Ref<PackedScene> dep = scene_state->GetNodeInstance(i);
        if (!dep.IsValid()) {
            continue;
        }
        const std::string raw_dep_path = dep->GetPath();
        if (!raw_dep_path.empty() && raw_dep_path.find("::") == std::string::npos) {
            const std::string resolved_dep_path =
                    ResolveExternalResourcePath(target_local_path, raw_dep_path);
            if (!resolved_dep_path.empty() && IsSceneFormatPath(resolved_dep_path)) {
                std::vector<std::string> path_chain{target_label};
                if (SearchSceneDependencyCycleByPath(
                            search_state,
                            resolved_dep_path,
                            false,
                            0,
                            true,
                            true,
                            {"PackedScene"},
                            path_chain,
                            out_cycle_chain)) {
                    return true;
                }
                continue;
            }
        }
        std::vector<std::string> chain{target_label};
        if (SearchSceneDependencyCycle(
                    search_state,
                    dep,
                    chain,
                    out_cycle_chain)) {
            return true;
        }
    }
    return false;
}

bool PackedScene::ValidateSerializedDocumentForSave(
        const std::string& target_scene_path,
        const Json& document,
        std::string* out_error) {
    if (out_error != nullptr) {
        out_error->clear();
    }
    const std::string target_local_path = NormalizeResourcePath(target_scene_path);
    SceneDocumentValidatedSummary summary;
    std::string doc_error;
    if (!ValidateMigratedSceneDocument(document, target_local_path, &summary, &doc_error)) {
        if (out_error != nullptr) {
            *out_error = std::move(doc_error);
        }
        return false;
    }

    const std::string canonical_target = CanonicalizeSceneDependencyPath(target_scene_path);
    const std::string target_label = FormatSceneDependencyLabel(target_scene_path, canonical_target);
    SceneCycleSearchState search_state;
    search_state.canonical_target = canonical_target;

    for (const SceneDocumentExternalResourceEntry& entry : summary.ext_resources) {
        if (!IsSceneFormatPath(entry.resolved_path)) {
            continue;
        }
        const bool is_relative =
                entry.raw_path.find("://") == std::string::npos && IsRelativePath(entry.raw_path);
        const std::size_t up_dip = is_relative ? ComputeRelativeUpDip(entry.raw_path) : 0;
        const bool must_be_scene = summary.instance_ext_ids.contains(entry.id);
        std::vector<std::string> required_types;
        if (const auto req_it = summary.ext_required_types.find(entry.id);
            req_it != summary.ext_required_types.end()) {
            required_types = req_it->second;
        }
        std::vector<std::string> chain{target_label};
        std::string cycle_chain;
        if (SearchSceneDependencyCycleByPath(
                    search_state,
                    entry.resolved_path,
                    is_relative,
                    up_dip,
                    true,
                    must_be_scene,
                    required_types,
                    chain,
                    &cycle_chain)) {
            if (out_error != nullptr) {
                *out_error = "invalid or cyclic external dependency detected (" + cycle_chain + ").";
            }
            return false;
        }
    }
    return true;
}

void PackedScene::DispatchSceneInstantiated(const std::vector<Node*>& pending_nodes) {
    for (Node* node : pending_nodes) {
        if (node != nullptr) {
            node->OnSceneInstantiated();
        }
    }
}

Node* PackedScene::Instantiate() const {
    std::vector<Node*> pending_instantiated;
    Node* root = InstantiateDeferred(&pending_instantiated);
    if (root == nullptr) {
        return nullptr;
    }
    DispatchSceneInstantiated(pending_instantiated);
    return root;
}

Node* PackedScene::InstantiateDeferred(std::vector<Node*>* out_pending_instantiated) const {
    std::unordered_set<const PackedScene*> visiting;
    return InstantiateInternal(visiting, out_pending_instantiated);
}

Node* PackedScene::InstantiateInternal(
        std::unordered_set<const PackedScene*>& visiting,
        std::vector<Node*>* out_pending_instantiated) const {
    if (!state_.IsValid() || state_->GetNodeCount() == 0) {
        LOG_ERROR("PackedScene instantiate failed: empty or invalid SceneState.");
        return nullptr;
    }

    if (!visiting.insert(this).second) {
        LOG_ERROR("PackedScene instantiate failed: cyclic PackedScene dependency detected.");
        return nullptr;
    }
    struct VisitingGuard {
        std::unordered_set<const PackedScene*>* set = nullptr;
        const PackedScene* key = nullptr;
        ~VisitingGuard() {
            if (set != nullptr) {
                set->erase(key);
            }
        }
    } visiting_guard{&visiting, this};

    InstantiationContext ctx{state_.Get(), &visiting};
    if (!ctx.ValidateAndPartitionTopology()) {
        return nullptr;
    }

    return ctx.InstantiateSubtree(static_cast<std::size_t>(ctx.root_index), out_pending_instantiated);
}

} 

GOBOT_REGISTRATION {

    QuickEnumeration_<PropertyOverrideStatus>("PropertyOverrideStatus");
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
