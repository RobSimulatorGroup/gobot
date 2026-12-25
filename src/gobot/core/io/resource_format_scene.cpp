/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * This file is created by Qiqi Wu, 22-12-11
 * SPDX-License-Identifier: Apache-2.0
 */

#include "gobot/core/io/resource_format_scene.hpp"
#include "gobot/core/io/resource_import_files.hpp"
#include "gobot/core/io/scene_document_migration.hpp"
#include <atomic>
#include <cerrno>
#include <cstdio>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <limits>
#include <sys/stat.h>
#include <unistd.h>
#include "gobot/scene/resources/packed_scene.hpp"
#include "gobot/core/config/project_setting.hpp"
#include "gobot/log.hpp"
#include "gobot/core/types.hpp"
#include "gobot/type_categroy.hpp"
#include "gobot/core/io/variant_serializer.hpp"
#include "gobot/scene/node.hpp"
#include "gobot/core/string_utils.hpp"
#include "gobot/error_macros.hpp"

namespace gobot {

namespace {

constexpr std::string_view kResourcePathPropertyName = "resource_path";

bool IsResourceIdentityProperty(std::string_view property_name) {
    return property_name == kResourcePathPropertyName;
}

bool ShouldSerializeResourceProperty(std::string_view property_name, bool main_resource) {
    return main_resource || !IsResourceIdentityProperty(property_name);
}

bool HasValidHierarchy(const SceneState& state) {
    const auto count = state.GetNodeCount();
    std::vector<int> parents;
    parents.reserve(count);
    for (std::size_t i = 0; i < count; ++i) {
        const SceneState::NodeData* node_data = state.GetNodeData(i);
        if (node_data == nullptr) {
            return false;
        }
        parents.push_back(node_data->parent);
    }
    return ValidateSceneDocumentNodeHierarchy(parents);
}

bool IsRefWrapperType(const Type& type) {
    if (type.is_wrapper() && type.get_wrapper_holder_type() == WrapperHolderType::Ref) {
        return true;
    }
    const Type raw_type = type.get_raw_type();
    return raw_type.is_wrapper() && raw_type.get_wrapper_holder_type() == WrapperHolderType::Ref;
}

PropertyInfo GetScenePropertyInfo(const Property& property) {
    PropertyInfo property_info;
    if (!property.is_valid()) {
        return property_info;
    }
    const Variant metadata = property.get_metadata(PROPERTY_INFO_KEY);
    if (metadata.is_valid()) {
        property_info = metadata.get_value<PropertyInfo>();
    }
    return property_info;
}

bool ShouldInterpretUnresolvedValueAsResource(
        const std::string& property_name,
        const Ref<Resource>& resource) {
    if (property_name.empty() || !resource.IsValid()) {
        return false;
    }

    const Type node_base = Type::get<Node>();
    const Type actual_resource_type = resource->GetType();
    if (!node_base.is_valid() || !actual_resource_type.is_valid()) {
        return false;
    }

    std::vector<Type> candidate_types;
    candidate_types.push_back(node_base);
    for (const Type& derived : node_base.get_derived_classes()) {
        candidate_types.push_back(derived);
    }

    USING_ENUM_BITWISE_OPERATORS;
    bool has_matching_resource_prop = false;
    bool has_string_prop = false;
    for (const Type& candidate_type : candidate_types) {
        const Property prop = candidate_type.get_property(property_name);
        if (!prop.is_valid() || prop.is_readonly()) {
            continue;
        }
        const PropertyInfo info = GetScenePropertyInfo(prop);
        if (!static_cast<bool>(info.usage & PropertyUsageFlags::Storage) ||
            !info.instance_overridable) {
            continue;
        }
        const Type prop_type = prop.get_type();
        if (prop_type == Type::get<std::string>()) {
            has_string_prop = true;
            continue;
        }
        if (IsRefWrapperType(prop_type)) {
            const Type expected_resource_type = prop_type.get_wrapped_type().get_raw_type();
            if (expected_resource_type.is_valid() &&
                (actual_resource_type == expected_resource_type ||
                 actual_resource_type.is_derived_from(expected_resource_type))) {
                has_matching_resource_prop = true;
            }
        }
    }

    return has_matching_resource_prop && !has_string_prop;
}

} // namespace

struct ResourceFormatLoaderSceneInstance::Transaction {
    using CacheMode = ResourceFormatLoader::CacheMode;

    struct Update {
        std::string path;
        std::string id;
        Ref<Resource> staged;
        Ref<Resource> target;
        CacheMode mode;
    };

    std::vector<Update> updates;
    std::unordered_map<std::string, Ref<Resource>> files;
    std::unordered_set<std::string> reading;
    std::unordered_map<const PackedScene*, Ref<PackedScene>> staged_scenes;
    std::unordered_map<const PackedScene*, Ref<PackedScene>> preview_scenes;
    ResourceImportFiles imports;

    Ref<Resource> Stage(const Ref<Resource>& staged, const std::string& path, CacheMode mode,
                        const std::string& id = {}) {
        Ref<Resource> target = staged;
        if (mode == CacheMode::Replace) {
            auto cached = ResourceCache::GetRef(path);
            if (cached.IsValid() && cached->GetType() == staged->GetType()) {
                target = cached;
            }
        }
        if (target != staged) {
            if (auto target_scene = dynamic_pointer_cast<PackedScene>(target); target_scene.IsValid()) {
                if (auto staged_scene = dynamic_pointer_cast<PackedScene>(staged); staged_scene.IsValid()) {
                    staged_scenes[target_scene.Get()] = staged_scene;
                    preview_scenes.clear();
                }
            }
        }
        updates.push_back({path, id, staged, target, mode});
        return target;
    }

    // Returns a read-only view of `scene` that reflects all PackedScene states staged
    // in this transaction (including transitively nested instances) without mutating any
    // cached target before Commit().
    Ref<PackedScene> ResolveInspectionScene(
            const Ref<PackedScene>& scene,
            std::unordered_set<const PackedScene*>* visiting = nullptr) {
        if (!scene.IsValid() || staged_scenes.empty()) {
            return scene;
        }
        if (const auto cached_it = preview_scenes.find(scene.Get()); cached_it != preview_scenes.end()) {
            return cached_it->second;
        }

        std::unordered_set<const PackedScene*> local_visiting;
        if (visiting == nullptr) {
            visiting = &local_visiting;
        }
        if (!visiting->insert(scene.Get()).second) {
            return scene;
        }
        struct VisitingGuard {
            std::unordered_set<const PackedScene*>* set = nullptr;
            const PackedScene* key = nullptr;
            ~VisitingGuard() {
                if (set != nullptr) {
                    set->erase(key);
                }
            }
        } guard{visiting, scene.Get()};

        Ref<PackedScene> source = scene;
        if (const auto staged_it = staged_scenes.find(scene.Get()); staged_it != staged_scenes.end()) {
            source = staged_it->second;
        }

        const Ref<SceneState> source_state = source.IsValid() ? source->GetState() : Ref<SceneState>();
        if (!source_state.IsValid()) {
            preview_scenes.emplace(scene.Get(), source);
            return source;
        }

        bool any_child_remapped = false;
        std::vector<Ref<PackedScene>> resolved_children(source_state->GetNodeCount());
        for (std::size_t i = 0; i < source_state->GetNodeCount(); ++i) {
            const SceneState::NodeData* child_data = source_state->GetNodeData(i);
            if (child_data != nullptr && child_data->instance.IsValid()) {
                Ref<PackedScene> resolved_child = ResolveInspectionScene(child_data->instance, visiting);
                if (resolved_child.Get() != child_data->instance.Get()) {
                    any_child_remapped = true;
                }
                resolved_children[i] = std::move(resolved_child);
            }
        }

        Ref<PackedScene> result = source;
        if (any_child_remapped) {
            Ref<PackedScene> preview = MakeRef<PackedScene>();
            Ref<SceneState> preview_state = preview->GetState();
            for (std::size_t i = 0; i < source_state->GetNodeCount(); ++i) {
                const SceneState::NodeData* child_data = source_state->GetNodeData(i);
                if (child_data == nullptr) {
                    continue;
                }
                SceneState::NodeData copy = *child_data;
                if (resolved_children[i].IsValid()) {
                    copy.instance = resolved_children[i];
                }
                preview_state->AddNode(copy);
            }
            result = std::move(preview);
        }

        preview_scenes.emplace(scene.Get(), result);
        return result;
    }

    bool Commit(const Ref<Resource>& main_resource) {
        if (!imports.Commit()) {
            return false;
        }
        // References already point at their final targets. Publish dependencies before their users.
        for (const auto& update : updates) {
            if (update.target != update.staged) {
                if (auto scene = dynamic_pointer_cast<PackedScene>(update.target); scene.IsValid()) {
                    scene->SetState(dynamic_pointer_cast<PackedScene>(update.staged)->GetState());
                } else {
                    update.target->CopyFrom(update.staged);
                }
            }
            if (!update.id.empty()) {
                update.target->SetUniqueId(update.id);
            }
            if (update.mode == CacheMode::Ignore) {
                if (update.target != main_resource) {
                    update.target->SetPathWithoutCache(update.path);
                }
            } else {
                update.target->SetPath(update.path, update.mode == CacheMode::Replace);
            }
        }
        return true;
    }
};

ResourceFormatLoaderSceneInstance::ResourceFormatLoaderSceneInstance() = default;

bool ResourceFormatLoaderSceneInstance::LoadResource() {
    Transaction transaction;
    transaction.reading.insert(local_path_);
    if (!ReadDocument(transaction)) {
        return false;
    }
    return transaction.Commit(resource_);
}

bool ResourceFormatLoaderSceneInstance::ReadDocument(Transaction& transaction) {
    Json json;
    try {
        json = Json::parse(file_context_);
    } catch (const Json::exception& e) {
        LOG_ERROR("Failed to parse scene/resource JSON '{}': {}", local_path_, e.what());
        return false;
    }

    SceneDocumentValidatedSummary validated_summary;
    std::string doc_error;
    if (!ValidateSceneDocument(json, local_path_, &validated_summary, &doc_error, true)) {
        LOG_ERROR("{}", doc_error);
        return false;
    }
    if (validated_summary.migrated) {
        LOG_INFO("Migrated scene/resource '{}' in memory from format version {} to {}.",
                 local_path_,
                 validated_summary.source_version,
                 kSceneDocumentCurrentVersion);
    }

    is_scene_ = (validated_summary.kind == SceneDocumentKind::Scene);
    res_type_ = json["__TYPE__"].get<std::string>();

    for (const auto& entry : validated_summary.ext_resources) {
        const std::string& path = entry.resolved_path;
        const std::string& type = entry.type;
        const std::string& id = entry.id;
        const auto extension = ToLower(std::filesystem::path(path).extension().string());
        const bool scene_format = extension == ".jscn" || extension == ".jres";
        using CacheMode = ResourceFormatLoader::CacheMode;
        // External assets normally retain their shared identity. Scene instances must read
        // fresh authored state for Replace and must stay isolated for Ignore.
        const CacheMode mode = type == "PackedScene" ? cache_mode_ : CacheMode::Reuse;
        Ref<Resource> res;
        if (const auto found = transaction.files.find(path); found != transaction.files.end()) {
            res = found->second;
        } else {
            if (mode == CacheMode::Reuse &&
                (cache_mode_ != CacheMode::Ignore || !scene_format)) {
                res = ResourceCache::GetRef(path);
            }
            if (!res.IsValid()) {
                const CacheMode dependency_mode = cache_mode_ == CacheMode::Ignore ? CacheMode::Ignore : mode;
                if (scene_format) {
                    res = LoadFile(path, dependency_mode, transaction);
                } else {
                    // File loaders return an unpublished resource in Ignore mode. Its path is
                    // published alongside the validating scene, or kept private for Ignore.
                    res = dependency_mode == CacheMode::Ignore
                            ? ResourceLoader::Load(path, type, CacheMode::Ignore)
                            : ResourceLoader::LoadForImport(path, type, transaction.imports);
                    if (res.IsValid()) {
                        res = transaction.Stage(res, path, dependency_mode);
                    }
                }
            }
            if (!res.IsValid()) {
                LOG_ERROR("Cannot load type:{} from path:{}", type, path);
                return false;
            }
            transaction.files.emplace(path, res);
        }
        ext_resources_[id] = res;
    }

    auto load_resource_properties = [this](const Ref<Resource>& target,
                                           const Json& prop_json,
                                           bool is_sub_resource) -> bool {
        if (!prop_json.is_object()) {
            LOG_ERROR("Resource property block must be an object in '{}'.", local_path_);
            return false;
        }
        const Type target_type = target->GetType();
        for (const auto& [key, value] : prop_json.items()) {
            if (IsResourceIdentityProperty(key) || (is_sub_resource && key.starts_with("__"))) {
                continue;
            }
            const Property reflected = target_type.get_property(key);
            if (!reflected.is_valid()) {
                continue;
            }
            if (reflected.is_readonly()) {
                LOG_ERROR("Read-only property '{}' cannot be set on resource '{}' in '{}'.",
                          key,
                          target->GetClassStringName(),
                          local_path_);
                return false;
            }
            auto property_value = target->Get(key.c_str());
            if (!property_value.is_valid()) {
                continue;
            }

            if (!VariantSerializer::JsonToVariant(property_value, value, this)) {
                LOG_ERROR("Convert Json:{} to Variant({})", value.dump(4), property_value.get_type().get_name().data());
                return false;
            }

            if (!property_value.convert(target->GetPropertyType(key.c_str()))) {
                LOG_ERROR("Cannot convert source type: {} to target type: {}",
                          property_value.get_type().get_name().data(),
                          target->GetPropertyType(key.c_str()).get_name().data());
                return false;
            }

            if (!target->Set(key.c_str(), property_value)) {
                LOG_ERROR("Convert set key:{} to resource", key.c_str());
                return false;
            }
        }
        return true;
    };

    if (json.contains("__SUB_RESOURCES__")) {
        std::string sub_error;
        if (!ParseSceneDocumentSubResources(json, local_path_, nullptr, &sub_error)) {
            LOG_ERROR("{}", sub_error);
            return false;
        }
        const Json& sub_resources = json["__SUB_RESOURCES__"];
        for (const auto& sub_res : sub_resources) {
            const std::string type = sub_res["__TYPE__"].get<std::string>();
            const std::string id = sub_res["__ID__"].get<std::string>();
            if (type == "PBRMaterial3D") {
                auto albedo_it = sub_res.find("albedo");
                if (albedo_it != sub_res.end()) {
                    LOG_TRACE("Scene '{}' loading SubResource id '{}' type '{}' albedo {}.",
                              local_path_,
                              id,
                              type,
                              albedo_it->dump());
                }
            }

            // local resource's id is local_path + "::" + id
            const std::string path = local_path_ + "::" + id;

            if (cache_mode_ == ResourceFormatLoader::CacheMode::Reuse) {
                Ref<Resource> cache = ResourceCache::GetRef(path);
                if (cache.IsValid()) {
                    sub_resources_[id] = cache;
                    continue;
                }
            }

            // Always stage into a freshly constructed resource first so failed loads
            // never mutate already-cached sub-resources or cache entries.
            Type sub_type = Type::get_by_name(type);
            if (!sub_type.is_valid()) {
                LOG_ERROR("Unknown sub-resource type: {}", type);
                return false;
            }
            Variant new_obj = sub_type.create();
            bool success{false};
            auto* r = new_obj.convert<Resource*>(&success);
            if (!success || r == nullptr) {
                LOG_ERROR("Can't create sub resource of type, because not a Resource: {}", type);
                return false;
            }

            Ref<Resource> staged_res(r);
            if (!load_resource_properties(staged_res, sub_res, true)) {
                return false;
            }

            sub_resources_[id] = transaction.Stage(staged_res, path, cache_mode_, id);
        }
    }

    if (json.contains("__RESOURCE__")) {
        if (is_scene_) {
            LOG_ERROR("__RESOURCE__ and __META_TYPE__: SCENE are conflicted");
            return false;
        }

        Type main_type = Type::get_by_name(res_type_);
        if (!main_type.is_valid()) {
            LOG_ERROR("Unknown resource type: {}", res_type_);
            return false;
        }
        Variant new_obj = main_type.create();
        bool success{false};
        auto* r = new_obj.convert<Resource*>(&success);
        if (!success || r == nullptr) {
            LOG_ERROR("Can't create main resource of type, because not a resource: {}", res_type_);
            return false;
        }

        Ref<Resource> staged_main(r);
        if (!load_resource_properties(staged_main, json["__RESOURCE__"], false)) {
            return false;
        }

        resource_ = transaction.Stage(staged_main, local_path_, cache_mode_);
        return true;
    }

    if (json.contains("__NODES__")) {
        if (!is_scene_) {
            LOG_ERROR("__NODES__ requires __META_TYPE__: SCENE");
            return false;
        }

        Ref<PackedScene> staged_scene = MakeRef<PackedScene>();
        if (!LoadSceneNodes(json["__NODES__"], staged_scene, transaction)) {
            return false;
        }

        resource_ = transaction.Stage(staged_scene, local_path_, cache_mode_);
        return true;
    }

    return false;
}

bool ResourceFormatLoaderSceneInstance::LoadSceneNodes(const Json& nodes_json,
                                                       const Ref<PackedScene>& target_scene,
                                                       Transaction& transaction) {
    if (!nodes_json.is_array()) {
        LOG_ERROR("__NODES__ must be an array");
        return false;
    }

    if (!target_scene.IsValid()) {
        LOG_ERROR("Cannot load scene nodes without a PackedScene resource");
        return false;
    }

    Ref<SceneState> state = target_scene->GetState();
    state->Clear();

    struct PrototypeNodePool {
        std::unordered_map<std::string, Node*> by_type;
        ~PrototypeNodePool() {
            for (auto& [type_name, node] : by_type) {
                if (node != nullptr) {
                    Object::Delete(node);
                }
            }
        }

        Node* GetOrCreate(const std::string& type_name) {
            if (const auto it = by_type.find(type_name); it != by_type.end()) {
                return it->second;
            }
            Type node_type = Type::get_by_name(type_name);
            if (!node_type.is_valid()) {
                return nullptr;
            }
            Variant new_obj = node_type.create();
            bool success = false;
            auto* node = new_obj.convert<Node*>(&success);
            if (!success || node == nullptr) {
                return nullptr;
            }
            by_type.emplace(type_name, node);
            return node;
        }
    } prototype_pool;

    auto append_preserved_override =
            [this](SceneState::NodeData& node_data,
                   const NodePath& normalized_target,
                   const std::string& property_name,
                   const Json& property_json,
                   const std::string& explicit_type_tag,
                   PropertyOverrideStatus status) {
        if (!explicit_type_tag.empty() && explicit_type_tag != "Resource") {
            node_data.overrides.push_back({
                    normalized_target,
                    property_name,
                    Variant(),
                    property_json,
                    status});
            return;
        }

        bool is_external = false;
        std::string resource_id;
        if (ParseSceneDocumentResourceReference(property_json, &is_external, &resource_id)) {
            Ref<Resource> matched_resource;
            if (is_external) {
                if (const auto it = ext_resources_.find(resource_id); it != ext_resources_.end()) {
                    matched_resource = it->second;
                }
            } else {
                if (const auto it = sub_resources_.find(resource_id); it != sub_resources_.end()) {
                    matched_resource = it->second;
                }
            }
            if (matched_resource.IsValid()) {
                if (explicit_type_tag == "Resource" ||
                    ShouldInterpretUnresolvedValueAsResource(property_name, matched_resource)) {
                    node_data.overrides.push_back({
                            normalized_target,
                            property_name,
                            Variant(matched_resource),
                            std::nullopt,
                            status});
                    return;
                }
                LOG_WARN("Preserved override '{}' on target '{}' in '{}' contains resource-like string '{}', "
                         "but property '{}' does not unambiguously accept resource type '{}'; preserving raw JSON.",
                         property_name,
                         normalized_target,
                         local_path_,
                         property_json.get<std::string>(),
                         property_name,
                         matched_resource->GetClassStringName());
            } else {
                LOG_WARN("Preserved override '{}' on target '{}' in '{}' contains resource-like string '{}', "
                         "but no matching {} resource id '{}' exists; preserving raw JSON.",
                         property_name,
                         normalized_target,
                         local_path_,
                         property_json.get<std::string>(),
                         is_external ? "external" : "sub",
                         resource_id);
            }
        }

        node_data.overrides.push_back({
                normalized_target,
                property_name,
                Variant(),
                property_json,
                status});
    };

    for (const auto& node_json : nodes_json) {
        if (!node_json.is_object()) {
            LOG_ERROR("Scene node entry must be an object: {}", node_json.dump(4));
            return false;
        }

        SceneState::NodeData node_data;
        Ref<PackedScene> inspection_instance;
        if (node_json.contains("type") && node_json["type"].is_string()) {
            node_data.type = node_json["type"].get<std::string>();
        } else if (node_json.contains("__TYPE__") && node_json["__TYPE__"].is_string()) {
            node_data.type = node_json["__TYPE__"].get<std::string>();
        } else {
            LOG_ERROR("Scene node is missing string type: {}", node_json.dump(4));
            return false;
        }

        if (node_json.contains("name")) {
            if (!node_json["name"].is_string()) {
                LOG_ERROR("Scene node name must be a string: {}", node_json.dump(4));
                return false;
            }
            node_data.name = node_json["name"].get<std::string>();
        }

        auto parent = node_json.find("parent");
        if (parent == node_json.end()) {
            parent = node_json.find("__PARENT__");
        }
        if (parent != node_json.end() && !ReadSceneDocumentParentIndex(*parent, nodes_json.size(), node_data.parent)) {
            LOG_ERROR("Invalid parent index for scene node '{}': {}", node_data.name, parent->dump());
            return false;
        }

        if (node_json.contains("parent_subpath")) {
            if (!node_json["parent_subpath"].is_string()) {
                LOG_ERROR("Scene node '{}' parent_subpath must be a string in '{}'.",
                          node_data.name,
                          local_path_);
                return false;
            }
            const std::string raw_subpath = node_json["parent_subpath"].get<std::string>();
            if (!PackedScene::NormalizeLocalAttachmentParentSubpath(raw_subpath, &node_data.parent_subpath)) {
                LOG_ERROR("Invalid parent_subpath '{}' for scene node '{}' in '{}'.",
                          raw_subpath,
                          node_data.name,
                          local_path_);
                return false;
            }
        }

        if (node_json.contains("instance")) {
            Variant instance_variant{Ref<Resource>()};
            if (!VariantSerializer::JsonToVariant(instance_variant, node_json["instance"], this)) {
                LOG_ERROR("Cannot load scene instance for node '{}'", node_data.name);
                return false;
            }

            bool success{false};
            Ref<Resource> instance_resource = instance_variant.convert<Ref<Resource>>(&success);
            node_data.instance = success ? dynamic_pointer_cast<PackedScene>(instance_resource) : Ref<PackedScene>();
            if (node_data.instance.IsValid()) {
                inspection_instance = transaction.ResolveInspectionScene(node_data.instance);
            }
            if (!node_data.instance.IsValid() ||
                !inspection_instance.IsValid() ||
                !inspection_instance->GetState().IsValid() ||
                inspection_instance->GetState()->GetNodeCount() == 0) {
                LOG_ERROR("Scene instance for node '{}' is not a valid instantiable PackedScene.", node_data.name);
                return false;
            }
        }

        Type node_type = Type::get_by_name(node_data.type);
        if (!node_type.is_valid()) {
            LOG_ERROR("Unknown scene node type: {}", node_data.type);
            return false;
        }

        Node* node = prototype_pool.GetOrCreate(node_data.type);
        if (node == nullptr) {
            LOG_ERROR("Scene node type is not a Node: {}", node_data.type);
            return false;
        }

        if (node_json.contains("properties")) {
            const Json& properties_json = node_json["properties"];
            if (!properties_json.is_object()) {
                LOG_ERROR("Scene node properties must be an object: {}", node_json.dump(4));
                return false;
            }
            if (node_data.instance.IsValid()) {
                LOG_ERROR("Scene instance node '{}' in '{}' must use 'overrides' instead of 'properties'.",
                          node_data.name,
                          local_path_);
                return false;
            }

            for (const auto& [property_name, property_json] : properties_json.items()) {
                const Property reflected = node_type.get_property(property_name);
                if (!reflected.is_valid()) {
                    LOG_ERROR("Unknown property '{}' on scene node type '{}'", property_name, node_data.type);
                    continue;
                }
                if (reflected.is_readonly()) {
                    LOG_ERROR("Read-only property '{}' cannot be set on scene node type '{}' in '{}'.",
                              property_name,
                              node_data.type,
                              local_path_);
                    return false;
                }
                Variant property_value = node->Get(property_name);
                if (!property_value.is_valid()) {
                    LOG_ERROR("Unknown property '{}' on scene node type '{}'", property_name, node_data.type);
                    continue;
                }

                const Type property_type = node->GetPropertyType(property_name);
                if (property_json.is_null() && !property_type.is_sequential_container()) {
                    if (IsRefWrapperType(property_type)) {
                        Variant null_ref{Ref<Resource>()};
                        if (null_ref.convert(property_type)) {
                            property_value = std::move(null_ref);
                        }
                    }
                    node_data.properties.push_back({property_name, property_value});
                    continue;
                }

                if (!VariantSerializer::JsonToVariant(property_value, property_json, this)) {
                    LOG_ERROR("Cannot load property '{}' for scene node type '{}'", property_name, node_data.type);
                    return false;
                }

                if (!property_value.convert(property_type)) {
                    LOG_ERROR("Cannot convert property '{}' to type '{}'", property_name, property_type.get_name().data());
                    return false;
                }

                const PropertyInfo prop_info = GetScenePropertyInfo(reflected);
                if (prop_info.depends_on.empty()) {
                    Variant accepted_value;
                    const bool valid = node->ValidatePropertyValue(property_name, property_value, &accepted_value);
                    if (!valid && property_name == "groups") {
                        LOG_ERROR("Invalid 'groups' property value on scene node '{}' in '{}'.",
                                  node_data.name,
                                  local_path_);
                        return false;
                    }
                    if (valid &&
                        accepted_value.is_valid() &&
                        (accepted_value.get_type() == property_type || accepted_value.convert(property_type))) {
                        property_value = std::move(accepted_value);
                    }
                }

                node_data.properties.push_back({property_name, property_value});
            }
        }

        std::unordered_map<std::string, std::unordered_map<std::string, std::string>> override_types_by_target;
        if (node_json.contains("override_types")) {
            const Json& override_types_json = node_json["override_types"];
            if (!override_types_json.is_object()) {
                LOG_ERROR("Scene node override_types must be an object: {}", node_json.dump(4));
                return false;
            }
            for (const auto& [raw_target, target_types_json] : override_types_json.items()) {
                if (!target_types_json.is_object()) {
                    LOG_ERROR("Override type entry for target '{}' on scene node '{}' must be an object in '{}'.",
                              raw_target,
                              node_data.name,
                              local_path_);
                    return false;
                }
                NodePath normalized_target;
                if (!PackedScene::NormalizeOverrideTarget(NodePath(raw_target), &normalized_target)) {
                    LOG_ERROR("Invalid override_types target path '{}' on scene node '{}' in '{}'.",
                              raw_target,
                              node_data.name,
                              local_path_);
                    return false;
                }
                auto& prop_map = override_types_by_target[static_cast<std::string>(normalized_target)];
                for (const auto& [prop_name, type_tag_json] : target_types_json.items()) {
                    if (!type_tag_json.is_string()) {
                        LOG_ERROR("Override type tag for '{}.{}' on scene node '{}' must be a string in '{}'.",
                                  raw_target,
                                  prop_name,
                                  node_data.name,
                                  local_path_);
                        return false;
                    }
                    prop_map[prop_name] = type_tag_json.get<std::string>();
                }
            }
        }

        auto find_override_type_tag =
                [&override_types_by_target](const NodePath& normalized_target,
                                             const std::string& property_name) -> std::string {
            const auto target_it =
                    override_types_by_target.find(static_cast<std::string>(normalized_target));
            if (target_it == override_types_by_target.end()) {
                return {};
            }
            const auto prop_it = target_it->second.find(property_name);
            return prop_it != target_it->second.end() ? prop_it->second : std::string{};
        };

        if (node_json.contains("overrides")) {
            const Json& overrides_json = node_json["overrides"];
            if (!overrides_json.is_object()) {
                LOG_ERROR("Scene node overrides must be an object: {}", node_json.dump(4));
                return false;
            }

            if (!node_data.instance.IsValid()) {
                if (!overrides_json.empty()) {
                    LOG_WARN("Ignoring overrides block on non-instance scene node '{}' in '{}'.",
                             node_data.name,
                             local_path_);
                }
            } else {
                for (const auto& [raw_target, target_props_json] : overrides_json.items()) {
                    if (!target_props_json.is_object()) {
                        LOG_ERROR("Override entry for target '{}' on scene instance '{}' must be an object in '{}'.",
                                  raw_target,
                                  node_data.name,
                                  local_path_);
                        return false;
                    }

                    NodePath normalized_target;
                    if (!PackedScene::NormalizeOverrideTarget(NodePath(raw_target), &normalized_target)) {
                        LOG_ERROR("Invalid override target path '{}' on scene instance '{}' in '{}'.",
                                  raw_target,
                                  node_data.name,
                                  local_path_);
                        return false;
                    }

                    std::string target_type_name;
                    const bool target_exists =
                            inspection_instance->TryGetNodeType(normalized_target, &target_type_name);
                    Node* target_prototype =
                            target_exists ? prototype_pool.GetOrCreate(target_type_name) : nullptr;
                    const Type target_type =
                            target_prototype != nullptr ? Type::get_by_name(target_type_name) : Type::get_by_name("");

                    struct ParsedTargetOverride {
                        std::string property;
                        Variant value;
                        PropertyInfo info;
                    };
                    std::vector<ParsedTargetOverride> parsed_target_overrides;

                    for (const auto& [property_name, property_json] : target_props_json.items()) {
                        if (property_name.empty() || property_name == "name") {
                            LOG_WARN("Ignoring invalid override property '{}' on target '{}' in scene instance '{}' ('{}').",
                                     property_name,
                                     normalized_target,
                                     node_data.name,
                                     local_path_);
                            continue;
                        }

                        if (!target_exists || target_prototype == nullptr || !target_type.is_valid()) {
                            LOG_WARN("Preserving unresolved property override '{}' on missing target '{}' in scene instance '{}' while loading '{}'.",
                                     property_name,
                                     normalized_target,
                                     node_data.name,
                                     local_path_);
                            append_preserved_override(
                                    node_data,
                                    normalized_target,
                                    property_name,
                                    property_json,
                                    find_override_type_tag(normalized_target, property_name),
                                    PropertyOverrideStatus::Unresolved);
                            continue;
                        }

                        const Property reflected_property = target_type.get_property(property_name);
                        const PropertyInfo property_info = GetScenePropertyInfo(reflected_property);
                        USING_ENUM_BITWISE_OPERATORS;
                        if (!reflected_property.is_valid() ||
                            reflected_property.is_readonly() ||
                            !static_cast<bool>(property_info.usage & PropertyUsageFlags::Storage) ||
                            !property_info.instance_overridable) {
                            LOG_WARN("Preserving unresolved property override '{}' on target '{}' (type '{}') in scene instance '{}' while loading '{}'.",
                                     property_name,
                                     normalized_target,
                                     target_type_name,
                                     node_data.name,
                                     local_path_);
                            append_preserved_override(
                                    node_data,
                                    normalized_target,
                                    property_name,
                                    property_json,
                                    find_override_type_tag(normalized_target, property_name),
                                    PropertyOverrideStatus::Unresolved);
                            continue;
                        }

                        Variant prototype_value = target_prototype->Get(property_name);
                        const Type property_type = target_prototype->GetPropertyType(property_name);
                        if (!prototype_value.is_valid() || !property_type.is_valid()) {
                            LOG_WARN("Preserving unresolved property override '{}' on target '{}' (type '{}') in scene instance '{}' while loading '{}'.",
                                     property_name,
                                     normalized_target,
                                     target_type_name,
                                     node_data.name,
                                     local_path_);
                            append_preserved_override(
                                    node_data,
                                    normalized_target,
                                    property_name,
                                    property_json,
                                    find_override_type_tag(normalized_target, property_name),
                                    PropertyOverrideStatus::Unresolved);
                            continue;
                        }

                        Variant property_value;
                        Ref<Resource> incompatible_resource;
                        if (!PackedScene::DeserializeStrictOverrideJson(
                                    property_type,
                                    property_json,
                                    &property_value,
                                    &prototype_value,
                                    this,
                                    &incompatible_resource)) {
                            if (incompatible_resource.IsValid()) {
                                LOG_WARN("Preserving rejected property override '{}' on target '{}' (type '{}') in scene instance '{}' while loading '{}': resource '{}' is incompatible with type '{}'.",
                                         property_name,
                                         normalized_target,
                                         target_type_name,
                                         node_data.name,
                                         local_path_,
                                         incompatible_resource->GetClassStringName(),
                                         property_type.get_name().data());
                                node_data.overrides.push_back({
                                        normalized_target,
                                        property_name,
                                        Variant(incompatible_resource),
                                        std::nullopt,
                                        PropertyOverrideStatus::Rejected});
                                continue;
                            }
                            LOG_WARN("Preserving rejected property override '{}' on target '{}' (type '{}') in scene instance '{}' while loading '{}': override payload is incompatible with target property.",
                                     property_name,
                                     normalized_target,
                                     target_type_name,
                                     node_data.name,
                                     local_path_);
                            append_preserved_override(
                                    node_data,
                                    normalized_target,
                                    property_name,
                                    property_json,
                                    find_override_type_tag(normalized_target, property_name),
                                    PropertyOverrideStatus::Rejected);
                            continue;
                        }

                        parsed_target_overrides.push_back({
                                property_name,
                                std::move(property_value),
                                property_info});
                    }

                    if (!parsed_target_overrides.empty() && target_type.is_valid()) {
                        Variant validation_obj = target_type.create();
                        bool converted_validation = false;
                        Node* validation_node = validation_obj.convert<Node*>(&converted_validation);

                        if (converted_validation && validation_node != nullptr) {
                            struct OrderedInheritedProperty {
                                std::string name;
                                Variant value;
                                PropertyInfo info;
                            };
                            std::vector<OrderedInheritedProperty> inherited_props;
                            USING_ENUM_BITWISE_OPERATORS;
                            for (const Property& prop : target_type.get_properties()) {
                                if (prop.is_readonly()) {
                                    continue;
                                }
                                const std::string prop_name = prop.get_name().data();
                                if (prop_name.empty() || prop_name == "name") {
                                    continue;
                                }
                                const PropertyInfo info = GetScenePropertyInfo(prop);
                                if (!static_cast<bool>(info.usage & PropertyUsageFlags::Storage) ||
                                    !info.instance_overridable) {
                                    continue;
                                }
                                Variant inherited_val;
                                if (inspection_instance->TryGetInheritedProperty(
                                        normalized_target, prop_name, &inherited_val) &&
                                    inherited_val.is_valid()) {
                                    const Type prop_type = prop.get_type();
                                    if (prop_type.is_valid() && inherited_val.get_type() != prop_type) {
                                        Variant converted = inherited_val;
                                        if (converted.convert(prop_type)) {
                                            inherited_val = std::move(converted);
                                        }
                                    }
                                    inherited_props.push_back({
                                            prop_name,
                                            std::move(inherited_val),
                                            info});
                                }
                            }
                            std::stable_sort(
                                    inherited_props.begin(),
                                    inherited_props.end(),
                                    [](const OrderedInheritedProperty& lhs, const OrderedInheritedProperty& rhs) {
                                        if (lhs.info.deferred_restore != rhs.info.deferred_restore) {
                                            return !lhs.info.deferred_restore && rhs.info.deferred_restore;
                                        }
                                        return lhs.info.restore_priority < rhs.info.restore_priority;
                                    });
                            for (auto& inherited : inherited_props) {
                                validation_node->Set(inherited.name, std::move(inherited.value));
                            }
                        }

                        std::stable_sort(
                                parsed_target_overrides.begin(),
                                parsed_target_overrides.end(),
                                [](const ParsedTargetOverride& lhs, const ParsedTargetOverride& rhs) {
                                    if (lhs.info.deferred_restore != rhs.info.deferred_restore) {
                                        return !lhs.info.deferred_restore && rhs.info.deferred_restore;
                                    }
                                    return lhs.info.restore_priority < rhs.info.restore_priority;
                                });

                        for (auto& entry : parsed_target_overrides) {
                            Variant effective_value;
                            const bool accepted =
                                    validation_node != nullptr
                                            ? Node::ApplyValidatedOverrideValue(
                                                      validation_node, entry.property, entry.value, &effective_value)
                                            : target_prototype->ValidatePropertyValue(
                                                      entry.property, entry.value, &effective_value);
                            const PropertyOverrideStatus status =
                                    accepted ? PropertyOverrideStatus::Applied : PropertyOverrideStatus::Rejected;
                            if (status == PropertyOverrideStatus::Rejected) {
                                LOG_WARN("Preserving rejected property override '{}' on target '{}' (type '{}') in scene instance '{}' while loading '{}'.",
                                         entry.property,
                                         normalized_target,
                                         target_type_name,
                                         node_data.name,
                                         local_path_);
                            } else if (entry.property == "groups" && effective_value.is_valid()) {
                                entry.value = std::move(effective_value);
                            }
                            node_data.overrides.push_back({
                                    normalized_target,
                                    std::move(entry.property),
                                    std::move(entry.value),
                                    std::nullopt,
                                    status});
                        }

                        if (validation_node != nullptr) {
                            Object::Delete(validation_node);
                        }
                    }
                }
            }
        }

        state->AddNode(node_data);
    }

    if (!HasValidHierarchy(*state.Get())) {
        LOG_ERROR("Scene '{}' must contain a single rooted tree without cycles.", local_path_);
        return false;
    }

    for (std::size_t i = 0; i < state->GetNodeCount(); ++i) {
        const SceneState::NodeData* node_data = state->GetNodeData(i);
        if (node_data == nullptr) {
            return false;
        }
        if (node_data->parent == -1) {
            if (!node_data->parent_subpath.IsEmpty()) {
                LOG_ERROR("Root scene node '{}' in '{}' must not specify 'parent_subpath'.",
                          node_data->name,
                          local_path_);
                return false;
            }
            continue;
        }
        const SceneState::NodeData* parent_data =
                state->GetNodeData(static_cast<std::size_t>(node_data->parent));
        if (parent_data == nullptr) {
            return false;
        }
        const bool parent_is_instance = parent_data->instance.IsValid();
        if (!node_data->parent_subpath.IsEmpty() && !parent_is_instance) {
            LOG_ERROR("Scene node '{}' in '{}' specifies 'parent_subpath' '{}' under non-instance parent '{}'.",
                      node_data->name,
                      local_path_,
                      node_data->parent_subpath,
                      parent_data->name);
            return false;
        }
        if (parent_is_instance && node_data->parent_subpath.IsEmpty()) {
            LOG_ERROR("Scene node '{}' in '{}' parented under scene instance '{}' must specify 'parent_subpath'.",
                      node_data->name,
                      local_path_,
                      parent_data->name);
            return false;
        }
    }
    return true;
}


Ref<Resource> ResourceFormatLoaderSceneInstance::GetResource() const {
    return resource_;
}

ResourceFormatLoaderScene* ResourceFormatLoaderScene::s_singleton = nullptr;

ResourceFormatLoaderScene::ResourceFormatLoaderScene() {
    s_singleton = this;
}

ResourceFormatLoaderScene::~ResourceFormatLoaderScene() {
    s_singleton = nullptr;
}

Ref<Resource> ResourceFormatLoaderScene::Load(const std::string &path,
                                              const std::string &original_path,
                                              CacheMode cache_mode) {
    ResourceFormatLoaderSceneInstance::Transaction transaction;
    auto resource = ResourceFormatLoaderSceneInstance::LoadFile(path, cache_mode, transaction);
    if (resource.IsValid() && !transaction.Commit(resource)) {
        return {};
    }
    return resource;
}

Ref<Resource> ResourceFormatLoaderSceneInstance::LoadFile(const std::string& path,
                                                         ResourceFormatLoader::CacheMode mode,
                                                         Transaction& transaction) {
    auto* settings = ProjectSettings::GetInstance();
    const std::string local_path = settings->LocalizePath(path);
    if (!transaction.reading.insert(local_path).second) {
        LOG_ERROR("Cyclic scene/resource dependency at '{}'.", local_path);
        return {};
    }

    const std::string global_path = settings->GlobalizePath(local_path);
    std::ifstream input(global_path);
    if (!input) {
        LOG_ERROR("Cannot open scene/resource '{}'.", global_path);
        return {};
    }
    ResourceFormatLoaderSceneInstance loader;
    loader.local_path_ = local_path;
    loader.cache_mode_ = mode;
    loader.file_context_.assign(std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>());
    const bool loaded = loader.ReadDocument(transaction);
    transaction.reading.erase(local_path);
    return loaded ? loader.resource_ : Ref<Resource>();
}

ResourceFormatLoaderScene* ResourceFormatLoaderScene::GetInstance() {
    ERR_FAIL_COND_V_MSG(s_singleton == nullptr, nullptr, "Must call this after initialize ResourceFormatLoaderScene");
    return s_singleton;
}

void ResourceFormatLoaderScene::GetRecognizedExtensionsForType(const std::string& type, std::vector<std::string>* extensions) const {
    if (type.empty()) {
        GetRecognizedExtensions(extensions);
        return;
    }

    auto type_class = Type::get_by_name(type);
    auto packed_scene_type = Type::get<PackedScene>();
    if (packed_scene_type == type_class) {
        extensions->push_back("jscn");
    }

    if (type_class != packed_scene_type) {
        extensions->push_back("jres");
    }
}


void ResourceFormatLoaderScene::GetRecognizedExtensions(std::vector<std::string> *extensions) const {
    extensions->push_back("jscn");
    extensions->push_back("jres");
}

bool ResourceFormatLoaderScene::HandlesType(const std::string& type) const {
    return true;
}


///////////////////////////////////////////////////////////////////

bool ResourceFormatSaverSceneInstance::SerializeToString(
        const std::string &path,
        const Ref<Resource> &resource,
        std::string* out_payload,
        ResourceSaverFlags flags,
        std::string* out_error,
        std::vector<std::pair<Ref<Resource>, std::string>>* out_pending_takeover_paths)
{
    auto fail = [&](const std::string& msg) {
        if (out_error != nullptr) {
            *out_error = msg;
        }
        return false;
    };
    if (out_payload == nullptr) {
        return fail("Output serialization buffer is null.");
    }
    out_payload->clear();
    if (out_pending_takeover_paths != nullptr) {
        out_pending_takeover_paths->clear();
    }

    takeover_paths_ = false;
    has_self_reference_ = false;
    packed_scene_.Reset();
    local_path_.clear();
    external_resources_.clear();
    external_resource_ids_by_key_.clear();
    external_resource_entries_.clear();
    internal_resources_.clear();
    saved_resources_.clear();
    resource_set_.clear();

    if (ToLower(GetFileExtension(path)) == "jscn") {
        packed_scene_ = gobot::dynamic_pointer_cast<PackedScene>(resource);
    }

    local_path_ = ProjectSettings::GetInstance()->LocalizePath(path);
    auto global_path = path.starts_with("res://")
            ? ProjectSettings::GetInstance()->GlobalizePath(local_path_)
            : ProjectSettings::GetInstance()->GlobalizePath(path);

    USING_ENUM_BITWISE_OPERATORS;
    takeover_paths_ = static_cast<bool>(flags & ResourceSaverFlags::ReplaceSubResourcePaths);
    has_self_reference_ = false;

    // Save resources.
    if (packed_scene_.IsValid()) {
        FindSceneResources(packed_scene_);
    } else {
        FindResources(resource, true);
    }
    if (has_self_reference_) {
        return fail("Circular reference to resource being saved found: " + local_path_);
    }

    std::string cycle_target_path = global_path;
    {
        std::error_code abs_ec;
        const std::filesystem::path abs_target =
                std::filesystem::absolute(std::filesystem::path(global_path), abs_ec);
        if (!abs_ec && !abs_target.empty()) {
            cycle_target_path = abs_target.lexically_normal().generic_string();
        }
    }

    if (packed_scene_.IsValid()) {
        // Add instances to external resources if saving a packed scene.
        for (std::size_t i = 0; i < packed_scene_->GetState()->GetNodeCount(); i++) {
            Ref<PackedScene> instance = packed_scene_->GetState()->GetNodeInstance(i);
            if (instance.IsValid() && !external_resources_.contains(instance)) {
                if (instance->GetPath().empty()) {
                    const SceneState::NodeData* node_data = packed_scene_->GetState()->GetNodeData(i);
                    const std::string node_name = node_data != nullptr ? node_data->name : std::string();
                    LOG_ERROR("Cannot save scene instance node '{}': referenced PackedScene has no resource path.",
                              node_name);
                    return fail("Cannot save scene instance node '" + node_name +
                                "': referenced PackedScene has no resource path.");
                }
                RegisterExternalResource(instance);
            }
        }
    }

    Json root;
    root["__VERSION__"] = kSceneDocumentCurrentVersion;
    root["__META_TYPE__"] = packed_scene_.IsValid() ? "SCENE" : "RESOURCE";

    root["__EXT_RESOURCES__"] = Json::array();
    for (const auto& entry : external_resource_entries_) {
        Json ext_res;
        ext_res["__TYPE__"] = entry.type;
        ext_res["__PATH__"] = entry.path;
        ext_res["__ID__"] = entry.id;
        root["__EXT_RESOURCES__"].push_back(ext_res);
    }

    std::unordered_set<std::string> used_unique_ids;
    std::unordered_map<Ref<Resource>, std::string> assigned_sub_ids;
    std::vector<std::pair<Ref<Resource>, std::string>> pending_takeover_paths;

    for (const auto& res : saved_resources_) {
        if ((packed_scene_.IsValid() || res != saved_resources_.back()) && res->IsBuiltIn()) {
            const std::string existing_id = res->GetUniqueId();
            if (!existing_id.empty() && !used_unique_ids.contains(existing_id)) {
                used_unique_ids.emplace(existing_id);
                assigned_sub_ids.emplace(res, existing_id);
            }
        }
    }

    for (const auto& saved_resource: saved_resources_) {
        if (!resource_set_.contains(saved_resource)) {
            continue;
        }
        bool main = !packed_scene_.IsValid() && (saved_resource == saved_resources_.back());
        if (main && packed_scene_.IsValid()) {
            break; // Save as a scene.
        }
        Json resource_data_json;
        auto type = Object::GetDerivedTypeByInstance(saved_resource);

        for (auto& prop : type.get_properties()) {
            if (prop.is_readonly()) {
                continue;
            }
            PropertyInfo property_info;
            auto property_metadata = prop.get_metadata(PROPERTY_INFO_KEY);
            if (property_metadata.is_valid()) {
                property_info = property_metadata.get_value<PropertyInfo>();
            }
            USING_ENUM_BITWISE_OPERATORS;
            if ((bool)(property_info.usage & PropertyUsageFlags::Storage)) {
                const std::string prop_name = prop.get_name().data();
                if (!ShouldSerializeResourceProperty(prop_name, main)) {
                    continue;
                }
                Variant value = saved_resource->Get(prop_name.c_str());
                resource_data_json[prop_name] = VariantSerializer::VariantToJson(value, this);
            }
        }

        if (main) {
            root["__RESOURCE__"] = resource_data_json;
            root["__TYPE__"] = type.get_name().data();
        } else {
            if (!root.contains("__SUB_RESOURCES__")) {
                root["__SUB_RESOURCES__"] = Json::array();
            }
            auto class_name = type.get_name();
            resource_data_json["__TYPE__"] = class_name;
            std::string sub_id;
            if (const auto assigned_it = assigned_sub_ids.find(saved_resource);
                assigned_it != assigned_sub_ids.end()) {
                sub_id = assigned_it->second;
            } else {
                while (true) {
                    sub_id = std::string(class_name.data()) + "_" + Resource::GenerateResourceUniqueId();

                    if (!used_unique_ids.contains(sub_id)) {
                        break;
                    }
                }

                used_unique_ids.insert(sub_id);
                assigned_sub_ids.emplace(saved_resource, sub_id);
            }
            if (takeover_paths_) {
                pending_takeover_paths.emplace_back(saved_resource, sub_id);
            }
            internal_resources_[saved_resource] = sub_id;

            resource_data_json["__ID__"] = sub_id;
            root["__SUB_RESOURCES__"].emplace_back(resource_data_json);
        }
    }

    if (packed_scene_.IsValid()) {
        root["__TYPE__"] = "PackedScene";
        root["__NODES__"] = SaveSceneNodes();
    }

    {
        std::string validation_error;
        if (!PackedScene::ValidateSerializedDocumentForSave(cycle_target_path, root, &validation_error)) {
            LOG_ERROR("Cannot save scene/resource '{}': {}", local_path_, validation_error);
            return fail("Cannot save scene/resource '" + local_path_ + "': " + validation_error);
        }
    }
    if (packed_scene_.IsValid()) {
        std::string cycle_chain;
        if (PackedScene::HasSceneDependencyCycleForSaveTarget(cycle_target_path, packed_scene_, &cycle_chain)) {
            LOG_ERROR("Cannot save scene '{}': invalid or cyclic scene instance dependency detected ({}).",
                      local_path_,
                      cycle_chain);
            return fail("Cannot save scene '" + local_path_ +
                        "': invalid or cyclic scene instance dependency detected (" + cycle_chain + ").");
        }
    }

    try {
        *out_payload = root.dump(4);
    } catch (const Json::exception& e) {
        LOG_ERROR("Failed to serialize scene resource '{}': {}", global_path, e.what());
        return fail("Failed to serialize scene resource '" + global_path + "': " + e.what());
    }

    if (out_pending_takeover_paths != nullptr) {
        *out_pending_takeover_paths = std::move(pending_takeover_paths);
    }
    return true;
}

bool ResourceFormatSaverSceneInstance::Save(const std::string &path, const Ref<Resource> &resource, ResourceSaverFlags flags)
{
    const std::string localized_path = ProjectSettings::GetInstance()->LocalizePath(path);
    auto global_path = path.starts_with("res://")
            ? ProjectSettings::GetInstance()->GlobalizePath(localized_path)
            : ProjectSettings::GetInstance()->GlobalizePath(path);
    auto base_dir = GetBaseDir(global_path);
    if (!base_dir.empty()) {
        std::error_code dir_error;
        if (!std::filesystem::exists(base_dir, dir_error)) {
            if (!std::filesystem::create_directories(base_dir, dir_error) && dir_error) {
                LOG_ERROR("Cannot create directory '{}' for scene resource '{}': {}",
                          base_dir, global_path, dir_error.message());
                return false;
            }
        }
    }

    std::string serialized_payload;
    std::vector<std::pair<Ref<Resource>, std::string>> pending_takeover_paths;
    if (!SerializeToString(path, resource, &serialized_payload, flags, nullptr, &pending_takeover_paths)) {
        return false;
    }

    std::filesystem::path target_path(global_path);
    struct stat target_stat{};
    bool target_exists = false;
    // Follow the final link as an ordinary write would, even if its referent is new.
    for (unsigned links = 0; ; ++links) {
        if (::lstat(target_path.c_str(), &target_stat) != 0) {
            if (errno == ENOENT) {
                break;
            }
            LOG_ERROR("Cannot inspect scene save target '{}': {}", target_path.string(),
                      std::generic_category().message(errno));
            return false;
        }
        if (!S_ISLNK(target_stat.st_mode)) {
            if (!S_ISREG(target_stat.st_mode) || ::faccessat(AT_FDCWD, target_path.c_str(), W_OK, AT_EACCESS) != 0) {
                LOG_ERROR("Scene save target '{}' must be a writable regular file.", target_path.string());
                return false;
            }
            target_exists = true;
            break;
        }
        std::error_code ec;
        auto link = std::filesystem::read_symlink(target_path, ec);
        if (ec || links >= 40) {
            LOG_ERROR("Cannot resolve symbolic link '{}' while saving '{}'.", target_path.string(), global_path);
            return false;
        }
        target_path = target_path.parent_path() / link;
    }

    static std::atomic<std::uint64_t> s_temp_file_counter{0};
    int fd;
    std::filesystem::path temp_path;
    for (;;) {
        const auto sequence = s_temp_file_counter.fetch_add(1, std::memory_order_relaxed);
        temp_path = target_path.parent_path() / fmt::format(".gobot-save-{}-{}", ::getpid(), sequence);
        if (temp_path == target_path) {
            continue;
        }
        fd = ::open(temp_path.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, target_exists ? 0600 : 0666);
        if (fd >= 0 || errno != EEXIST) {
            break;
        }
    }
    if (fd < 0) {
        LOG_ERROR("Cannot create temporary file for '{}': {}", global_path, std::generic_category().message(errno));
        return false;
    }

    int write_error = 0;
    std::FILE* file = ::fdopen(fd, "wb");
    if (file == nullptr) {
        write_error = errno != 0 ? errno : EIO;
        ::close(fd);
    } else {
        if (std::fwrite(serialized_payload.data(), 1, serialized_payload.size(), file) != serialized_payload.size() ||
            std::fflush(file) != 0 ||
            (target_exists && ::fchmod(fd, target_stat.st_mode & 0777) != 0)) {
            write_error = errno != 0 ? errno : EIO;
        }
        if (std::fclose(file) != 0 && write_error == 0) {
            write_error = errno != 0 ? errno : EIO;
        }
    }
    if (write_error == 0 && ::rename(temp_path.c_str(), target_path.c_str()) == 0) {
        if (takeover_paths_) {
            for (const auto& [saved_resource, sub_id] : pending_takeover_paths) {
                saved_resource->SetUniqueId(sub_id);
                saved_resource->SetPathWithoutCache(path + "::" + sub_id);
            }
        }
        return true;
    }
    const int save_error = write_error != 0 ? write_error : errno;
    ::unlink(temp_path.c_str());
    LOG_ERROR("Failed to replace scene resource '{}': {}", global_path, std::generic_category().message(save_error));
    return false;
}

void ResourceFormatSaverSceneInstance::FindSceneResources(const Ref<PackedScene>& packed_scene) {
    if (!packed_scene.IsValid() || !packed_scene->GetState().IsValid()) {
        return;
    }

    Ref<SceneState> state = packed_scene->GetState();
    for (std::size_t i = 0; i < state->GetNodeCount(); ++i) {
        const SceneState::NodeData* node_data = state->GetNodeData(i);
        if (node_data == nullptr) {
            continue;
        }

        if (node_data->instance.IsValid()) {
            Ref<Resource> instance_resource = node_data->instance;
            FindResources(Variant(instance_resource));
        }

        for (const auto& property : node_data->properties) {
            FindResources(property.value);
        }

        for (const auto& property_override : node_data->overrides) {
            FindResources(property_override.value);
        }
    }
}

Json ResourceFormatSaverSceneInstance::SaveSceneNodes() {
    Json nodes_json = Json::array();
    if (!packed_scene_.IsValid() || !packed_scene_->GetState().IsValid()) {
        return nodes_json;
    }

    Ref<SceneState> state = packed_scene_->GetState();
    for (std::size_t i = 0; i < state->GetNodeCount(); ++i) {
        const SceneState::NodeData* node_data = state->GetNodeData(i);
        if (node_data == nullptr) {
            continue;
        }

        Json node_json;
        node_json["type"] = node_data->type;
        node_json["name"] = node_data->name;
        node_json["parent"] = node_data->parent;
        if (!node_data->parent_subpath.IsEmpty()) {
            node_json["parent_subpath"] = static_cast<std::string>(node_data->parent_subpath);
        }
        if (node_data->instance.IsValid()) {
            Ref<Resource> instance_resource = node_data->instance;
            node_json["instance"] = VariantSerializer::VariantToJson(Variant(instance_resource), this);

            Json overrides_json = Json::object();
            Json override_types_json = Json::object();
            auto record_override_entry =
                    [this, &overrides_json, &override_types_json](
                            const std::string& target_key,
                            const std::string& property_name,
                            const Variant& value,
                            const std::optional<Json>& raw_json) {
                if (!overrides_json.contains(target_key)) {
                    overrides_json[target_key] = Json::object();
                }
                if (value.is_valid()) {
                    Json serialized = VariantSerializer::VariantToJson(value, this);
                    overrides_json[target_key][property_name] = serialized;
                    if (IsRefWrapperType(value.get_type()) && serialized.is_string()) {
                        if (!override_types_json.contains(target_key)) {
                            override_types_json[target_key] = Json::object();
                        }
                        override_types_json[target_key][property_name] = "Resource";
                    } else if (ParseSceneDocumentResourceReference(serialized, nullptr, nullptr)) {
                        if (!override_types_json.contains(target_key)) {
                            override_types_json[target_key] = Json::object();
                        }
                        override_types_json[target_key][property_name] = "String";
                    }
                } else if (raw_json.has_value()) {
                    overrides_json[target_key][property_name] = *raw_json;
                    if (ParseSceneDocumentResourceReference(*raw_json, nullptr, nullptr)) {
                        if (!override_types_json.contains(target_key)) {
                            override_types_json[target_key] = Json::object();
                        }
                        override_types_json[target_key][property_name] = "String";
                    }
                }
            };

            if (!node_data->properties.empty()) {
                const Type root_type = Type::get_by_name(node_data->type);
                for (const auto& property : node_data->properties) {
                    if (property.name.empty() || property.name == "name") {
                        continue;
                    }
                    if (root_type.is_valid()) {
                        const Property reflected = root_type.get_property(property.name);
                        if (reflected.is_valid() && !GetScenePropertyInfo(reflected).instance_overridable) {
                            continue;
                        }
                    }
                    record_override_entry(".", property.name, property.value, std::nullopt);
                }
            }

            for (const auto& property_override : node_data->overrides) {
                if (property_override.property.empty() || property_override.property == "name") {
                    continue;
                }
                NodePath normalized_target;
                if (!PackedScene::NormalizeOverrideTarget(property_override.target, &normalized_target)) {
                    continue;
                }
                const std::string target_key = static_cast<std::string>(normalized_target);
                record_override_entry(
                        target_key,
                        property_override.property,
                        property_override.value,
                        property_override.raw_json);
            }

            if (!overrides_json.empty()) {
                node_json["overrides"] = std::move(overrides_json);
            }
            if (!override_types_json.empty()) {
                node_json["override_types"] = std::move(override_types_json);
            }
        } else {
            Json properties_json = Json::object();
            for (const auto& property : node_data->properties) {
                Json property_json = VariantSerializer::VariantToJson(property.value, this);
                properties_json[property.name] = property_json;
            }
            node_json["properties"] = std::move(properties_json);
        }

        nodes_json.push_back(node_json);
    }

    return nodes_json;
}

std::string ResourceFormatSaverSceneInstance::RegisterExternalResource(const Ref<Resource>& resource) {
    if (!resource.IsValid()) {
        return {};
    }
    if (const auto existing = external_resources_.find(resource); existing != external_resources_.end()) {
        return existing->second;
    }

    const std::string type(resource->GetClassStringName());
    const std::string path = resource->GetPath();
    std::string key;
    key.reserve(type.size() + 1 + path.size());
    key.append(type);
    key.push_back('\0');
    key.append(path);

    if (const auto existing_by_key = external_resource_ids_by_key_.find(key);
        existing_by_key != external_resource_ids_by_key_.end()) {
        external_resources_[resource] = existing_by_key->second;
        return existing_by_key->second;
    }

    const std::string id = std::to_string(external_resource_entries_.size() + 1) + "_" +
                           Resource::GenerateResourceUniqueId();
    external_resource_ids_by_key_.emplace(std::move(key), id);
    external_resource_entries_.push_back({type, path, id});
    external_resources_[resource] = id;
    return id;
}

void ResourceFormatSaverSceneInstance::FindResources(const Variant &variant, bool main) {
    auto type = variant.get_type();
    auto type_category = GetTypeCategory(type);

    if (type_category == TypeCategory::Ref) {
        bool success{false};
        auto res = variant.convert<Ref<Resource>>(&success);
        if (!success) {
            LOG_ERROR("Cannot convert variant: {} to Ref<Resource>", variant.get_type().get_name().data());
            return;
        }
        if (!res.IsValid() || external_resources_.contains(res)) {
            return;
        }
        // built in means internal_resources_
        if (!main && !res->IsBuiltIn()) {
            if (res->GetPath() == local_path_) {
                LOG_ERROR("Circular reference to resource being saved found: {}.", local_path_);
                has_self_reference_ = true;
                return;
            }

            RegisterExternalResource(res);
            return;
        }

        if (resource_set_.contains(res)) {
            return;
        }


        for (auto& prop : Object::GetDerivedTypeByInstance(variant).get_properties()) {
            if (prop.is_readonly()) {
                continue;
            }
            PropertyInfo property_info;
            auto meta_data = prop.get_metadata(PROPERTY_INFO_KEY);
            if (meta_data.is_valid()) {
                property_info = meta_data.get_value<PropertyInfo>();
            }
            USING_ENUM_BITWISE_OPERATORS;
            if ((bool)(property_info.usage & PropertyUsageFlags::Storage)) {
                Variant v = res->Get(prop.get_name().data());
                FindResources(v);
            }
        }

        resource_set_.insert(res); //saved after, so the children it needs are available when loaded
        saved_resources_.push_back(res);

    } else if (type_category == TypeCategory::Array) {
        auto view = variant.create_sequential_view();
        for (auto& item : view) {
            const Type item_type = item.get_type();
            const Variant v = (item_type.is_wrapper() && !IsRefWrapperType(item_type))
                    ? item.extract_wrapped_value()
                    : item;
            FindResources(v);
        }
    } else if (type_category == TypeCategory::Dictionary) {
        auto view = variant.create_associative_view();
        for (auto& [key, value] : view) {
            const Type key_type = key.get_type();
            const Variant k = (key_type.is_wrapper() && !IsRefWrapperType(key_type))
                    ? key.extract_wrapped_value()
                    : key;
            FindResources(k);
            const Type val_type = value.get_type();
            const Variant v = (val_type.is_wrapper() && !IsRefWrapperType(val_type))
                    ? value.extract_wrapped_value()
                    : value;
            FindResources(v);
        }
    }  else if (type_category == TypeCategory::Compound) {
        for (auto &prop: type.get_properties()) {
            PropertyInfo property_info;
            auto meta_data = prop.get_metadata(PROPERTY_INFO_KEY);
            if (meta_data.is_valid()) {
                property_info = meta_data.get_value<PropertyInfo>();
            }
            USING_ENUM_BITWISE_OPERATORS;
            if ((bool) (property_info.usage & PropertyUsageFlags::Storage)) {
                Variant v = prop.get_value(variant);
                FindResources(v);
            }
        }
    }

    // Other types won't handle.
}

ResourceFormatSaverScene* ResourceFormatSaverScene::s_singleton = nullptr;

ResourceFormatSaverScene::ResourceFormatSaverScene() {
    s_singleton = this;
}

ResourceFormatSaverScene::~ResourceFormatSaverScene() {
    s_singleton = nullptr;
}

ResourceFormatSaverScene* ResourceFormatSaverScene::GetInstance() {
    ERR_FAIL_COND_V_MSG(s_singleton == nullptr, nullptr, "Must call this after initialize ResourceFormatSaverScene");
    return s_singleton;
}

bool ResourceFormatSaverScene::Save(const Ref<Resource> &resource, const std::string &path, ResourceSaverFlags flags) {
    if (ToLower(GetFileExtension(path)) == "jscn" && !gobot::dynamic_pointer_cast<PackedScene>(resource)) {
        return false;
    }

    ResourceFormatSaverSceneInstance saver;
    return saver.Save(path, resource, flags);
}

void ResourceFormatSaverScene::GetRecognizedExtensions(const Ref<Resource> &resource,
                                                       std::vector<std::string>* extensions) const {
    if (gobot::dynamic_pointer_cast<PackedScene>(resource)) {
        extensions->push_back("jscn"); // scene.
    } else {
        extensions->push_back("jres"); // resource.
    }
}

bool ResourceFormatSaverScene::Recognize(const Ref<Resource> &resource) const {
    return true;
}




}
