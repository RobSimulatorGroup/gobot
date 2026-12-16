/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "gobot/core/io/scene_document_migration.hpp"

#include <cstdint>
#include <limits>
#include <unordered_map>
#include <unordered_set>
#include <utility>

#include <fmt/format.h>

#include "gobot/core/object.hpp"
#include "gobot/core/string_utils.hpp"
#include "gobot/log.hpp"

namespace gobot {
namespace {

bool IsPropertyInstanceOverridable(const std::string& node_type_name, const std::string& property_name) {
    if (property_name.empty() || property_name == "name") {
        return false;
    }
    if (node_type_name.empty()) {
        return true;
    }
    const Type node_type = Type::get_by_name(node_type_name);
    if (!node_type.is_valid()) {
        return true;
    }
    const Property reflected = node_type.get_property(property_name);
    if (!reflected.is_valid()) {
        return true;
    }
    const Variant metadata = reflected.get_metadata(PROPERTY_INFO_KEY);
    if (!metadata.is_valid()) {
        return true;
    }
    const PropertyInfo info = metadata.get_value<PropertyInfo>();
    return info.instance_overridable;
}

bool MigrateV3ToV4(Json& document,
                   SceneDocumentKind kind,
                   const std::string& source_path,
                   std::string* error) {
    if (kind == SceneDocumentKind::Resource) {
        return true;
    }

    const auto nodes_it = document.find("__NODES__");
    if (nodes_it == document.end()) {
        return true;
    }
    if (!nodes_it->is_array()) {
        if (error != nullptr) {
            *error = "__NODES__ must be an array.";
        }
        return false;
    }

    for (auto& node : *nodes_it) {
        if (!node.is_object() || !node.contains("instance")) {
            continue;
        }

        const auto props_it = node.find("properties");
        if (props_it == node.end()) {
            continue;
        }
        if (!props_it->is_object()) {
            if (error != nullptr) {
                *error = "Scene instance node properties must be an object.";
            }
            return false;
        }

        std::string node_type_name;
        if (const auto type_it = node.find("type"); type_it != node.end() && type_it->is_string()) {
            node_type_name = type_it->get<std::string>();
        } else if (const auto legacy_type_it = node.find("__TYPE__");
                   legacy_type_it != node.end() && legacy_type_it->is_string()) {
            node_type_name = legacy_type_it->get<std::string>();
        }

        Json overrides = Json::object();
        if (const auto existing_overrides = node.find("overrides"); existing_overrides != node.end()) {
            if (!existing_overrides->is_object()) {
                if (error != nullptr) {
                    *error = "Scene instance node overrides must be an object.";
                }
                return false;
            }
            overrides = *existing_overrides;
        }

        Json root_overrides = Json::object();
        if (const auto existing_root = overrides.find("."); existing_root != overrides.end()) {
            if (!existing_root->is_object()) {
                if (error != nullptr) {
                    *error = "Scene instance root overrides entry '.' must be an object.";
                }
                return false;
            }
            root_overrides = *existing_root;
        }

        for (const auto& [prop_name, prop_value] : props_it->items()) {
            if (!IsPropertyInstanceOverridable(node_type_name, prop_name)) {
                LOG_TRACE("Skipping non-overridable v3 instance property '{}' on '{}' during v3 -> v4 migration of '{}'.",
                          prop_name,
                          node_type_name,
                          source_path);
                continue;
            }
            if (!root_overrides.contains(prop_name)) {
                root_overrides[prop_name] = prop_value;
            }
        }

        node.erase("properties");
        if (!root_overrides.empty()) {
            overrides["."] = std::move(root_overrides);
        }
        if (!overrides.empty()) {
            node["overrides"] = std::move(overrides);
        }
    }

    // Legacy v3 non-instance Motion-mode robots did not serialize motion_reference_position;
    // their assembly pose corresponded to the saved joint_position. Backfill it in memory so
    // deferred joint_position restoration preserves legacy assembly poses without double-motion.
    auto get_node_type_name = [](const Json& node) -> std::string {
        if (const auto it = node.find("type"); it != node.end() && it->is_string()) {
            return it->get<std::string>();
        }
        if (const auto it = node.find("__TYPE__"); it != node.end() && it->is_string()) {
            return it->get<std::string>();
        }
        return {};
    };
    auto get_parent_index = [](const Json& node) -> int {
        const auto it = node.contains("parent") ? node.find("parent") : node.find("__PARENT__");
        if (it == node.end() || !it->is_number_integer()) {
            return -1;
        }
        return it->get<int>();
    };
    const std::size_t node_count = nodes_it->size();
    auto has_motion_robot_ancestor = [&](std::size_t idx) -> bool {
        int current = get_parent_index((*nodes_it)[idx]);
        std::size_t hops = 0;
        while (current >= 0 && static_cast<std::size_t>(current) < node_count && hops < node_count) {
            const Json& ancestor = (*nodes_it)[static_cast<std::size_t>(current)];
            if (ancestor.is_object() &&
                !ancestor.contains("instance") &&
                get_node_type_name(ancestor) == "Robot3D") {
                const auto props_it = ancestor.find("properties");
                if (props_it != ancestor.end() && props_it->is_object()) {
                    const auto mode_it = props_it->find("mode");
                    if (mode_it != props_it->end() &&
                        mode_it->is_string() &&
                        mode_it->get<std::string>() == "Motion") {
                        return true;
                    }
                }
                return false;
            }
            current = get_parent_index(ancestor);
            ++hops;
        }
        return false;
    };

    for (std::size_t i = 0; i < node_count; ++i) {
        Json& node = (*nodes_it)[i];
        if (!node.is_object() || node.contains("instance") || get_node_type_name(node) != "Joint3D") {
            continue;
        }
        const auto props_it = node.find("properties");
        if (props_it == node.end() || !props_it->is_object()) {
            continue;
        }
        if (props_it->contains("joint_position") &&
            !props_it->contains("motion_reference_position") &&
            has_motion_robot_ancestor(i)) {
            (*props_it)["motion_reference_position"] = (*props_it)["joint_position"];
        }
    }

    return true;
}

bool MigrateV4ToV5(Json& document,
                   SceneDocumentKind kind,
                   const std::string& source_path,
                   std::string* error) {
    if (kind == SceneDocumentKind::Resource) {
        return true;
    }

    const auto nodes_it = document.find("__NODES__");
    if (nodes_it == document.end()) {
        return true;
    }
    if (!nodes_it->is_array()) {
        if (error != nullptr) {
            *error = "__NODES__ must be an array.";
        }
        return false;
    }

    const std::size_t node_count = nodes_it->size();
    std::vector<bool> is_instance_node(node_count, false);
    for (std::size_t i = 0; i < node_count; ++i) {
        const Json& node = (*nodes_it)[i];
        if (!node.is_object()) {
            continue;
        }
        if (node.contains("parent_subpath")) {
            if (error != nullptr) {
                *error = "Scene v4 document must not contain 'parent_subpath' (requires __VERSION__ 5).";
            }
            return false;
        }
        if (node.contains("instance")) {
            is_instance_node[i] = true;
        }
    }

    // Legacy v3/v4 documents accepted by HasValidHierarchy could parent a node directly under an
    // instance node without 'parent_subpath' (and optionally without a 'name', or with duplicate
    // normalized sibling names). Normalize those legacy entries to "." and assign deterministic
    // collision-free names when unnamed or colliding so they remain loadable under v5 validation.
    auto normalize_legacy_name = [](const std::string& raw) -> std::string {
        if (raw.empty()) {
            return {};
        }
        bool valid_exact = true;
        for (char ch : raw) {
            if (ch == '.' || ch == ':' || ch == '/' || ch == '\\' || ch == ' ') {
                valid_exact = false;
                break;
            }
        }
        if (valid_exact) {
            return raw;
        }
        std::string stripped;
        stripped.reserve(raw.size());
        for (char ch : raw) {
            if (ch != '.' && ch != ':' && ch != '/' && ch != '\\' && ch != ' ' && ch != '@') {
                stripped.push_back(ch);
            }
        }
        return stripped;
    };
    auto strip_type_chars = [](const std::string& raw) -> std::string {
        std::string out;
        out.reserve(raw.size());
        for (char ch : raw) {
            if (ch != '.' && ch != ':' && ch != '/' && ch != '\\' && ch != ' ' && ch != '@') {
                out.push_back(ch);
            }
        }
        return out;
    };

    std::unordered_map<std::size_t, std::unordered_set<std::string>> claimed_legacy_names_by_parent;

    for (std::size_t i = 0; i < node_count; ++i) {
        Json& node = (*nodes_it)[i];
        if (!node.is_object()) {
            continue;
        }
        auto parent_it = node.find("parent");
        if (parent_it == node.end()) {
            parent_it = node.find("__PARENT__");
        }
        if (parent_it == node.end() || !parent_it->is_number_integer()) {
            continue;
        }
        const std::int64_t parent_idx = parent_it->get<std::int64_t>();
        if (parent_idx >= 0 &&
            static_cast<std::size_t>(parent_idx) < node_count &&
            is_instance_node[static_cast<std::size_t>(parent_idx)]) {
            LOG_TRACE("Migrating legacy direct child at index {} under instance parent {} in '{}' to parent_subpath '.'.",
                      i,
                      parent_idx,
                      source_path);
            node["parent_subpath"] = ".";

            std::string normalized_name;
            const auto name_it = node.find("name");
            if (name_it != node.end()) {
                if (!name_it->is_string()) {
                    if (error != nullptr) {
                        *error = fmt::format(
                                "Scene node at index {} has non-string 'name' in '{}'.",
                                i,
                                source_path);
                    }
                    return false;
                }
                normalized_name = normalize_legacy_name(name_it->get<std::string>());
            }

            auto& claimed = claimed_legacy_names_by_parent[static_cast<std::size_t>(parent_idx)];
            if (normalized_name.empty() || claimed.contains(normalized_name)) {
                std::string base_part = normalized_name;
                if (base_part.empty()) {
                    if (const auto type_it = node.find("type"); type_it != node.end() && type_it->is_string()) {
                        base_part = strip_type_chars(type_it->get<std::string>());
                    } else if (const auto legacy_type_it = node.find("__TYPE__");
                               legacy_type_it != node.end() && legacy_type_it->is_string()) {
                        base_part = strip_type_chars(legacy_type_it->get<std::string>());
                    }
                    if (base_part.empty()) {
                        base_part = "Node";
                    }
                }
                std::string candidate = fmt::format("@{}@legacy_{}", base_part, i);
                for (std::size_t suffix = 1; claimed.contains(candidate); ++suffix) {
                    candidate = fmt::format("@{}@legacy_{}_{}", base_part, i, suffix);
                }
                node["name"] = candidate;
                claimed.insert(std::move(candidate));
            } else {
                claimed.insert(std::move(normalized_name));
            }
        }
    }

    return true;
}

} // namespace

const std::vector<SceneDocumentMigrationStep>& GetSceneDocumentMigrationSteps() {
    static const std::vector<SceneDocumentMigrationStep> kSteps{
            {3, 4, &MigrateV3ToV4},
            {4, 5, &MigrateV4ToV5}
    };
    return kSteps;
}

bool ValidateSceneDocumentHeader(
        const Json& document,
        const std::string& source_path,
        int min_supported_version,
        int max_supported_version,
        SceneDocumentKind* out_kind,
        int* out_version,
        std::string* out_error) {
    if (out_error != nullptr) {
        out_error->clear();
    }
    auto set_error = [&](std::string message) -> bool {
        if (out_error != nullptr) {
            *out_error = std::move(message);
        }
        return false;
    };

    if (min_supported_version > max_supported_version) {
        return set_error(fmt::format(
                "Invalid scene/resource migration bounds for '{}': min supported version {} exceeds target version {}.",
                source_path,
                min_supported_version,
                max_supported_version));
    }

    if (!document.is_object()) {
        return set_error(fmt::format("Scene/resource root JSON must be an object in '{}'.", source_path));
    }

    const auto version_it = document.find("__VERSION__");
    if (version_it == document.end() ||
        (!version_it->is_number_integer() && !version_it->is_number_unsigned())) {
        return set_error(fmt::format("The json in '{}' must contain integer __VERSION__.", source_path));
    }

    int version = 0;
    if (version_it->is_number_unsigned()) {
        const auto raw = version_it->get<std::uint64_t>();
        if (max_supported_version < 0 || raw > static_cast<std::uint64_t>(max_supported_version)) {
            return set_error(fmt::format(
                    "Unsupported future scene/resource version {} in '{}'; latest supported version is {}.",
                    raw,
                    source_path,
                    max_supported_version));
        }
        if (min_supported_version > 0 && raw < static_cast<std::uint64_t>(min_supported_version)) {
            return set_error(fmt::format(
                    "Unsupported legacy scene/resource version {} in '{}'; minimum supported version is {}.",
                    raw,
                    source_path,
                    min_supported_version));
        }
        version = static_cast<int>(raw);
    } else {
        const auto raw = version_it->get<std::int64_t>();
        if (raw < static_cast<std::int64_t>(min_supported_version)) {
            return set_error(fmt::format(
                    "Unsupported legacy scene/resource version {} in '{}'; minimum supported version is {}.",
                    raw,
                    source_path,
                    min_supported_version));
        }
        if (raw > static_cast<std::int64_t>(max_supported_version)) {
            return set_error(fmt::format(
                    "Unsupported future scene/resource version {} in '{}'; latest supported version is {}.",
                    raw,
                    source_path,
                    max_supported_version));
        }
        version = static_cast<int>(raw);
    }

    const auto meta_type_it = document.find("__META_TYPE__");
    if (meta_type_it == document.end() || !meta_type_it->is_string()) {
        return set_error(fmt::format("The json in '{}' must contain string __META_TYPE__.", source_path));
    }

    const std::string meta_type = meta_type_it->get<std::string>();
    SceneDocumentKind kind = SceneDocumentKind::Scene;
    if (meta_type == "SCENE") {
        kind = SceneDocumentKind::Scene;
    } else if (meta_type == "RESOURCE") {
        kind = SceneDocumentKind::Resource;
    } else {
        return set_error(fmt::format(
                "Unsupported __META_TYPE__ '{}' in '{}'; expected SCENE or RESOURCE.",
                meta_type,
                source_path));
    }

    if (out_kind != nullptr) {
        *out_kind = kind;
    }
    if (out_version != nullptr) {
        *out_version = version;
    }
    return true;
}

bool ParseSceneDocumentResourceReference(
        const Json& value,
        bool* out_is_external,
        std::string* out_id) {
    if (!value.is_string()) {
        return false;
    }
    const std::string text = value.get<std::string>();
    constexpr std::string_view kExtPrefix = "ExtResource(";
    constexpr std::string_view kSubPrefix = "SubResource(";
    if (text.empty() || text.back() != ')') {
        return false;
    }
    if (text.starts_with(kExtPrefix) && text.size() > kExtPrefix.size() + 1) {
        if (out_is_external != nullptr) {
            *out_is_external = true;
        }
        if (out_id != nullptr) {
            *out_id = text.substr(kExtPrefix.size(), text.size() - kExtPrefix.size() - 1);
        }
        return true;
    }
    if (text.starts_with(kSubPrefix) && text.size() > kSubPrefix.size() + 1) {
        if (out_is_external != nullptr) {
            *out_is_external = false;
        }
        if (out_id != nullptr) {
            *out_id = text.substr(kSubPrefix.size(), text.size() - kSubPrefix.size() - 1);
        }
        return true;
    }
    return false;
}

bool ParseSceneDocumentExternalResources(
        const Json& document,
        const std::string& owner_local_path,
        std::vector<SceneDocumentExternalResourceEntry>* out_entries,
        std::string* out_error) {
    if (out_entries != nullptr) {
        out_entries->clear();
    }
    if (out_error != nullptr) {
        out_error->clear();
    }
    auto set_error = [&](std::string message) -> bool {
        if (out_error != nullptr) {
            *out_error = std::move(message);
        }
        return false;
    };

    if (!document.is_object()) {
        return set_error(fmt::format(
                "Scene/resource root JSON must be an object in '{}'.", owner_local_path));
    }

    const auto ext_it = document.find("__EXT_RESOURCES__");
    if (ext_it == document.end()) {
        return true;
    }
    if (!ext_it->is_array()) {
        return set_error(fmt::format(
                "__EXT_RESOURCES__ must be an array in '{}'.", owner_local_path));
    }

    std::unordered_set<std::string> seen_ids;
    for (const auto& ext_res : *ext_it) {
        if (!ext_res.is_object()) {
            return set_error(fmt::format(
                    "External resource entry must be an object in '{}'.", owner_local_path));
        }
        if (!ext_res.contains("__PATH__") || !ext_res["__PATH__"].is_string()) {
            return set_error(fmt::format(
                    "Missing string '__PATH__' in external resource of '{}'.", owner_local_path));
        }
        if (!ext_res.contains("__TYPE__") || !ext_res["__TYPE__"].is_string()) {
            return set_error(fmt::format(
                    "Missing string '__TYPE__' in external resource of '{}'.", owner_local_path));
        }
        if (!ext_res.contains("__ID__") || !ext_res["__ID__"].is_string()) {
            return set_error(fmt::format(
                    "Missing string '__ID__' in external resource of '{}'.", owner_local_path));
        }

        const std::string raw_path = ext_res["__PATH__"].get<std::string>();
        const std::string type = ext_res["__TYPE__"].get<std::string>();
        const std::string id = ext_res["__ID__"].get<std::string>();
        if (raw_path.empty()) {
            return set_error(fmt::format(
                    "External resource '{}' of type '{}' has an empty path in '{}'.",
                    id,
                    type,
                    owner_local_path));
        }

        const std::string resolved_path = ResolveExternalResourcePath(owner_local_path, raw_path);
        if (resolved_path.empty()) {
            return set_error(fmt::format(
                    "External resource '{}' of type '{}' resolved to an empty path in '{}'.",
                    id,
                    type,
                    owner_local_path));
        }

        if (!seen_ids.insert(id).second) {
            return set_error(fmt::format(
                    "Duplicate external resource id '{}' in '{}'.", id, owner_local_path));
        }

        if (out_entries != nullptr) {
            out_entries->push_back(SceneDocumentExternalResourceEntry{
                    id, type, raw_path, resolved_path});
        }
    }
    return true;
}

bool ParseSceneDocumentSubResources(
        const Json& document,
        const std::string& owner_local_path,
        std::vector<SceneDocumentSubResourceSummary>* out_entries,
        std::string* out_error) {
    if (out_entries != nullptr) {
        out_entries->clear();
    }
    if (out_error != nullptr) {
        out_error->clear();
    }
    auto set_error = [&](std::string message) -> bool {
        if (out_error != nullptr) {
            *out_error = std::move(message);
        }
        return false;
    };

    if (!document.is_object()) {
        return set_error(fmt::format(
                "Scene/resource root JSON must be an object in '{}'.", owner_local_path));
    }

    const auto sub_it = document.find("__SUB_RESOURCES__");
    if (sub_it == document.end()) {
        return true;
    }
    if (!sub_it->is_array()) {
        return set_error(fmt::format(
                "__SUB_RESOURCES__ must be an array in '{}'.", owner_local_path));
    }

    std::unordered_set<std::string> seen_ids;
    for (const auto& sub_res : *sub_it) {
        if (!sub_res.is_object()) {
            return set_error(fmt::format(
                    "Sub-resource entry must be an object in '{}'.", owner_local_path));
        }
        if (!sub_res.contains("__TYPE__") || !sub_res["__TYPE__"].is_string()) {
            return set_error(fmt::format(
                    "Missing string '__TYPE__' in sub-resource of '{}'.", owner_local_path));
        }
        if (!sub_res.contains("__ID__") || !sub_res["__ID__"].is_string()) {
            return set_error(fmt::format(
                    "Missing string '__ID__' in sub-resource of '{}'.", owner_local_path));
        }

        const std::string type = sub_res["__TYPE__"].get<std::string>();
        const std::string id = sub_res["__ID__"].get<std::string>();
        if (!seen_ids.insert(id).second) {
            return set_error(fmt::format(
                    "Duplicate sub-resource id '{}' in '{}'.", id, owner_local_path));
        }

        if (out_entries != nullptr) {
            out_entries->push_back(SceneDocumentSubResourceSummary{id, type});
        }
    }
    return true;
}

bool ValidateSceneDocumentInstanceReferences(
        const Json& document,
        SceneDocumentKind kind,
        const std::string& owner_local_path,
        const std::vector<SceneDocumentExternalResourceEntry>& ext_entries,
        const std::vector<SceneDocumentSubResourceSummary>& sub_entries,
        std::unordered_set<std::string>* out_instance_ext_ids,
        std::string* out_error) {
    if (out_instance_ext_ids != nullptr) {
        out_instance_ext_ids->clear();
    }
    if (out_error != nullptr) {
        out_error->clear();
    }
    auto set_error = [&](std::string message) -> bool {
        if (out_error != nullptr) {
            *out_error = std::move(message);
        }
        return false;
    };

    if (!document.is_object()) {
        return set_error(fmt::format(
                "Scene/resource root JSON must be an object in '{}'.", owner_local_path));
    }

    auto is_ref_wrapper_type = [](const Type& type) -> bool {
        if (type.is_wrapper() && type.get_wrapper_holder_type() == WrapperHolderType::Ref) {
            return true;
        }
        const Type raw_type = type.get_raw_type();
        return raw_type.is_wrapper() && raw_type.get_wrapper_holder_type() == WrapperHolderType::Ref;
    };

    std::unordered_set<std::string> ext_ids;
    ext_ids.reserve(ext_entries.size());
    for (const auto& entry : ext_entries) {
        ext_ids.insert(entry.id);
    }

    std::unordered_map<std::string, std::string> sub_types_by_id;
    sub_types_by_id.reserve(sub_entries.size());
    for (const auto& entry : sub_entries) {
        sub_types_by_id.emplace(entry.id, entry.type);
    }

    auto validate_ref_properties = [&](const Type& owner_type,
                                       const Json& props_json,
                                       const std::unordered_set<std::string>& allowed_sub_ids,
                                       bool skip_dunder_keys,
                                       const std::string& context_label) -> bool {
        if (!owner_type.is_valid() || !props_json.is_object()) {
            return true;
        }
        for (const auto& [prop_name, prop_val] : props_json.items()) {
            if (prop_name == "resource_path" || (skip_dunder_keys && prop_name.starts_with("__"))) {
                continue;
            }
            const Property prop = owner_type.get_property(prop_name);
            if (!prop.is_valid() || prop.is_readonly()) {
                continue;
            }
            if (!is_ref_wrapper_type(prop.get_type()) || prop_val.is_null()) {
                continue;
            }
            bool is_external = false;
            std::string ref_id;
            if (!ParseSceneDocumentResourceReference(prop_val, &is_external, &ref_id)) {
                return set_error(fmt::format(
                        "Malformed resource reference for property '{}' on {} in '{}'.",
                        prop_name,
                        context_label,
                        owner_local_path));
            }
            if (is_external) {
                if (!ext_ids.contains(ref_id)) {
                    return set_error(fmt::format(
                            "Cannot find ext-resource of id '{}' for property '{}' on {} in '{}'.",
                            ref_id,
                            prop_name,
                            context_label,
                            owner_local_path));
                }
            } else if (!allowed_sub_ids.contains(ref_id)) {
                return set_error(fmt::format(
                        "Cannot find sub-resource of id '{}' for property '{}' on {} in '{}'.",
                        ref_id,
                        prop_name,
                        context_label,
                        owner_local_path));
            }
        }
        return true;
    };

    std::unordered_set<std::string> defined_sub_ids;
    defined_sub_ids.reserve(sub_entries.size());
    if (const auto sub_it = document.find("__SUB_RESOURCES__");
        sub_it != document.end() && sub_it->is_array()) {
        for (const auto& sub_res : *sub_it) {
            if (!sub_res.is_object()) {
                continue;
            }
            const std::string sub_type_name = sub_res["__TYPE__"].get<std::string>();
            const std::string sub_id = sub_res["__ID__"].get<std::string>();
            if (!validate_ref_properties(
                        Type::get_by_name(sub_type_name),
                        sub_res,
                        defined_sub_ids,
                        true,
                        fmt::format("sub-resource '{}' ({})", sub_id, sub_type_name))) {
                return false;
            }
            defined_sub_ids.insert(sub_id);
        }
    }

    if (kind == SceneDocumentKind::Resource) {
        if (document.contains("__NODES__")) {
            return set_error(fmt::format(
                    "__NODES__ requires __META_TYPE__: SCENE in '{}'.", owner_local_path));
        }
        const auto res_it = document.find("__RESOURCE__");
        if (res_it == document.end() || !res_it->is_object()) {
            return set_error(fmt::format(
                    "Resource document '{}' must contain object __RESOURCE__.", owner_local_path));
        }
        if (const auto type_it = document.find("__TYPE__");
            type_it != document.end() && type_it->is_string()) {
            const std::string main_type_name = type_it->get<std::string>();
            if (!validate_ref_properties(
                        Type::get_by_name(main_type_name),
                        *res_it,
                        defined_sub_ids,
                        false,
                        fmt::format("resource '{}'", main_type_name))) {
                return false;
            }
        }
        return true;
    }

    if (document.contains("__RESOURCE__")) {
        return set_error(fmt::format(
                "__RESOURCE__ and __META_TYPE__: SCENE are conflicted in '{}'.", owner_local_path));
    }
    const auto nodes_it = document.find("__NODES__");
    if (nodes_it == document.end() || !nodes_it->is_array()) {
        return set_error(fmt::format(
                "Scene document '{}' must contain array __NODES__.", owner_local_path));
    }
    if (nodes_it->empty()) {
        return set_error(fmt::format(
                "Scene '{}' must contain at least one root node.", owner_local_path));
    }

    const Type packed_scene_type = Type::get_by_name("PackedScene");
    auto is_packed_scene_type_name = [&packed_scene_type](const std::string& type_name) -> bool {
        if (type_name == "PackedScene") {
            return true;
        }
        if (!packed_scene_type.is_valid()) {
            return false;
        }
        const Type resolved = Type::get_by_name(type_name);
        return resolved.is_valid() &&
               (resolved == packed_scene_type || resolved.is_derived_from(packed_scene_type));
    };

    for (std::size_t idx = 0; idx < nodes_it->size(); ++idx) {
        const Json& node_json = (*nodes_it)[idx];
        if (!node_json.is_object()) {
            return set_error(fmt::format(
                    "Scene node at index {} must be an object in '{}'.", idx, owner_local_path));
        }

        std::string node_type_name;
        if (node_json.contains("type") && node_json["type"].is_string()) {
            node_type_name = node_json["type"].get<std::string>();
        } else if (node_json.contains("__TYPE__") && node_json["__TYPE__"].is_string()) {
            node_type_name = node_json["__TYPE__"].get<std::string>();
        } else {
            return set_error(fmt::format(
                    "Scene node at index {} is missing string type in '{}'.", idx, owner_local_path));
        }

        std::string node_name;
        if (node_json.contains("name")) {
            if (!node_json["name"].is_string()) {
                return set_error(fmt::format(
                        "Scene node at index {} has non-string name in '{}'.", idx, owner_local_path));
            }
            node_name = node_json["name"].get<std::string>();
        }
        if (node_json.contains("parent_subpath") && !node_json["parent_subpath"].is_string()) {
            return set_error(fmt::format(
                    "Scene node '{}' parent_subpath must be a string in '{}'.",
                    node_name,
                    owner_local_path));
        }

        const auto instance_it = node_json.find("instance");
        if (instance_it == node_json.end()) {
            if (const auto props_it = node_json.find("properties"); props_it != node_json.end()) {
                if (!props_it->is_object()) {
                    return set_error(fmt::format(
                            "Scene node '{}' properties must be an object in '{}'.",
                            node_name,
                            owner_local_path));
                }
                if (!validate_ref_properties(
                            Type::get_by_name(node_type_name),
                            *props_it,
                            defined_sub_ids,
                            false,
                            fmt::format("scene node '{}' ({})", node_name, node_type_name))) {
                    return false;
                }
            }
            continue;
        }

        bool is_external = false;
        std::string ref_id;
        if (!ParseSceneDocumentResourceReference(*instance_it, &is_external, &ref_id)) {
            return set_error(fmt::format(
                    "Malformed scene instance reference for node '{}' in '{}'.",
                    node_name,
                    owner_local_path));
        }
        if (is_external) {
            if (!ext_ids.contains(ref_id)) {
                return set_error(fmt::format(
                        "Cannot find ext-resource of id '{}' for scene instance node '{}' in '{}'.",
                        ref_id,
                        node_name,
                        owner_local_path));
            }
            if (out_instance_ext_ids != nullptr) {
                out_instance_ext_ids->insert(ref_id);
            }
        } else {
            const auto sub_it = sub_types_by_id.find(ref_id);
            if (sub_it == sub_types_by_id.end()) {
                return set_error(fmt::format(
                        "Cannot find sub-resource of id '{}' for scene instance node '{}' in '{}'.",
                        ref_id,
                        node_name,
                        owner_local_path));
            }
            if (!is_packed_scene_type_name(sub_it->second)) {
                return set_error(fmt::format(
                        "Sub-resource '{}' of type '{}' referenced as scene instance for node '{}' is not a valid PackedScene in '{}'.",
                        ref_id,
                        sub_it->second,
                        node_name,
                        owner_local_path));
            }
        }

        if (node_json.contains("properties")) {
            return set_error(fmt::format(
                    "Scene instance node '{}' in '{}' must use 'overrides' instead of 'properties'.",
                    node_name,
                    owner_local_path));
        }
    }
    return true;
}

SceneDocumentMigrationResult MigrateSceneDocumentWithSteps(
        Json& document,
        const std::string& source_path,
        int min_supported_version,
        int target_version,
        const std::vector<SceneDocumentMigrationStep>& steps) {
    SceneDocumentMigrationResult result;
    result.target_version = target_version;

    int version = 0;
    if (!ValidateSceneDocumentHeader(
                document,
                source_path,
                min_supported_version,
                target_version,
                &result.kind,
                &version,
                &result.error)) {
        return result;
    }

    result.source_version = version;

    if (version == target_version) {
        result.ok = true;
        result.migrated = false;
        return result;
    }

    Json working = document;
    int current_version = version;
    while (current_version < target_version) {
        const SceneDocumentMigrationStep* matched_step = nullptr;
        for (const auto& step : steps) {
            if (step.from_version != current_version) {
                continue;
            }
            if (matched_step != nullptr) {
                result.error = fmt::format(
                        "Ambiguous scene/resource migration steps from version {} in '{}'.",
                        current_version,
                        source_path);
                return result;
            }
            matched_step = &step;
        }

        if (matched_step == nullptr) {
            result.error = fmt::format(
                    "Missing scene/resource migration step from version {} toward {} in '{}'.",
                    current_version,
                    target_version,
                    source_path);
            return result;
        }

        if (matched_step->to_version <= current_version ||
            matched_step->to_version > target_version ||
            !matched_step->migrate) {
            result.error = fmt::format(
                    "Invalid scene/resource migration step {} -> {} in '{}'.",
                    matched_step->from_version,
                    matched_step->to_version,
                    source_path);
            return result;
        }

        std::string step_error;
        if (!matched_step->migrate(working, result.kind, source_path, &step_error)) {
            if (!step_error.empty()) {
                result.error = fmt::format(
                        "Failed to migrate scene/resource '{}' from version {} to {}: {}",
                        source_path,
                        matched_step->from_version,
                        matched_step->to_version,
                        step_error);
            } else {
                result.error = fmt::format(
                        "Failed to migrate scene/resource '{}' from version {} to {}.",
                        source_path,
                        matched_step->from_version,
                        matched_step->to_version);
            }
            return result;
        }

        working["__VERSION__"] = matched_step->to_version;
        current_version = matched_step->to_version;
    }

    document = std::move(working);
    result.ok = true;
    result.migrated = true;
    return result;
}

SceneDocumentMigrationResult MigrateSceneDocumentToCurrentVersion(
        Json& document,
        const std::string& source_path) {
    return MigrateSceneDocumentWithSteps(
            document,
            source_path,
            kSceneDocumentMinSupportedVersion,
            kSceneDocumentCurrentVersion,
            GetSceneDocumentMigrationSteps());
}

} // namespace gobot
