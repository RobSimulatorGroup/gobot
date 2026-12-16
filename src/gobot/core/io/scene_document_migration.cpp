/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "gobot/core/io/scene_document_migration.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
#include <utility>

#include <fmt/format.h>

#include "gobot/core/object.hpp"
#include "gobot/core/string_utils.hpp"
#include "gobot/log.hpp"
#include "rttr/enumeration.h"

namespace gobot {
namespace {

bool IsSceneFormatExtensionPath(const std::string& path) {
    if (path.empty()) {
        return false;
    }
    const std::string ext = ToLower(std::filesystem::path(path).extension().string());
    return ext == ".jscn" || ext == ".jres";
}

bool IsRefWrapperType(const Type& type) {
    if (!type.is_valid()) {
        return false;
    }
    if (type.is_wrapper() && type.get_wrapper_holder_type() == WrapperHolderType::Ref) {
        return true;
    }
    const Type raw_type = type.get_raw_type();
    return raw_type.is_wrapper() && raw_type.get_wrapper_holder_type() == WrapperHolderType::Ref;
}

Type GetRefWrappedRawType(const Type& type) {
    if (!type.is_valid()) {
        return Type::get_by_name("");
    }
    const Type ref_type = (type.is_wrapper() && type.get_wrapper_holder_type() == WrapperHolderType::Ref)
            ? type
            : type.get_raw_type();
    if (!ref_type.is_valid() || !ref_type.is_wrapper() ||
        ref_type.get_wrapper_holder_type() != WrapperHolderType::Ref) {
        return Type::get_by_name("");
    }
    return ref_type.get_wrapped_type().get_raw_type();
}

bool HasDefaultConstructor(const Type& type) {
    if (!type.is_valid()) {
        return false;
    }
    if (type.get_constructor().is_valid()) {
        return true;
    }
    for (const auto& ctor : type.get_constructors()) {
        bool all_default = true;
        for (const auto& param : ctor.get_parameter_infos()) {
            if (!param.has_default_value()) {
                all_default = false;
                break;
            }
        }
        if (all_default) {
            return true;
        }
    }
    return false;
}

Variant DefaultConstructContainerType(const Type& type) {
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

struct SequentialContainerMeta {
    bool valid = false;
    bool fixed_size = false;
    std::size_t expected_size = 0;
    Type element_type = Type::get_by_name("");
};

SequentialContainerMeta InspectSequentialContainerType(const Type& type) {
    SequentialContainerMeta meta;
    if (!type.is_valid() || !type.is_sequential_container()) {
        return meta;
    }
    if (const Variant instance = DefaultConstructContainerType(type); instance.is_valid()) {
        const auto view = instance.create_sequential_view();
        if (view.is_valid()) {
            meta.valid = true;
            meta.fixed_size = !view.is_dynamic();
            meta.expected_size = view.get_size();
            meta.element_type = view.get_value_type();
            return meta;
        }
    }
    const auto args = type.get_template_arguments();
    if (!args.empty()) {
        meta.valid = true;
        meta.element_type = *args.begin();
    }
    return meta;
}

struct AssociativeContainerMeta {
    bool valid = false;
    bool is_key_only = false;
    Type key_type = Type::get_by_name("");
    Type value_type = Type::get_by_name("");
};

AssociativeContainerMeta InspectAssociativeContainerType(const Type& type) {
    AssociativeContainerMeta meta;
    if (!type.is_valid() || !type.is_associative_container()) {
        return meta;
    }
    if (const Variant instance = DefaultConstructContainerType(type); instance.is_valid()) {
        const auto view = instance.create_associative_view();
        if (view.is_valid()) {
            meta.valid = true;
            meta.is_key_only = view.is_key_only_type();
            meta.key_type = view.get_key_type();
            meta.value_type = view.get_value_type();
            return meta;
        }
    }
    std::vector<Type> args;
    for (const Type& arg : type.get_template_arguments()) {
        args.push_back(arg);
    }
    const std::string name = type.get_name().to_string();
    const bool looks_like_map = name.find("map<") != std::string::npos || name.find("map ") != std::string::npos;
    const bool looks_like_set = name.find("set<") != std::string::npos || name.find("set ") != std::string::npos;
    if (looks_like_map && args.size() >= 2) {
        meta.valid = true;
        meta.is_key_only = false;
        meta.key_type = args[0];
        meta.value_type = args[1];
    } else if (looks_like_set && !args.empty()) {
        meta.valid = true;
        meta.is_key_only = true;
        meta.key_type = args[0];
    }
    return meta;
}

template <typename Target, typename Source>
bool IntegerValueInRange(Source value) {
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

bool ValidateCheckedFloatJson(const Type& type, double value) {
    if (!std::isfinite(value)) {
        return false;
    }
    if (type == Type::get<float>()) {
        const double overflow_threshold = std::ldexp(1.0, 128) - std::ldexp(1.0, 103);
        return value > -overflow_threshold && value < overflow_threshold;
    }
    return type == Type::get<double>();
}

bool ValidatePrimitiveJsonValue(const Type& type, const Json& value) {
    if (type == Type::get<bool>()) {
        return value.is_boolean();
    }
    if (type == Type::get<std::string>()) {
        return value.is_string();
    }
    if (type.is_enumeration()) {
        if (!value.is_string()) {
            return false;
        }
        return type.get_enumeration().name_to_value(value.get<std::string>()).is_valid();
    }
    if (type == Type::get<float>() || type == Type::get<double>()) {
        if (!value.is_number()) {
            return false;
        }
        return ValidateCheckedFloatJson(type, value.get<double>());
    }
    if (value.is_number_unsigned()) {
        const auto v = value.get<std::uint64_t>();
        if (type == Type::get<std::uint8_t>()) return IntegerValueInRange<std::uint8_t>(v);
        if (type == Type::get<std::uint16_t>()) return IntegerValueInRange<std::uint16_t>(v);
        if (type == Type::get<std::uint32_t>()) return IntegerValueInRange<std::uint32_t>(v);
        if (type == Type::get<std::uint64_t>()) return true;
        if (type == Type::get<std::int8_t>()) return IntegerValueInRange<std::int8_t>(v);
        if (type == Type::get<std::int16_t>()) return IntegerValueInRange<std::int16_t>(v);
        if (type == Type::get<std::int32_t>()) return IntegerValueInRange<std::int32_t>(v);
        if (type == Type::get<std::int64_t>()) return IntegerValueInRange<std::int64_t>(v);
        return false;
    }
    if (value.is_number_integer()) {
        const auto v = value.get<std::int64_t>();
        if (type == Type::get<std::int8_t>()) return IntegerValueInRange<std::int8_t>(v);
        if (type == Type::get<std::int16_t>()) return IntegerValueInRange<std::int16_t>(v);
        if (type == Type::get<std::int32_t>()) return IntegerValueInRange<std::int32_t>(v);
        if (type == Type::get<std::int64_t>()) return true;
        if (type == Type::get<std::uint8_t>()) return IntegerValueInRange<std::uint8_t>(v);
        if (type == Type::get<std::uint16_t>()) return IntegerValueInRange<std::uint16_t>(v);
        if (type == Type::get<std::uint32_t>()) return IntegerValueInRange<std::uint32_t>(v);
        if (type == Type::get<std::uint64_t>()) return IntegerValueInRange<std::uint64_t>(v);
        return false;
    }
    return false;
}

bool IsMatrixDataTypeName(const Type& type) {
    if (!type.is_valid()) {
        return false;
    }
    const auto name = type.get_name();
    return name == "MatrixDatai" || name == "MatrixDataf" || name == "MatrixDatad";
}

bool TryGetFixedMatrixDimensions(const Type& matrix_type, int* out_fixed_rows, int* out_fixed_cols) {
    if (out_fixed_rows != nullptr) {
        *out_fixed_rows = 0;
    }
    if (out_fixed_cols != nullptr) {
        *out_fixed_cols = 0;
    }
    if (!matrix_type.is_valid()) {
        return false;
    }
    const Property md_prop = matrix_type.get_property("matrix_data");
    if (!md_prop.is_valid() || !IsMatrixDataTypeName(md_prop.get_type().get_raw_type())) {
        return false;
    }
    const Variant default_matrix = DefaultConstructContainerType(matrix_type);
    if (!default_matrix.is_valid()) {
        return false;
    }
    const Variant default_md = md_prop.get_value(default_matrix);
    if (!default_md.is_valid()) {
        return false;
    }
    const Type md_type = default_md.get_type().get_raw_type();
    const Property rows_prop = md_type.get_property("rows");
    const Property cols_prop = md_type.get_property("cols");
    if (!rows_prop.is_valid() || !cols_prop.is_valid()) {
        return false;
    }
    const Variant rows_var = rows_prop.get_value(default_md);
    const Variant cols_var = cols_prop.get_value(default_md);
    if (!rows_var.is_valid() || !cols_var.is_valid()) {
        return false;
    }
    if (out_fixed_rows != nullptr) {
        *out_fixed_rows = rows_var.to_int();
    }
    if (out_fixed_cols != nullptr) {
        *out_fixed_cols = cols_var.to_int();
    }
    return true;
}

bool TryGetFixedMatrixDataArraySize(const Type& transform_type, std::size_t* out_expected_size) {
    if (out_expected_size != nullptr) {
        *out_expected_size = 0;
    }
    if (!transform_type.is_valid()) {
        return false;
    }
    const Property md_prop = transform_type.get_property("matrix_data");
    if (!md_prop.is_valid() || !md_prop.get_type().is_sequential_container()) {
        return false;
    }
    const Variant default_obj = DefaultConstructContainerType(transform_type);
    if (!default_obj.is_valid()) {
        return false;
    }
    const Variant default_md = md_prop.get_value(default_obj);
    if (!default_md.is_valid() || !default_md.is_sequential_container()) {
        return false;
    }
    const auto view = default_md.create_sequential_view();
    if (!view.is_valid() || view.get_size() == 0) {
        return false;
    }
    if (out_expected_size != nullptr) {
        *out_expected_size = view.get_size();
    }
    return true;
}

bool TryMakeAssociativeKeyToken(const Type& key_type, const Json& key_json, std::string* out_token) {
    if (out_token == nullptr || !key_type.is_valid()) {
        return false;
    }
    if (key_type == Type::get<std::string>() || key_type.is_enumeration()) {
        if (!key_json.is_string()) {
            return false;
        }
        *out_token = key_json.get<std::string>();
        return true;
    }
    if (key_type == Type::get<bool>()) {
        if (!key_json.is_boolean()) {
            return false;
        }
        *out_token = key_json.get<bool>() ? "1" : "0";
        return true;
    }
    if (key_type.is_arithmetic() &&
        key_type != Type::get<float>() &&
        key_type != Type::get<double>()) {
        if (key_json.is_number_unsigned()) {
            *out_token = std::to_string(key_json.get<std::uint64_t>());
            return true;
        }
        if (key_json.is_number_integer()) {
            *out_token = std::to_string(key_json.get<std::int64_t>());
            return true;
        }
    }
    return false;
}

bool AreResourceTypesPotentiallyCompatible(const Type& lhs, const Type& rhs) {
    if (!lhs.is_valid() || !rhs.is_valid()) {
        return false;
    }
    return lhs == rhs || lhs.is_derived_from(rhs) || rhs.is_derived_from(lhs);
}

bool IsResourceClassType(const Type& type) {
    if (!type.is_valid()) {
        return false;
    }
    const Type resource_base = Type::get_by_name("Resource");
    if (!resource_base.is_valid()) {
        return true;
    }
    return type == resource_base || type.is_derived_from(resource_base);
}

bool IsNodeClassType(const Type& type) {
    if (!type.is_valid()) {
        return false;
    }
    const Type node_base = Type::get_by_name("Node");
    if (!node_base.is_valid()) {
        return true;
    }
    return type == node_base || type.is_derived_from(node_base);
}

bool IsPackedSceneClassType(const Type& type) {
    if (!type.is_valid()) {
        return false;
    }
    const Type packed_scene_type = Type::get_by_name("PackedScene");
    if (!packed_scene_type.is_valid()) {
        return type.get_name() == "PackedScene";
    }
    return type == packed_scene_type || type.is_derived_from(packed_scene_type);
}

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

bool ReadSceneDocumentParentIndex(const Json& value, std::size_t node_count, int& out_parent) {
    if (value.is_null()) {
        out_parent = -1;
        return true;
    }
    if (value.is_number_unsigned()) {
        const auto raw = value.get<std::uint64_t>();
        if (raw >= static_cast<std::uint64_t>(node_count) ||
            raw > static_cast<std::uint64_t>(std::numeric_limits<int>::max())) {
            return false;
        }
        out_parent = static_cast<int>(raw);
        return true;
    }
    if (value.is_number_integer()) {
        const auto raw = value.get<std::int64_t>();
        if (raw == -1) {
            out_parent = -1;
            return true;
        }
        if (raw < 0 ||
            static_cast<std::uint64_t>(raw) >= static_cast<std::uint64_t>(node_count) ||
            raw > static_cast<std::int64_t>(std::numeric_limits<int>::max())) {
            return false;
        }
        out_parent = static_cast<int>(raw);
        return true;
    }
    return false;
}

bool ValidateSceneDocumentNodeHierarchy(const std::vector<int>& parents) {
    const std::size_t count = parents.size();
    if (count == 0) {
        return false;
    }
    std::vector<std::size_t> visited_from(count, count);
    std::size_t roots = 0;
    for (std::size_t start = 0; start < count; ++start) {
        const int start_parent = parents[start];
        if (start_parent < -1 ||
            (start_parent >= 0 && static_cast<std::size_t>(start_parent) >= count)) {
            return false;
        }
        if (start_parent == -1) {
            ++roots;
        }
        std::size_t current = start;
        while (visited_from[current] == count) {
            visited_from[current] = start;
            const int parent = parents[current];
            if (parent == -1) {
                break;
            }
            if (parent < 0 || static_cast<std::size_t>(parent) >= count) {
                return false;
            }
            current = static_cast<std::size_t>(parent);
            if (visited_from[current] == start) {
                return false;
            }
        }
    }
    return roots == 1;
}

bool IsValidSceneDocumentLocalAttachmentParentSubpath(std::string_view raw_subpath) {
    if (raw_subpath.empty()) {
        return false;
    }
    if (raw_subpath.front() == '/' || raw_subpath.back() == '/' ||
        raw_subpath.find(':') != std::string_view::npos) {
        return false;
    }
    if (raw_subpath == ".") {
        return true;
    }

    std::size_t segment_count = 0;
    std::size_t start = 0;
    while (start <= raw_subpath.size()) {
        const std::size_t slash = raw_subpath.find('/', start);
        const std::size_t end = (slash == std::string_view::npos) ? raw_subpath.size() : slash;
        const std::string_view segment = raw_subpath.substr(start, end - start);
        if (segment.empty() || segment == "." || segment == "..") {
            return false;
        }
        ++segment_count;
        if (slash == std::string_view::npos) {
            break;
        }
        start = slash + 1;
    }
    return segment_count > 0;
}

bool IsValidSceneDocumentOverrideTargetPath(std::string_view raw_target) {
    if (raw_target.empty() || raw_target.front() == '/') {
        return false;
    }
    std::string raw_path(raw_target);
    const std::size_t subpath_pos = raw_path.find(':');
    if (subpath_pos != std::string::npos) {
        std::vector<std::string> subpath_list =
                Split(raw_path, ":", StringSplitBehavior::SkipEmptyParts);
        if (subpath_pos > 0) {
            if (subpath_list.empty()) {
                return false;
            }
            raw_path = subpath_list.front();
            subpath_list.erase(subpath_list.begin());
        } else {
            raw_path.clear();
        }
        if (!subpath_list.empty()) {
            return false;
        }
    }
    if (raw_path.empty()) {
        return false;
    }
    std::vector<std::string> names = Split(raw_path, "/", StringSplitBehavior::SkipEmptyParts);
    if (names.empty()) {
        return false;
    }
    for (int i = 0; i < static_cast<int>(names.size()); ++i) {
        if (names.size() == 1) {
            break;
        }
        if (names[static_cast<std::size_t>(i)] == ".") {
            names.erase(names.begin() + i);
            --i;
        } else if (i > 0 &&
                   names[static_cast<std::size_t>(i)] == ".." &&
                   names[static_cast<std::size_t>(i - 1)] != "." &&
                   names[static_cast<std::size_t>(i - 1)] != "..") {
            names.erase(names.begin() + (i - 1), names.begin() + (i + 1));
            i -= 2;
            if (names.empty()) {
                names.emplace_back(".");
                break;
            }
        }
    }
    if (names.empty()) {
        return false;
    }
    if (names.size() == 1 && names[0] == ".") {
        return true;
    }
    for (const std::string& segment : names) {
        if (segment.empty() || segment == "." || segment == "..") {
            return false;
        }
    }
    return true;
}

bool IsSceneDocumentResourceTypeCompatible(
        const std::string& actual_type_name,
        const std::string& expected_type_name) {
    if (actual_type_name.empty() || expected_type_name.empty()) {
        return false;
    }
    const Type actual_type = Type::get_by_name(actual_type_name);
    const Type expected_type = Type::get_by_name(expected_type_name);
    if (!actual_type.is_valid() || !expected_type.is_valid()) {
        return false;
    }
    return actual_type == expected_type || actual_type.is_derived_from(expected_type);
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

bool ValidateMigratedSceneDocument(
        const Json& document,
        const std::string& owner_local_path,
        SceneDocumentValidatedSummary* out_summary,
        std::string* out_error) {
    if (out_summary != nullptr) {
        *out_summary = SceneDocumentValidatedSummary{};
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

    SceneDocumentValidatedSummary summary;
    std::string header_error;
    if (!ValidateSceneDocumentHeader(
                document,
                owner_local_path,
                kSceneDocumentMinSupportedVersion,
                kSceneDocumentCurrentVersion,
                &summary.kind,
                &summary.source_version,
                &header_error)) {
        return set_error(std::move(header_error));
    }

    const auto type_it = document.find("__TYPE__");
    if (type_it == document.end() || !type_it->is_string()) {
        return set_error(fmt::format(
                "The json in '{}' must contain string __TYPE__.", owner_local_path));
    }
    const std::string main_type_name = type_it->get<std::string>();

    std::string ext_error;
    if (!ParseSceneDocumentExternalResources(
                document, owner_local_path, &summary.ext_resources, &ext_error)) {
        return set_error(std::move(ext_error));
    }

    std::string sub_error;
    if (!ParseSceneDocumentSubResources(
                document, owner_local_path, &summary.sub_resources, &sub_error)) {
        return set_error(std::move(sub_error));
    }

    std::unordered_map<std::string, const SceneDocumentExternalResourceEntry*> ext_by_id;
    ext_by_id.reserve(summary.ext_resources.size());
    for (const auto& entry : summary.ext_resources) {
        ext_by_id.emplace(entry.id, &entry);
    }

    auto add_ext_requirement = [&](const std::string& ext_id,
                                   const std::string& required_type_name,
                                   const std::string& context_label) -> bool {
        if (required_type_name.empty()) {
            return true;
        }
        const auto ext_it = ext_by_id.find(ext_id);
        if (ext_it == ext_by_id.end()) {
            return set_error(fmt::format(
                    "Cannot find ext-resource of id '{}' on {} in '{}'.",
                    ext_id,
                    context_label,
                    owner_local_path));
        }
        const Type required_type = Type::get_by_name(required_type_name);
        if (!IsSceneFormatExtensionPath(ext_it->second->resolved_path)) {
            const Type declared_type = Type::get_by_name(ext_it->second->type);
            if (declared_type.is_valid() && required_type.is_valid() &&
                !AreResourceTypesPotentiallyCompatible(declared_type, required_type)) {
                return set_error(fmt::format(
                        "External resource '{}' of declared type '{}' is incompatible with required type '{}' on {} in '{}'.",
                        ext_id,
                        ext_it->second->type,
                        required_type_name,
                        context_label,
                        owner_local_path));
            }
        }
        auto& required_list = summary.ext_required_types[ext_id];
        for (const std::string& existing_name : required_list) {
            if (existing_name == required_type_name) {
                return true;
            }
            const Type existing_type = Type::get_by_name(existing_name);
            if (existing_type.is_valid() && required_type.is_valid() &&
                !AreResourceTypesPotentiallyCompatible(existing_type, required_type)) {
                return set_error(fmt::format(
                        "External resource '{}' is referenced with incompatible types '{}' and '{}' on {} in '{}'.",
                        ext_id,
                        existing_name,
                        required_type_name,
                        context_label,
                        owner_local_path));
            }
        }
        required_list.push_back(required_type_name);
        return true;
    };

    constexpr int kMaxValidationDepth = 16;
    auto validate_typed_value = [&](const Type& raw_expected_type,
                                    const Json& json_value,
                                    const std::unordered_map<std::string, std::string>& allowed_sub_types,
                                    bool allow_null_non_seq,
                                    bool allow_null_associative,
                                    const std::string& prop_context,
                                    int depth,
                                    auto&& self_ref) -> bool {
        if (!raw_expected_type.is_valid()) {
            return true;
        }
        if (depth > kMaxValidationDepth) {
            return set_error(fmt::format(
                    "Nested value depth limit exceeded for {} in '{}'.",
                    prop_context,
                    owner_local_path));
        }

        if (IsRefWrapperType(raw_expected_type)) {
            if (json_value.is_null()) {
                return true;
            }
            bool is_external = false;
            std::string ref_id;
            if (!ParseSceneDocumentResourceReference(json_value, &is_external, &ref_id)) {
                return set_error(fmt::format(
                        "Malformed resource reference for {} in '{}'.",
                        prop_context,
                        owner_local_path));
            }
            const Type expected_res_type = GetRefWrappedRawType(raw_expected_type);
            const std::string expected_res_type_name =
                    expected_res_type.is_valid() ? expected_res_type.get_name().to_string() : std::string("Resource");
            if (is_external) {
                if (!ext_by_id.contains(ref_id)) {
                    return set_error(fmt::format(
                            "Cannot find ext-resource of id '{}' for {} in '{}'.",
                            ref_id,
                            prop_context,
                            owner_local_path));
                }
                return add_ext_requirement(ref_id, expected_res_type_name, prop_context);
            }
            const auto sub_it = allowed_sub_types.find(ref_id);
            if (sub_it == allowed_sub_types.end()) {
                return set_error(fmt::format(
                        "Cannot find sub-resource of id '{}' for {} in '{}'.",
                        ref_id,
                        prop_context,
                        owner_local_path));
            }
            if (expected_res_type.is_valid() &&
                !IsSceneDocumentResourceTypeCompatible(sub_it->second, expected_res_type_name)) {
                return set_error(fmt::format(
                        "Sub-resource '{}' of type '{}' is incompatible with expected type '{}' for {} in '{}'.",
                        ref_id,
                        sub_it->second,
                        expected_res_type_name,
                        prop_context,
                        owner_local_path));
            }
            return true;
        }

        const Type expected_type =
                raw_expected_type.is_wrapper() ? raw_expected_type.get_wrapped_type() : raw_expected_type;
        if (!expected_type.is_valid()) {
            return true;
        }

        if (expected_type.is_sequential_container()) {
            if (!json_value.is_array()) {
                return set_error(fmt::format(
                        "Expected JSON array for sequential container {} in '{}'.",
                        prop_context,
                        owner_local_path));
            }
            const SequentialContainerMeta seq = InspectSequentialContainerType(expected_type);
            if (seq.valid) {
                if (seq.fixed_size && json_value.size() != seq.expected_size) {
                    return set_error(fmt::format(
                            "Expected fixed-size array of length {} (got {}) for {} in '{}'.",
                            seq.expected_size,
                            json_value.size(),
                            prop_context,
                            owner_local_path));
                }
                if (seq.element_type.is_valid()) {
                    for (const Json& item : json_value) {
                        if (!self_ref(seq.element_type,
                                      item,
                                      allowed_sub_types,
                                      false,
                                      false,
                                      prop_context,
                                      depth + 1,
                                      self_ref)) {
                            return false;
                        }
                    }
                }
            }
            return true;
        }

        if (expected_type.is_associative_container()) {
            if (json_value.is_null()) {
                if (allow_null_non_seq || allow_null_associative) {
                    return true;
                }
                return set_error(fmt::format(
                        "Unexpected null value for associative container {} in '{}'.",
                        prop_context,
                        owner_local_path));
            }
            if (!json_value.is_array()) {
                return set_error(fmt::format(
                        "Expected JSON array for associative container {} in '{}'.",
                        prop_context,
                        owner_local_path));
            }
            const AssociativeContainerMeta assoc = InspectAssociativeContainerType(expected_type);
            if (assoc.valid) {
                const bool unique_keys =
                        expected_type.get_name().to_string().find("multi") == std::string::npos;
                std::unordered_set<std::string> seen_key_tokens;
                const Json null_json = nullptr;
                for (const Json& entry : json_value) {
                    if (assoc.is_key_only) {
                        if (!self_ref(assoc.key_type,
                                      entry,
                                      allowed_sub_types,
                                      false,
                                      false,
                                      prop_context,
                                      depth + 1,
                                      self_ref)) {
                            return false;
                        }
                        if (unique_keys) {
                            std::string token;
                            if (TryMakeAssociativeKeyToken(assoc.key_type, entry, &token) &&
                                !seen_key_tokens.insert(std::move(token)).second) {
                                return set_error(fmt::format(
                                        "Duplicate key in associative container {} in '{}'.",
                                        prop_context,
                                        owner_local_path));
                            }
                        }
                    } else {
                        if (!entry.is_object()) {
                            return set_error(fmt::format(
                                    "Expected object entry in associative container {} in '{}'.",
                                    prop_context,
                                    owner_local_path));
                        }
                        const auto key_it = entry.find("key");
                        const auto val_it = entry.find("value");
                        const Json& key_json = key_it == entry.end() ? null_json : *key_it;
                        if (!self_ref(assoc.key_type,
                                      key_json,
                                      allowed_sub_types,
                                      false,
                                      false,
                                      prop_context,
                                      depth + 1,
                                      self_ref)) {
                            return false;
                        }
                        if (unique_keys) {
                            std::string token;
                            if (TryMakeAssociativeKeyToken(assoc.key_type, key_json, &token) &&
                                !seen_key_tokens.insert(std::move(token)).second) {
                                return set_error(fmt::format(
                                        "Duplicate key in associative container {} in '{}'.",
                                        prop_context,
                                        owner_local_path));
                            }
                        }
                        if (!self_ref(assoc.value_type,
                                      val_it == entry.end() ? null_json : *val_it,
                                      allowed_sub_types,
                                      false,
                                      false,
                                      prop_context,
                                      depth + 1,
                                      self_ref)) {
                            return false;
                        }
                    }
                }
            }
            return true;
        }

        if (json_value.is_null()) {
            if (allow_null_non_seq) {
                return true;
            }
            return set_error(fmt::format(
                    "Unexpected null value for {} in '{}'.",
                    prop_context,
                    owner_local_path));
        }

        if (expected_type.is_enumeration() ||
            expected_type.is_arithmetic() ||
            expected_type == Type::get<std::string>()) {
            if (!ValidatePrimitiveJsonValue(expected_type, json_value)) {
                return set_error(fmt::format(
                        "Invalid value for {} (expected '{}') in '{}'.",
                        prop_context,
                        expected_type.get_name().to_string(),
                        owner_local_path));
            }
            return true;
        }

        if (!json_value.is_object()) {
            return set_error(fmt::format(
                    "Expected JSON object for {} (type '{}') in '{}'.",
                    prop_context,
                    expected_type.get_name().to_string(),
                    owner_local_path));
        }

        const Type raw_type = expected_type.get_raw_type();
        if (IsMatrixDataTypeName(raw_type)) {
            if (json_value.size() != 3 ||
                !json_value.contains("rows") ||
                !json_value.contains("cols") ||
                !json_value.contains("storage")) {
                return set_error(fmt::format(
                        "Invalid MatrixData payload for {} in '{}': must contain exactly rows, cols, and storage.",
                        prop_context,
                        owner_local_path));
            }
            const Json& rows_json = json_value["rows"];
            const Json& cols_json = json_value["cols"];
            const Json& storage_json = json_value["storage"];
            if (!ValidatePrimitiveJsonValue(Type::get<std::int32_t>(), rows_json) ||
                !ValidatePrimitiveJsonValue(Type::get<std::int32_t>(), cols_json) ||
                !storage_json.is_array()) {
                return set_error(fmt::format(
                        "Invalid MatrixData field types for {} in '{}'.",
                        prop_context,
                        owner_local_path));
            }
            const std::int32_t rows = rows_json.get<std::int32_t>();
            const std::int32_t cols = cols_json.get<std::int32_t>();
            if (rows < 0 || cols < 0) {
                return set_error(fmt::format(
                        "Negative MatrixData dimensions ({}x{}) for {} in '{}'.",
                        rows,
                        cols,
                        prop_context,
                        owner_local_path));
            }
            const std::size_t r = static_cast<std::size_t>(rows);
            const std::size_t c = static_cast<std::size_t>(cols);
            const bool valid_dims = (r == 0 || c == 0)
                    ? storage_json.empty()
                    : (storage_json.size() % c == 0 && storage_json.size() / c == r);
            if (!valid_dims) {
                return set_error(fmt::format(
                        "MatrixData storage size {} does not match {}x{} for {} in '{}'.",
                        storage_json.size(),
                        rows,
                        cols,
                        prop_context,
                        owner_local_path));
            }
            const Type scalar_type = raw_type.get_name() == "MatrixDatai"
                    ? Type::get<int>()
                    : (raw_type.get_name() == "MatrixDataf" ? Type::get<float>() : Type::get<double>());
            for (const Json& elem : storage_json) {
                if (!ValidatePrimitiveJsonValue(scalar_type, elem)) {
                    return set_error(fmt::format(
                            "Invalid MatrixData element for {} in '{}'.",
                            prop_context,
                            owner_local_path));
                }
            }
            return true;
        }

        USING_ENUM_BITWISE_OPERATORS;
        for (const Property& child_prop : raw_type.get_properties()) {
            if (child_prop.is_readonly()) {
                continue;
            }
            PropertyInfo child_info;
            if (const Variant meta = child_prop.get_metadata(PROPERTY_INFO_KEY); meta.is_valid()) {
                child_info = meta.get_value<PropertyInfo>();
            }
            if (!static_cast<bool>(child_info.usage & PropertyUsageFlags::Storage)) {
                continue;
            }
            const std::string child_name = child_prop.get_name().to_string();
            const auto child_it = json_value.find(child_name);
            if (child_it == json_value.end()) {
                if (child_name == "matrix_data") {
                    return set_error(fmt::format(
                            "Missing required 'matrix_data' field for {} in '{}'.",
                            prop_context,
                            owner_local_path));
                }
                continue;
            }
            if (!self_ref(child_prop.get_type(),
                          *child_it,
                          allowed_sub_types,
                          false,
                          true,
                          prop_context + "." + child_name,
                          depth + 1,
                          self_ref)) {
                return false;
            }
            if (child_name == "matrix_data" && child_it->is_object()) {
                int fixed_rows = 0;
                int fixed_cols = 0;
                if (TryGetFixedMatrixDimensions(raw_type, &fixed_rows, &fixed_cols)) {
                    const int actual_rows = (*child_it)["rows"].get<int>();
                    const int actual_cols = (*child_it)["cols"].get<int>();
                    if ((fixed_rows > 0 && actual_rows != fixed_rows) ||
                        (fixed_cols > 0 && actual_cols != fixed_cols)) {
                        return set_error(fmt::format(
                                "MatrixData dimensions ({}x{}) do not match fixed dimensions ({}x{}) for {} in '{}'.",
                                actual_rows,
                                actual_cols,
                                fixed_rows,
                                fixed_cols,
                                prop_context,
                                owner_local_path));
                    }
                }
            } else if (child_name == "matrix_data" && child_it->is_array()) {
                std::size_t expected_size = 0;
                if (TryGetFixedMatrixDataArraySize(raw_type, &expected_size) &&
                    child_it->size() != expected_size) {
                    return set_error(fmt::format(
                            "MatrixData array length {} does not match expected length {} for {} in '{}'.",
                            child_it->size(),
                            expected_size,
                            prop_context,
                            owner_local_path));
                }
            }
        }
        return true;
    };

    auto validate_object_properties = [&](const Type& owner_type,
                                          const Json& props_json,
                                          const std::unordered_map<std::string, std::string>& allowed_sub_types,
                                          bool skip_resource_path,
                                          bool skip_dunder_keys,
                                          bool allow_null_non_seq,
                                          const std::string& context_label) -> bool {
        if (!owner_type.is_valid() || !props_json.is_object()) {
            return true;
        }
        for (const auto& [prop_name, prop_val] : props_json.items()) {
            if ((skip_resource_path && prop_name == "resource_path") ||
                (skip_dunder_keys && prop_name.starts_with("__"))) {
                continue;
            }
            const Property prop = owner_type.get_property(prop_name);
            if (!prop.is_valid()) {
                continue;
            }
            if (prop.is_readonly()) {
                return set_error(fmt::format(
                        "Read-only property '{}' cannot be set on {} in '{}'.",
                        prop_name,
                        context_label,
                        owner_local_path));
            }
            if (!validate_typed_value(
                        prop.get_type(),
                        prop_val,
                        allowed_sub_types,
                        allow_null_non_seq,
                        allow_null_non_seq,
                        fmt::format("property '{}' on {}", prop_name, context_label),
                        0,
                        validate_typed_value)) {
                return false;
            }
        }
        return true;
    };

    std::unordered_map<std::string, std::string> defined_sub_types;
    defined_sub_types.reserve(summary.sub_resources.size());
    if (const auto sub_it = document.find("__SUB_RESOURCES__");
        sub_it != document.end() && sub_it->is_array()) {
        for (const auto& sub_res : *sub_it) {
            if (!sub_res.is_object()) {
                continue;
            }
            const std::string sub_type_name = sub_res["__TYPE__"].get<std::string>();
            const std::string sub_id = sub_res["__ID__"].get<std::string>();
            const Type sub_type = Type::get_by_name(sub_type_name);
            if (!sub_type.is_valid()) {
                return set_error(fmt::format(
                        "Unknown sub-resource type '{}' for '{}' in '{}'.",
                        sub_type_name,
                        sub_id,
                        owner_local_path));
            }
            if (!IsResourceClassType(sub_type) || !HasDefaultConstructor(sub_type)) {
                return set_error(fmt::format(
                        "Sub-resource '{}' type '{}' is not a constructible Resource in '{}'.",
                        sub_id,
                        sub_type_name,
                        owner_local_path));
            }
            if (IsPackedSceneClassType(sub_type)) {
                return set_error(fmt::format(
                        "Sub-resource '{}' of type '{}' is not supported in '{}'; PackedScene must be stored as an external scene document.",
                        sub_id,
                        sub_type_name,
                        owner_local_path));
            }
            if (!validate_object_properties(
                        sub_type,
                        sub_res,
                        defined_sub_types,
                        true,
                        true,
                        false,
                        fmt::format("sub-resource '{}' ({})", sub_id, sub_type_name))) {
                return false;
            }
            defined_sub_types.emplace(sub_id, sub_type_name);
        }
    }

    if (summary.kind == SceneDocumentKind::Resource) {
        if (document.contains("__NODES__")) {
            return set_error(fmt::format(
                    "__NODES__ requires __META_TYPE__: SCENE in '{}'.", owner_local_path));
        }
        const auto res_it = document.find("__RESOURCE__");
        if (res_it == document.end() || !res_it->is_object()) {
            return set_error(fmt::format(
                    "Resource document '{}' must contain object __RESOURCE__.", owner_local_path));
        }
        const Type main_type = Type::get_by_name(main_type_name);
        if (!main_type.is_valid()) {
            return set_error(fmt::format(
                    "Unknown resource type '{}' in '{}'.", main_type_name, owner_local_path));
        }
        if (!IsResourceClassType(main_type) || !HasDefaultConstructor(main_type)) {
            return set_error(fmt::format(
                    "Main resource type '{}' is not a constructible Resource in '{}'.",
                    main_type_name,
                    owner_local_path));
        }
        if (IsPackedSceneClassType(main_type)) {
            return set_error(fmt::format(
                    "Resource document '{}' with __TYPE__ '{}' must use __META_TYPE__: SCENE.",
                    owner_local_path,
                    main_type_name));
        }
        summary.resource_type = main_type_name;
        if (!validate_object_properties(
                    main_type,
                    *res_it,
                    defined_sub_types,
                    true,
                    false,
                    false,
                    fmt::format("resource '{}'", main_type_name))) {
            return false;
        }
        if (out_summary != nullptr) {
            *out_summary = std::move(summary);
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

    summary.resource_type = "PackedScene";

    const std::size_t node_count = nodes_it->size();
    std::vector<int> parents(node_count, -1);
    std::vector<bool> is_instance(node_count, false);
    std::vector<bool> has_parent_subpath(node_count, false);
    std::vector<std::string> node_names(node_count);

    for (std::size_t idx = 0; idx < node_count; ++idx) {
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

        const Type node_type = Type::get_by_name(node_type_name);
        if (!node_type.is_valid()) {
            return set_error(fmt::format(
                    "Unknown scene node type '{}' at index {} in '{}'.",
                    node_type_name,
                    idx,
                    owner_local_path));
        }
        if (!IsNodeClassType(node_type) || !HasDefaultConstructor(node_type)) {
            return set_error(fmt::format(
                    "Scene node type '{}' at index {} is not a constructible Node in '{}'.",
                    node_type_name,
                    idx,
                    owner_local_path));
        }

        std::string node_name;
        if (node_json.contains("name")) {
            if (!node_json["name"].is_string()) {
                return set_error(fmt::format(
                        "Scene node at index {} has non-string name in '{}'.", idx, owner_local_path));
            }
            node_name = node_json["name"].get<std::string>();
        }
        node_names[idx] = node_name;

        auto parent_it = node_json.find("parent");
        if (parent_it == node_json.end()) {
            parent_it = node_json.find("__PARENT__");
        }
        if (parent_it != node_json.end()) {
            int parsed_parent = -1;
            if (!ReadSceneDocumentParentIndex(*parent_it, node_count, parsed_parent)) {
                return set_error(fmt::format(
                        "Invalid parent index for scene node '{}' in '{}': {}",
                        node_name,
                        owner_local_path,
                        parent_it->dump()));
            }
            parents[idx] = parsed_parent;
        }

        if (node_json.contains("parent_subpath")) {
            if (!node_json["parent_subpath"].is_string()) {
                return set_error(fmt::format(
                        "Scene node '{}' parent_subpath must be a string in '{}'.",
                        node_name,
                        owner_local_path));
            }
            const std::string raw_subpath = node_json["parent_subpath"].get<std::string>();
            if (!IsValidSceneDocumentLocalAttachmentParentSubpath(raw_subpath)) {
                return set_error(fmt::format(
                        "Invalid parent_subpath '{}' for scene node '{}' in '{}'.",
                        raw_subpath,
                        node_name,
                        owner_local_path));
            }
            has_parent_subpath[idx] = true;
        }

        const auto instance_it = node_json.find("instance");
        if (instance_it != node_json.end()) {
            is_instance[idx] = true;
            bool is_external = false;
            std::string ref_id;
            if (!ParseSceneDocumentResourceReference(*instance_it, &is_external, &ref_id)) {
                return set_error(fmt::format(
                        "Malformed scene instance reference for node '{}' in '{}'.",
                        node_name,
                        owner_local_path));
            }
            if (!is_external) {
                return set_error(fmt::format(
                        "Scene instance reference for node '{}' in '{}' must use ExtResource(...); embedded SubResource PackedScene instances are not supported.",
                        node_name,
                        owner_local_path));
            }
            if (!ext_by_id.contains(ref_id)) {
                return set_error(fmt::format(
                        "Cannot find ext-resource of id '{}' for scene instance node '{}' in '{}'.",
                        ref_id,
                        node_name,
                        owner_local_path));
            }
            summary.instance_ext_ids.insert(ref_id);
            if (!add_ext_requirement(
                        ref_id,
                        "PackedScene",
                        fmt::format("scene instance node '{}'", node_name))) {
                return false;
            }
            if (node_json.contains("properties")) {
                return set_error(fmt::format(
                        "Scene instance node '{}' in '{}' must use 'overrides' instead of 'properties'.",
                        node_name,
                        owner_local_path));
            }
        } else if (const auto props_it = node_json.find("properties"); props_it != node_json.end()) {
            if (!props_it->is_object()) {
                return set_error(fmt::format(
                        "Scene node '{}' properties must be an object in '{}'.",
                        node_name,
                        owner_local_path));
            }
            if (!validate_object_properties(
                        node_type,
                        *props_it,
                        defined_sub_types,
                        false,
                        false,
                        true,
                        fmt::format("scene node '{}' ({})", node_name, node_type_name))) {
                return false;
            }
        }

        if (const auto override_types_it = node_json.find("override_types");
            override_types_it != node_json.end()) {
            if (!override_types_it->is_object()) {
                return set_error(fmt::format(
                        "Scene node '{}' override_types must be an object in '{}'.",
                        node_name,
                        owner_local_path));
            }
            for (const auto& [raw_target, target_types_json] : override_types_it->items()) {
                if (!target_types_json.is_object()) {
                    return set_error(fmt::format(
                            "Override type entry for target '{}' on scene node '{}' must be an object in '{}'.",
                            raw_target,
                            node_name,
                            owner_local_path));
                }
                if (!IsValidSceneDocumentOverrideTargetPath(raw_target)) {
                    return set_error(fmt::format(
                            "Invalid override_types target path '{}' on scene node '{}' in '{}'.",
                            raw_target,
                            node_name,
                            owner_local_path));
                }
                for (const auto& [prop_name, type_tag_json] : target_types_json.items()) {
                    if (!type_tag_json.is_string()) {
                        return set_error(fmt::format(
                                "Override type tag for '{}.{}' on scene node '{}' must be a string in '{}'.",
                                raw_target,
                                prop_name,
                                node_name,
                                owner_local_path));
                    }
                }
            }
        }

        if (const auto overrides_it = node_json.find("overrides"); overrides_it != node_json.end()) {
            if (!overrides_it->is_object()) {
                return set_error(fmt::format(
                        "Scene node '{}' overrides must be an object in '{}'.",
                        node_name,
                        owner_local_path));
            }
            if (is_instance[idx]) {
                for (const auto& [raw_target, target_props_json] : overrides_it->items()) {
                    if (!target_props_json.is_object()) {
                        return set_error(fmt::format(
                                "Override entry for target '{}' on scene instance '{}' must be an object in '{}'.",
                                raw_target,
                                node_name,
                                owner_local_path));
                    }
                    if (!IsValidSceneDocumentOverrideTargetPath(raw_target)) {
                        return set_error(fmt::format(
                                "Invalid override target path '{}' on scene instance '{}' in '{}'.",
                                raw_target,
                                node_name,
                                owner_local_path));
                    }
                }
            }
        }
    }

    if (!ValidateSceneDocumentNodeHierarchy(parents)) {
        return set_error(fmt::format(
                "Scene '{}' must contain a single rooted tree without cycles.", owner_local_path));
    }

    for (std::size_t idx = 0; idx < node_count; ++idx) {
        if (parents[idx] == -1) {
            if (has_parent_subpath[idx]) {
                return set_error(fmt::format(
                        "Root scene node '{}' in '{}' must not specify 'parent_subpath'.",
                        node_names[idx],
                        owner_local_path));
            }
            continue;
        }
        const std::size_t parent_idx = static_cast<std::size_t>(parents[idx]);
        const bool parent_is_instance = is_instance[parent_idx];
        if (has_parent_subpath[idx] && !parent_is_instance) {
            return set_error(fmt::format(
                    "Scene node '{}' in '{}' specifies 'parent_subpath' under non-instance parent '{}'.",
                    node_names[idx],
                    owner_local_path,
                    node_names[parent_idx]));
        }
        if (parent_is_instance && !has_parent_subpath[idx]) {
            return set_error(fmt::format(
                    "Scene node '{}' in '{}' parented under scene instance '{}' must specify 'parent_subpath'.",
                    node_names[idx],
                    owner_local_path,
                    node_names[parent_idx]));
        }
    }

    if (out_summary != nullptr) {
        *out_summary = std::move(summary);
    }
    return true;
}

bool ValidateSceneDocument(
        Json& document,
        const std::string& owner_local_path,
        SceneDocumentValidatedSummary* out_summary,
        std::string* out_error,
        bool run_migration) {
    if (out_summary != nullptr) {
        *out_summary = SceneDocumentValidatedSummary{};
    }
    if (out_error != nullptr) {
        out_error->clear();
    }

    int source_version = 0;
    bool migrated = false;
    if (run_migration) {
        const SceneDocumentMigrationResult migration =
                MigrateSceneDocumentToCurrentVersion(document, owner_local_path);
        if (!migration.ok) {
            if (out_error != nullptr) {
                *out_error = migration.error;
            }
            return false;
        }
        source_version = migration.source_version;
        migrated = migration.migrated;
    }

    SceneDocumentValidatedSummary summary;
    if (!ValidateMigratedSceneDocument(document, owner_local_path, &summary, out_error)) {
        return false;
    }
    if (run_migration) {
        summary.source_version = source_version;
        summary.migrated = migrated;
    }
    if (out_summary != nullptr) {
        *out_summary = std::move(summary);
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
