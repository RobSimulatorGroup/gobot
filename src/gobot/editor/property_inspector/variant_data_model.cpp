/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * This file is created by Qiqi Wu, 23-3-31
 * SPDX-License-Identifier: Apache-2.0
 */

#include "gobot/editor/property_inspector/variant_data_model.hpp"

#include <cmath>
#include <utility>

#include <fmt/format.h>

#include "gobot/core/color.hpp"
#include "gobot/core/io/resource.hpp"
#include "gobot/core/math/geometry.hpp"
#include "gobot/core/math/matrix.hpp"
#include "gobot/core/ref_counted.hpp"
#include "gobot/editor/editor.hpp"
#include "gobot/main/engine_context.hpp"
#include "gobot/log.hpp"
#include "gobot/scene/node_3d.hpp"
#include "gobot/scene/scene_command.hpp"

namespace gobot {
namespace {

bool VariantValuesEqual(const Variant& left, const Variant& right) {
    if (!left.is_valid() || !right.is_valid()) {
        return left.is_valid() == right.is_valid();
    }

    Variant converted_right = right;
    if (left.get_type() != converted_right.get_type() && !converted_right.convert(left.get_type())) {
        return false;
    }

    return left == converted_right;
}

bool PropertyValuesEquivalent(const Variant& left, const Variant& right) {
    if (!left.is_valid() || !right.is_valid()) {
        return left.is_valid() == right.is_valid();
    }

    Variant converted_right = right;
    if (left.get_type() != converted_right.get_type() && !converted_right.convert(left.get_type())) {
        return false;
    }

    const Type type = left.get_type();
    if (type == Type::get<double>()) {
        return std::abs(left.get_value<double>() - converted_right.get_value<double>()) <= 1.0e-6;
    }
    if (type == Type::get<float>()) {
        return std::abs(left.get_value<float>() - converted_right.get_value<float>()) <= 1.0e-5f;
    }
    if (type == Type::get<Vector2>()) {
        return left.get_value<Vector2>().isApprox(converted_right.get_value<Vector2>(), 1.0e-5);
    }
    if (type == Type::get<Vector3>()) {
        return left.get_value<Vector3>().isApprox(converted_right.get_value<Vector3>(), 1.0e-5);
    }
    if (type == Type::get<Vector4>()) {
        return left.get_value<Vector4>().isApprox(converted_right.get_value<Vector4>(), 1.0e-5);
    }
    if (type == Type::get<Vector2f>()) {
        return left.get_value<Vector2f>().isApprox(converted_right.get_value<Vector2f>(), 1.0e-5f);
    }
    if (type == Type::get<Vector3f>()) {
        return left.get_value<Vector3f>().isApprox(converted_right.get_value<Vector3f>(), 1.0e-5f);
    }
    if (type == Type::get<Vector4f>()) {
        return left.get_value<Vector4f>().isApprox(converted_right.get_value<Vector4f>(), 1.0e-5f);
    }
    if (type == Type::get<Color>()) {
        const Color a = left.get_value<Color>();
        const Color b = converted_right.get_value<Color>();
        return std::abs(a.red() - b.red()) <= 1.0e-5f &&
               std::abs(a.green() - b.green()) <= 1.0e-5f &&
               std::abs(a.blue() - b.blue()) <= 1.0e-5f &&
               std::abs(a.alpha() - b.alpha()) <= 1.0e-5f;
    }
    if (type == Type::get<Quaternion>()) {
        const Quaternion a = left.get_value<Quaternion>().normalized();
        const Quaternion b = converted_right.get_value<Quaternion>().normalized();
        return std::abs(a.dot(b)) >= 1.0 - 1.0e-6;
    }
    if (type.get_wrapper_holder_type() == WrapperHolderType::Ref && left.can_convert<Ref<Resource>>()) {
        const Ref<Resource> a = left.convert<Ref<Resource>>();
        const Ref<Resource> b = converted_right.convert<Ref<Resource>>();
        return a.Get() == b.Get();
    }

    return left == converted_right;
}

std::string TruncatePreview(std::string text, std::size_t max_chars) {
    if (max_chars >= 4 && text.size() > max_chars) {
        text.resize(max_chars - 3);
        text += "...";
    }
    return text;
}

} // namespace

PropertyDataModel::PropertyDataModel(VariantCache& variant,
                                     const Property& property,
                                     const std::unordered_map<std::string, Variant>* default_values,
                                     bool force_read_only,
                                     std::string force_read_only_reason,
                                     bool is_runtime_object)
        : VariantDataModel(variant),
          property_(property),
          property_cache_(property_.get_type(),
                          property_.get_name().data(),
                          property_.is_readonly(),
                          property_.get_metadata(PROPERTY_INFO_KEY)),
          default_values_(default_values),
          force_read_only_(force_read_only),
          force_read_only_reason_(std::move(force_read_only_reason)),
          is_runtime_object_(is_runtime_object)
{
}

bool PropertyDataModel::IsRuntimeTarget() const {
    if (is_runtime_object_) {
        return true;
    }

    const Object* object = variant_cache_.object;
    if (object == nullptr) {
        return false;
    }
    Editor* editor = Editor::GetInstanceOrNull();
    return editor != nullptr && editor->IsRuntimeObject(object);
}

const Type& PropertyDataModel::GetValueType() const {
    return property_cache_.property_type;
}

const std::string& PropertyDataModel::GetPropertyName() const {
    return property_cache_.property_name;
}

const std::string& PropertyDataModel::GetPropertyNameStr() const {
    return property_cache_.property_name_str;
}

bool PropertyDataModel::IsRuntimePropertyBlocked(std::string* out_reason) const {
    if (!IsRuntimeTarget()) {
        return false;
    }

    const Object* object = variant_cache_.object;
    if (object == nullptr) {
        return false;
    }

    if (Editor* editor = Editor::GetInstanceOrNull();
        editor != nullptr && editor->IsScenePlaySessionRunning() && !editor->IsRuntimeObject(object)) {
        if (out_reason != nullptr) {
            *out_reason = "Shared asset is read-only during Play Mode to avoid mutating the edited scene.";
        }
        return true;
    }

    if (const auto* resource = Object::PointerCastTo<Resource>(const_cast<Object*>(object));
        resource != nullptr &&
        !resource->CanWriteRuntimeProperty(resource->GetType().get_property(property_cache_.property_name))) {
        if (out_reason != nullptr) {
            *out_reason = "This property is read-only during Play Mode because its setter may modify a shared asset.";
        }
        return true;
    }

    return false;
}

bool PropertyDataModel::IsPropertyReadOnly() const {
    if (property_cache_.property_readonly || force_read_only_) {
        return true;
    }

    if (IsRuntimeTarget()) {
        return IsRuntimePropertyBlocked();
    }

    const Object* object = variant_cache_.object;
    const Node* node = object != nullptr ? Object::PointerCastTo<Node>(object) : nullptr;
    if (node == nullptr) {
        return false;
    }

    Editor* editor = Editor::GetInstanceOrNull();
    const Node* scene_root = editor != nullptr ? editor->GetEditedSceneRoot() : nullptr;
    if (property_cache_.property_name == "name" &&
        Node::IsInheritedSceneInstanceNode(node, scene_root)) {
        return true;
    }

    return !node->CanEditProperty(property_cache_.property_name);
}

const PropertyInfo& PropertyDataModel::GetPropertyInfo() const {
    return property_cache_.property_info;
}

const std::string& PropertyDataModel::GetPropertyToolTipStr() const {
    return property_cache_.tool_tip_str;
}

std::unordered_map<std::string, Variant> PropertyDataModel::CollectDefaultPropertyValues(const Type& type) {
    std::unordered_map<std::string, Variant> defaults;
    if (!type.is_valid()) {
        return defaults;
    }

    Variant proto = type.create();
    if (!proto.is_valid()) {
        return defaults;
    }

    bool is_ref_counted = false;
    RefCounted* rc = proto.convert<RefCounted*>(&is_ref_counted);
    Ref<RefCounted> rc_guard;
    Object* raw_obj = nullptr;
    if (is_ref_counted && rc != nullptr) {
        rc_guard = Ref<RefCounted>(rc);
        raw_obj = rc;
    } else {
        bool is_object = false;
        raw_obj = proto.convert<Object*>(&is_object);
        if (!is_object) {
            raw_obj = nullptr;
        }
    }

    const Instance proto_instance = raw_obj != nullptr ? Instance(raw_obj) : Instance(proto);
    for (const auto& prop : type.get_properties()) {
        if (prop.is_readonly()) {
            continue;
        }
        const std::string prop_name = prop.get_name().to_string();
        if (prop_name == "name" || prop_name == "scene_instance") {
            continue;
        }
        Variant value = prop.get_value(proto_instance);
        if (value.is_valid()) {
            defaults.emplace(prop_name, std::move(value));
        }
    }

    if (raw_obj != nullptr && !rc_guard.IsValid()) {
        Object::Delete(raw_obj);
    }
    return defaults;
}

std::string PropertyDataModel::FormatVariantPreview(const Variant& value, std::size_t max_chars) {
    if (!value.is_valid()) {
        return "<unset>";
    }

    const Type type = value.get_type();
    if (type == Type::get<bool>()) {
        return value.get_value<bool>() ? "true" : "false";
    }
    if (type == Type::get<double>()) {
        return fmt::format("{:.4g}", value.get_value<double>());
    }
    if (type == Type::get<float>()) {
        return fmt::format("{:.4g}", value.get_value<float>());
    }
    if (type == Type::get<std::string>()) {
        return TruncatePreview("\"" + value.get_value<std::string>() + "\"", max_chars);
    }
    if (type == Type::get<Vector2>()) {
        const auto v = value.get_value<Vector2>();
        return fmt::format("({:.3g}, {:.3g})", v.x(), v.y());
    }
    if (type == Type::get<Vector3>()) {
        const auto v = value.get_value<Vector3>();
        return fmt::format("({:.3g}, {:.3g}, {:.3g})", v.x(), v.y(), v.z());
    }
    if (type == Type::get<Vector4>()) {
        const auto v = value.get_value<Vector4>();
        return fmt::format("({:.3g}, {:.3g}, {:.3g}, {:.3g})", v.x(), v.y(), v.z(), v.w());
    }
    if (type == Type::get<Color>()) {
        const auto c = value.get_value<Color>();
        return fmt::format("rgba({:.2f}, {:.2f}, {:.2f}, {:.2f})",
                           c.red(), c.green(), c.blue(), c.alpha());
    }
    if (type.get_wrapper_holder_type() == WrapperHolderType::Ref && value.can_convert<Ref<Resource>>()) {
        const Ref<Resource> res = value.convert<Ref<Resource>>();
        if (!res.IsValid()) {
            return "<empty>";
        }
        std::string label = res->GetType().get_name().to_string();
        if (!res->GetPath().empty()) {
            label += " (" + res->GetPath() + ")";
        } else if (!res->GetUniqueId().empty()) {
            label += " (#" + res->GetUniqueId() + ")";
        }
        return TruncatePreview(std::move(label), max_chars);
    }

    std::string text = value.to_string();
    if (text.empty()) {
        text = "<" + type.get_name().to_string() + ">";
    }
    return TruncatePreview(std::move(text), max_chars);
}

bool PropertyDataModel::TryGetDefaultValue(Variant* out_value) const {
    if (out_value != nullptr) {
        *out_value = Variant();
    }
    if (property_cache_.property_name == "name" || property_cache_.property_name == "scene_instance") {
        return false;
    }
    if (default_values_ != nullptr) {
        const auto it = default_values_->find(property_cache_.property_name);
        if (it == default_values_->end() || !it->second.is_valid()) {
            return false;
        }
        if (out_value != nullptr) {
            *out_value = it->second;
        }
        return true;
    }

    if (!computed_fallback_default_) {
        computed_fallback_default_ = true;
        auto defaults = CollectDefaultPropertyValues(variant_cache_.type);
        if (const auto it = defaults.find(property_cache_.property_name); it != defaults.end()) {
            fallback_default_value_ = std::move(it->second);
        }
    }
    if (!fallback_default_value_.is_valid()) {
        return false;
    }
    if (out_value != nullptr) {
        *out_value = fallback_default_value_;
    }
    return true;
}

PropertyProvenanceInfo PropertyDataModel::GetProvenanceInfo() const {
    PropertyProvenanceInfo info;
    if (property_cache_.property_name == "name") {
        return info;
    }

    Object* object = variant_cache_.object;
    Node* node = object != nullptr ? Object::PointerCastTo<Node>(object) : nullptr;
    Editor* editor = Editor::GetInstanceOrNull();
    info.is_runtime_node = IsRuntimeTarget();

    info.has_default_value = TryGetDefaultValue(&info.default_value);
    const Variant current_value = GetValue();

    bool editable = !property_cache_.property_readonly && !force_read_only_;
    if (force_read_only_ && !force_read_only_reason_.empty()) {
        info.disabled_reason = force_read_only_reason_;
    }
    if (info.is_runtime_node && editable) {
        std::string runtime_reason;
        if (IsRuntimePropertyBlocked(&runtime_reason)) {
            editable = false;
            info.disabled_reason = std::move(runtime_reason);
        }
    }
    if (node != nullptr && !info.is_runtime_node && editable) {
        std::string edit_reason;
        if (!node->CanEditProperty(property_cache_.property_name, &edit_reason)) {
            editable = false;
            info.disabled_reason = std::move(edit_reason);
        }
    }

    const Node* scene_root = editor != nullptr ? editor->GetEditedSceneRoot() : nullptr;
    SceneInstanceOverrideTarget override_target;
    if (node != nullptr && !info.is_runtime_node && !property_cache_.property_readonly) {
        USING_ENUM_BITWISE_OPERATORS;
        if (static_cast<bool>(property_cache_.property_info.usage & PropertyUsageFlags::Storage) &&
            property_cache_.property_info.instance_overridable) {
            override_target = Node::ResolvePropertyOverrideTarget(node, scene_root);
        }
    }

    if (override_target.IsValid()) {
        info.is_scene_instance_property = true;
        info.has_inherited_value = override_target.instance_root->TryGetInheritedProperty(
                override_target.target_path,
                property_cache_.property_name,
                &info.inherited_value);

        PropertyOverride record;
        if (override_target.instance_root->TryGetPropertyOverrideRecord(
                    override_target.target_path,
                    property_cache_.property_name,
                    &record)) {
            if (record.status == PropertyOverrideStatus::Applied) {
                info.provenance = PropertyProvenance::AuthoredOverride;
                info.can_revert_to_source = editable;
                info.can_reset_to_default =
                        editable &&
                        info.has_default_value &&
                        !PropertyValuesEquivalent(current_value, info.default_value);
                return info;
            }
            if (record.status == PropertyOverrideStatus::Rejected) {
                info.provenance = PropertyProvenance::RejectedOverride;
                info.rejected_value = record.value;
                if (record.value.is_valid()) {
                    info.rejected_value_preview = FormatVariantPreview(record.value);
                } else if (record.raw_json.has_value()) {
                    const std::string dumped = record.raw_json->dump();
                    info.rejected_value_preview =
                            dumped.size() > 64 ? dumped.substr(0, 61) + "..." : dumped;
                }
                // Clearing a Rejected record does not mutate a locked live node.
                info.can_revert_to_source = !property_cache_.property_readonly && !force_read_only_;
                info.can_reset_to_default =
                        editable &&
                        info.has_default_value &&
                        !PropertyValuesEquivalent(current_value, info.default_value);
                return info;
            }
        }

        const bool inherited_differs_from_default =
                info.has_default_value &&
                ((info.has_inherited_value && !PropertyValuesEquivalent(info.inherited_value, info.default_value)) ||
                 (!info.has_inherited_value && !PropertyValuesEquivalent(current_value, info.default_value)));
        info.provenance = inherited_differs_from_default
                ? PropertyProvenance::InheritedValue
                : PropertyProvenance::ClassDefault;
        info.can_revert_to_source = false;
        info.can_reset_to_default =
                editable &&
                info.has_default_value &&
                !PropertyValuesEquivalent(current_value, info.default_value);
        return info;
    }

    if (info.has_default_value && !PropertyValuesEquivalent(current_value, info.default_value)) {
        info.provenance = PropertyProvenance::ModifiedFromDefault;
        info.can_reset_to_default = !info.is_runtime_node && editable;
    } else {
        info.provenance = PropertyProvenance::ClassDefault;
        info.can_reset_to_default = false;
    }
    return info;
}

bool PropertyDataModel::RevertToSource() {
    const PropertyProvenanceInfo info = GetProvenanceInfo();
    if (info.is_runtime_node || !info.is_scene_instance_property || !info.can_revert_to_source) {
        return false;
    }

    Object* object = variant_cache_.object;
    Node* node = object != nullptr ? Object::PointerCastTo<Node>(object) : nullptr;
    if (node == nullptr) {
        return false;
    }

    Editor* editor = Editor::GetInstanceOrNull();
    const Node* scene_root = editor != nullptr ? editor->GetEditedSceneRoot() : nullptr;
    const SceneInstanceOverrideTarget override_target = Node::ResolvePropertyOverrideTarget(node, scene_root);
    if (!override_target.IsValid()) {
        return false;
    }

    if (editor != nullptr) {
        auto* context = editor->GetEngineContext();
        return context != nullptr &&
               context->ExecuteSceneCommand(std::make_unique<ClearPropertyOverrideCommand>(
                       override_target.instance_root->GetInstanceId(),
                       override_target.target_path,
                       property_cache_.property_name));
    }

    return override_target.instance_root->ClearPropertyOverride(
            override_target.target_path,
            property_cache_.property_name);
}

bool PropertyDataModel::ResetToDefault() {
    const PropertyProvenanceInfo info = GetProvenanceInfo();
    if (info.is_runtime_node || !info.can_reset_to_default || !info.has_default_value) {
        return false;
    }
    return SetValue(info.default_value, false);
}

bool PropertyDataModel::SetValue(Variant new_value, bool allow_merge) {
    if (force_read_only_) {
        return false;
    }

    Object* object = variant_cache_.object;
    Node* node = object != nullptr ? Object::PointerCastTo<Node>(object) : nullptr;
    Editor* editor = Editor::GetInstanceOrNull();
    if (IsRuntimeTarget()) {
        return !property_cache_.property_readonly &&
               !IsRuntimePropertyBlocked() &&
               object != nullptr &&
               object->Set(property_cache_.property_name, std::move(new_value));
    }

    if (property_cache_.property_readonly) {
        return false;
    }

    const Node* scene_root = editor != nullptr ? editor->GetEditedSceneRoot() : nullptr;
    if (node != nullptr &&
        property_cache_.property_name == "name" &&
        Node::IsInheritedSceneInstanceNode(node, scene_root)) {
        return false;
    }

    if (node != nullptr && !node->CanEditProperty(property_cache_.property_name)) {
        return false;
    }

    SceneInstanceOverrideTarget override_target;
    bool is_instance_override_property = false;
    if (node != nullptr &&
        property_cache_.property_name != "name" &&
        !property_cache_.property_readonly) {
        USING_ENUM_BITWISE_OPERATORS;
        if (static_cast<bool>(property_cache_.property_info.usage & PropertyUsageFlags::Storage)) {
            override_target = Node::ResolvePropertyOverrideTarget(node, scene_root);
            is_instance_override_property = override_target.IsValid();
        }
    }

    PropertyOverride existing_override;
    const bool has_existing_override =
            is_instance_override_property &&
            override_target.instance_root->TryGetPropertyOverrideRecord(
                    override_target.target_path,
                    property_cache_.property_name,
                    &existing_override);
    const bool needs_override_authoring =
            is_instance_override_property &&
            (!has_existing_override || existing_override.status != PropertyOverrideStatus::Applied);
    const bool authored_value_differs =
            has_existing_override &&
            existing_override.status == PropertyOverrideStatus::Applied &&
            !VariantValuesEqual(existing_override.value, new_value);

    Variant old_value = GetValue();
    if (!needs_override_authoring && !authored_value_differs && VariantValuesEqual(old_value, new_value)) {
        return true;
    }

    if (object != nullptr) {
        if (editor != nullptr) {
            auto* context = editor->GetEngineContext();
            return context != nullptr &&
                   context->ExecuteSceneCommand(std::make_unique<SetObjectPropertyCommand>(
                           object->GetInstanceId(),
                           property_cache_.property_name,
                           std::move(new_value),
                           allow_merge));
        }

        if (is_instance_override_property) {
            return override_target.instance_root->SetPropertyOverride(
                    override_target.target_path,
                    property_cache_.property_name,
                    std::move(new_value));
        }

        return object->Set(property_cache_.property_name, std::move(new_value));
    }

    return false;
}

Variant PropertyDataModel::GetValue() const {
    return property_.get_value(variant_cache_.instance);
}

///////////////////////////////////////////////////////////////////////////////////

SequenceContainerDataModel::SequenceContainerDataModel(VariantCache& variant)
        : VariantDataModel(variant),
          sc_cache_(variant_cache_.variant.create_sequential_view())
{
}

const Type& SequenceContainerDataModel::GetValueType() const {
    return sc_cache_.value_type;
}

std::size_t SequenceContainerDataModel::GetSize() const {
    return sc_cache_.variant_list_view.get_size();
}

Variant SequenceContainerDataModel::GetValue(std::size_t index) const {
    return sc_cache_.variant_list_view.get_value(index);
}

void SequenceContainerDataModel::SetValue(std::size_t index, Argument argument) {
    GOB_UNUSED(index);
    GOB_UNUSED(argument);
    LOG_ERROR("Sequence property editing is not command-backed yet.");
}

///////////////////////////////////////////////////////////////////////////////////

AssociativeContainerDataModel::AssociativeContainerDataModel(VariantCache& variant)
        : VariantDataModel(variant),
          ac_cache_(variant_cache_.variant.create_associative_view())
{
}

bool AssociativeContainerDataModel::IsKeyOnlyType() const {
    return ac_cache_.is_key_only_type;
}

const Type& AssociativeContainerDataModel::GetValueType() const {
    return ac_cache_.value_type;
}

const Type& AssociativeContainerDataModel::GetKeyType() const {
    return ac_cache_.key_type;
}

///////////////////////////////////////////////////////////////////////////////////

FunctionDataModel::FunctionDataModel(VariantCache& variant, const Method& method)
        : VariantDataModel(variant),
          method_(method),
          method_cache_{method.get_name().data(),
                        method.get_declaring_type(),
                        method.get_return_type()}
{
}

const Type& FunctionDataModel::GetValueType() const {
    return method_cache_.declaring_type;
}

const std::string& FunctionDataModel::GetMethodName() const {
    return method_cache_.method_name;
}

void FunctionDataModel::DoMethodCall() {
    method_.invoke(variant_cache_.instance);
}

}
