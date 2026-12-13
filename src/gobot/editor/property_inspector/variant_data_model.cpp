/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * This file is created by Qiqi Wu, 23-3-31
 * SPDX-License-Identifier: Apache-2.0
 */

#include "gobot/editor/property_inspector/variant_data_model.hpp"

#include <utility>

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

} // namespace

PropertyDataModel::PropertyDataModel(VariantCache& variant, const Property& property)
        : VariantDataModel(variant),
          property_(property),
          property_cache_(property_.get_type(),
                          property_.get_name().data(),
                          property_.is_readonly(),
                          property_.get_metadata(PROPERTY_INFO_KEY))
{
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

bool PropertyDataModel::IsPropertyReadOnly() const {
    if (property_cache_.property_readonly) {
        return true;
    }

    const Object* object = variant_cache_.object;
    const Node* node = object != nullptr ? Object::PointerCastTo<Node>(object) : nullptr;
    if (node == nullptr) {
        return false;
    }

    Editor* editor = Editor::GetInstanceOrNull();
    if (editor != nullptr && editor->IsRuntimeNode(node)) {
        return false;
    }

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

bool PropertyDataModel::SetValue(Variant new_value) {
    Object* object = variant_cache_.object;
    Node* node = object != nullptr ? Object::PointerCastTo<Node>(object) : nullptr;
    Editor* editor = Editor::GetInstanceOrNull();
    if (node != nullptr && editor != nullptr && editor->IsRuntimeNode(node)) {
        return !property_cache_.property_readonly &&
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
                           std::move(new_value)));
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
