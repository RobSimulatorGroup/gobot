/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "gobot/editor/property_inspector/editor_property_resource.hpp"

#include <algorithm>
#include <array>
#include <functional>
#include <string>
#include <unordered_set>
#include <vector>

#include "gobot/core/io/python_script.hpp"
#include "gobot/core/io/resource.hpp"
#include "gobot/core/string_utils.hpp"
#include "gobot/editor/editor.hpp"
#include "gobot/editor/imgui/type_icons.hpp"
#include "gobot/editor/property_inspector/editor_inspector.hpp"
#include "gobot/log.hpp"
#include "gobot/main/engine_context.hpp"
#include "gobot/scene/node.hpp"
#include "gobot/scene/node_3d.hpp"
#include "gobot/scene/scene_command.hpp"
#include "gobot/scene/resources/array_mesh.hpp"
#include "gobot/scene/resources/material.hpp"
#include "gobot/scene/resources/mesh.hpp"
#include "gobot/scene/resources/packed_scene.hpp"
#include "gobot/scene/resources/primitive_mesh.hpp"
#include "gobot/scene/resources/resource_creation_registry.hpp"
#include "imgui.h"
#include "imgui_internal.h"
#include "imgui_extension/icon_fonts/icons_material_design_icons.h"

namespace gobot {

namespace {

struct ResourceInspectorContext {
    int depth = 0;
    bool inherited_shared_lock = false;
    std::string inherited_shared_reason;
    const Node* scene_root = nullptr;
    bool runtime_mode = false;
    std::unordered_set<const Resource*> visited;
};

bool TypeMayContainResourceReference(const Type& type, int depth = 0) {
    if (!type.is_valid() || depth > 8) {
        return false;
    }
    if (type == Type::get<Variant>()) {
        return true;
    }
    if (type.get_wrapper_holder_type() == WrapperHolderType::Ref) {
        return true;
    }
    if (type.is_arithmetic() || type.is_enumeration() || type == Type::get<std::string>()) {
        return false;
    }
    if (type.is_sequential_container() || type.is_associative_container()) {
        const auto template_args = type.get_template_arguments();
        if (template_args.empty()) {
            return true;
        }
        for (const auto& arg : template_args) {
            if (TypeMayContainResourceReference(arg, depth + 1)) {
                return true;
            }
        }
        return false;
    }
    return false;
}

bool ResourceTreeContainsTarget(const Resource* root,
                                const Resource* target,
                                std::unordered_set<const Resource*>& visited);

void CountResourceOccurrencesInTree(const Resource* root,
                                    const Resource* target,
                                    std::unordered_set<const Resource*>& active_stack,
                                    std::size_t& count,
                                    std::size_t limit);

void CountResourceOccurrencesInVariant(const Variant& value,
                                       const Resource* target,
                                       std::unordered_set<const Resource*>& active_stack,
                                       std::size_t& count,
                                       std::size_t limit) {
    if (!value.is_valid() || target == nullptr || count >= limit) {
        return;
    }
    const Type type = value.get_type();
    if (!type.is_valid()) {
        return;
    }
    if (type.get_wrapper_holder_type() == WrapperHolderType::Ref &&
        value.can_convert<Ref<Resource>>()) {
        const Ref<Resource> res = value.convert<Ref<Resource>>();
        CountResourceOccurrencesInTree(res.Get(), target, active_stack, count, limit);
        return;
    }
    if (value.is_sequential_container()) {
        const auto view = value.create_sequential_view();
        if (!view.is_valid()) {
            return;
        }
        for (const auto& item : view) {
            const Variant unwrapped = item.get_type().is_wrapper() &&
                                              item.get_type().get_wrapper_holder_type() != WrapperHolderType::Ref
                                              ? item.extract_wrapped_value()
                                              : item;
            CountResourceOccurrencesInVariant(unwrapped, target, active_stack, count, limit);
            if (count >= limit) {
                return;
            }
        }
        return;
    }
    if (value.is_associative_container()) {
        const auto view = value.create_associative_view();
        if (!view.is_valid()) {
            return;
        }
        for (const auto& item : view) {
            const Variant key = item.first.get_type().is_wrapper() &&
                                        item.first.get_type().get_wrapper_holder_type() != WrapperHolderType::Ref
                                        ? item.first.extract_wrapped_value()
                                        : item.first;
            CountResourceOccurrencesInVariant(key, target, active_stack, count, limit);
            if (count >= limit) {
                return;
            }
            if (!view.is_key_only_type()) {
                const Variant val = item.second.get_type().is_wrapper() &&
                                            item.second.get_type().get_wrapper_holder_type() != WrapperHolderType::Ref
                                            ? item.second.extract_wrapped_value()
                                            : item.second;
                CountResourceOccurrencesInVariant(val, target, active_stack, count, limit);
                if (count >= limit) {
                    return;
                }
            }
        }
    }
}

void CountResourceOccurrencesInTree(const Resource* root,
                                    const Resource* target,
                                    std::unordered_set<const Resource*>& active_stack,
                                    std::size_t& count,
                                    std::size_t limit) {
    if (root == nullptr || target == nullptr || count >= limit) {
        return;
    }
    if (root == target) {
        ++count;
        return;
    }
    if (!active_stack.insert(root).second) {
        return;
    }
    struct ActiveStackGuard {
        std::unordered_set<const Resource*>& stack;
        const Resource* key;
        ~ActiveStackGuard() { stack.erase(key); }
    } guard{active_stack, root};

    bool is_mesh = false;
    if (const auto* mesh = Object::PointerCastTo<Mesh>(const_cast<Resource*>(root))) {
        is_mesh = true;
        const auto& surface_materials = mesh->GetSurfaceMaterials();
        for (const Ref<Material>& surface_material : surface_materials) {
            CountResourceOccurrencesInTree(surface_material.Get(), target, active_stack, count, limit);
            if (count >= limit) {
                return;
            }
        }
        const Material* fallback_material = nullptr;
        if (const auto* array_mesh = Object::PointerCastTo<ArrayMesh>(const_cast<Resource*>(root))) {
            fallback_material = array_mesh->GetMaterial().Get();
        } else if (const auto* prim_mesh = Object::PointerCastTo<PrimitiveMesh>(const_cast<Resource*>(root))) {
            fallback_material = prim_mesh->GetMaterial().Get();
        }
        if (fallback_material != nullptr) {
            const bool already_in_surfaces = std::any_of(
                    surface_materials.begin(),
                    surface_materials.end(),
                    [fallback_material](const Ref<Material>& m) {
                        return m.Get() == fallback_material;
                    });
            if (!already_in_surfaces) {
                CountResourceOccurrencesInTree(fallback_material, target, active_stack, count, limit);
                if (count >= limit) {
                    return;
                }
            }
        }
    }

    const Type res_type = Object::GetDerivedTypeByInstance(Instance(const_cast<Resource*>(root)));
    for (const auto& prop : res_type.get_properties()) {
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
        const std::string prop_name = prop.get_name().to_string();
        if (is_mesh && (prop_name == "material" || prop_name == "surfaces")) {
            continue;
        }
        const Type prop_type = prop.get_type();
        if (!TypeMayContainResourceReference(prop_type)) {
            continue;
        }
        const Variant val = root->Get(prop_name);
        CountResourceOccurrencesInVariant(val, target, active_stack, count, limit);
        if (count >= limit) {
            return;
        }
    }
}

bool VariantContainsResource(const Variant& value,
                             const Resource* target,
                             std::unordered_set<const Resource*>& visited) {
    if (!value.is_valid() || target == nullptr) {
        return false;
    }
    if (value.get_type().get_wrapper_holder_type() == WrapperHolderType::Ref &&
        value.can_convert<Ref<Resource>>()) {
        const Ref<Resource> res = value.convert<Ref<Resource>>();
        return ResourceTreeContainsTarget(res.Get(), target, visited);
    }
    return false;
}

bool ResourceTreeContainsTarget(const Resource* root,
                                const Resource* target,
                                std::unordered_set<const Resource*>& visited) {
    if (root == nullptr || target == nullptr) {
        return false;
    }
    if (root == target) {
        return true;
    }
    if (!visited.insert(root).second) {
        return false;
    }

    if (const auto* mesh = Object::PointerCastTo<Mesh>(const_cast<Resource*>(root))) {
        for (const Ref<Material>& surface_material : mesh->GetSurfaceMaterials()) {
            if (ResourceTreeContainsTarget(surface_material.Get(), target, visited)) {
                return true;
            }
        }
        if (const auto* array_mesh = Object::PointerCastTo<ArrayMesh>(const_cast<Resource*>(root))) {
            if (ResourceTreeContainsTarget(array_mesh->GetMaterial().Get(), target, visited)) {
                return true;
            }
        } else if (const auto* prim_mesh = Object::PointerCastTo<PrimitiveMesh>(const_cast<Resource*>(root))) {
            if (ResourceTreeContainsTarget(prim_mesh->GetMaterial().Get(), target, visited)) {
                return true;
            }
        }
    }

    const Type res_type = Object::GetDerivedTypeByInstance(Instance(const_cast<Resource*>(root)));
    for (const auto& prop : res_type.get_properties()) {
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
        const Type prop_type = prop.get_type();
        if (!prop_type.is_valid() || prop_type.get_wrapper_holder_type() != WrapperHolderType::Ref) {
            continue;
        }
        const Variant val = root->Get(prop.get_name().to_string());
        if (VariantContainsResource(val, target, visited)) {
            return true;
        }
    }

    return false;
}

bool PackedSceneReferencesResource(const Ref<PackedScene>& packed_scene,
                                   const Resource* target,
                                   std::unordered_set<const PackedScene*>& visited_scenes,
                                   std::unordered_set<const Resource*>& visited_resources) {
    if (!packed_scene.IsValid() || target == nullptr) {
        return false;
    }
    if (!visited_scenes.insert(packed_scene.Get()).second) {
        return false;
    }

    const Ref<SceneState> state = packed_scene->GetState();
    if (!state.IsValid()) {
        return false;
    }

    for (std::size_t i = 0; i < state->GetNodeCount(); ++i) {
        const SceneState::NodeData* node_data = state->GetNodeData(i);
        if (node_data == nullptr) {
            continue;
        }
        if (node_data->instance.IsValid()) {
            if (node_data->instance.Get() == target ||
                PackedSceneReferencesResource(node_data->instance, target, visited_scenes, visited_resources)) {
                return true;
            }
        }
        for (const auto& prop : node_data->properties) {
            if (VariantContainsResource(prop.value, target, visited_resources)) {
                return true;
            }
        }
        for (const auto& ov : node_data->overrides) {
            if (VariantContainsResource(ov.value, target, visited_resources)) {
                return true;
            }
        }
    }

    return false;
}

struct LogicalResourceSlot {
    const Node* node = nullptr;
    std::string override_target;
    std::string property;

    bool operator==(const LogicalResourceSlot&) const = default;
};

struct LogicalResourceSlotHash {
    std::size_t operator()(const LogicalResourceSlot& slot) const noexcept {
        std::size_t h = std::hash<const Node*>{}(slot.node);
        h ^= std::hash<std::string>{}(slot.override_target) + 0x9e3779b9 + (h << 6) + (h >> 2);
        h ^= std::hash<std::string>{}(slot.property) + 0x9e3779b9 + (h << 6) + (h >> 2);
        return h;
    }
};

const Resource* ExtractResourcePtr(const Variant& value) {
    if (!value.is_valid() ||
        value.get_type().get_wrapper_holder_type() != WrapperHolderType::Ref ||
        !value.can_convert<Ref<Resource>>()) {
        return nullptr;
    }
    return value.convert<Ref<Resource>>().Get();
}

bool SubtreePackedScenesReferenceResource(const Node* node,
                                          const Resource* target,
                                          std::unordered_set<const PackedScene*>& visited_scenes,
                                          std::unordered_set<const Resource*>& visited_resources) {
    if (node == nullptr || target == nullptr) {
        return false;
    }
    if (node->GetSceneInstance().IsValid() &&
        PackedSceneReferencesResource(node->GetSceneInstance(), target, visited_scenes, visited_resources)) {
        return true;
    }
    for (const auto& attachment : node->GetUnresolvedInstanceAttachments()) {
        if (attachment.subtree.IsValid() &&
            PackedSceneReferencesResource(attachment.subtree, target, visited_scenes, visited_resources)) {
            return true;
        }
    }
    for (std::size_t i = 0; i < node->GetChildCount(); ++i) {
        if (SubtreePackedScenesReferenceResource(
                    node->GetChild(static_cast<int>(i)),
                    target,
                    visited_scenes,
                    visited_resources)) {
            return true;
        }
    }
    return false;
}

bool ScanSubtreeForOtherResourceReferences(
        const Node* node,
        const Resource* target,
        bool has_skip_slot,
        const LogicalResourceSlot& skip_slot,
        std::unordered_set<LogicalResourceSlot, LogicalResourceSlotHash>& scanned_root_slots,
        std::size_t& occurrence_count,
        std::size_t threshold) {
    if (node == nullptr || target == nullptr || occurrence_count >= threshold) {
        return occurrence_count >= threshold;
    }

    const Type node_type = Object::GetDerivedTypeByInstance(Instance(const_cast<Node*>(node)));
    for (const auto& prop : node_type.get_properties()) {
        if (prop.is_readonly()) {
            continue;
        }
        PropertyInfo info;
        if (const Variant meta = prop.get_metadata(PROPERTY_INFO_KEY); meta.is_valid()) {
            info = meta.get_value<PropertyInfo>();
        }
        USING_ENUM_BITWISE_OPERATORS;
        if (!static_cast<bool>(info.usage & PropertyUsageFlags::Storage) ||
            !info.instance_overridable) {
            continue;
        }
        const Type prop_type = prop.get_type();
        if (!TypeMayContainResourceReference(prop_type)) {
            continue;
        }
        const std::string prop_name = prop.get_name().to_string();
        if (prop_name == "scene_instance" || prop_name == "script") {
            continue;
        }
        const LogicalResourceSlot slot{node, {}, prop_name};
        if ((has_skip_slot && slot == skip_slot) || !scanned_root_slots.insert(slot).second) {
            continue;
        }

        std::unordered_set<const Resource*> active_stack;
        CountResourceOccurrencesInVariant(
                node->Get(prop_name), target, active_stack, occurrence_count, threshold);
        if (occurrence_count >= threshold) {
            return true;
        }
    }

    if (node->GetSceneInstance().IsValid()) {
        for (const auto& ov : node->GetPropertyOverrides()) {
            if (!ov.value.is_valid() || !TypeMayContainResourceReference(ov.value.get_type())) {
                continue;
            }
            LogicalResourceSlot slot{node, static_cast<std::string>(ov.target), ov.property};
            if (ov.status == PropertyOverrideStatus::Applied) {
                const Resource* ov_res = ExtractResourcePtr(ov.value);
                if (ov_res != nullptr) {
                    const Node* resolved = (ov.target == NodePath("."))
                                                   ? node
                                                   : node->ResolveOwnedOverrideTarget(ov.target);
                    if (resolved != nullptr) {
                        const Resource* live_res = ExtractResourcePtr(resolved->Get(ov.property));
                        if (live_res != nullptr && live_res == ov_res) {
                            slot = LogicalResourceSlot{resolved, {}, ov.property};
                        }
                    }
                }
            }
            if ((has_skip_slot && slot == skip_slot) || !scanned_root_slots.insert(slot).second) {
                continue;
            }
            std::unordered_set<const Resource*> active_stack;
            CountResourceOccurrencesInVariant(ov.value, target, active_stack, occurrence_count, threshold);
            if (occurrence_count >= threshold) {
                return true;
            }
        }
    }

    for (std::size_t i = 0; i < node->GetChildCount(); ++i) {
        if (ScanSubtreeForOtherResourceReferences(
                    node->GetChild(static_cast<int>(i)),
                    target,
                    has_skip_slot,
                    skip_slot,
                    scanned_root_slots,
                    occurrence_count,
                    threshold)) {
            return true;
        }
    }
    return false;
}

ResourceInspectorContext& GetResourceInspectorContext() {
    thread_local ResourceInspectorContext context;
    return context;
}

Ref<Resource> GetResourceRef(const Variant& variant) {
    bool success = false;
    Ref<Resource> resource = variant.convert<Ref<Resource>>(&success);
    return success ? resource : Ref<Resource>();
}

bool AssignResourceVariant(PropertyDataModel* property_data_model,
                           Variant resource_variant,
                           bool allow_merge = true) {
    if (!resource_variant.is_valid()) {
        return false;
    }

    if (!resource_variant.convert(property_data_model->GetValueType())) {
        return false;
    }

    return property_data_model->SetValue(resource_variant, allow_merge);
}

bool IsNodeScriptProperty(PropertyDataModel* property_data_model) {
    return property_data_model->GetPropertyName() == "script" &&
           (property_data_model->GetHolderType() == Type::get<Node>() ||
            property_data_model->GetHolderType().is_derived_from(Type::get<Node>()));
}

std::vector<Type> BuildInheritanceChain(Type type) {
    std::vector<Type> chain;
    for (const auto& base : type.get_base_classes()) {
        chain.emplace_back(base);
    }
    chain.emplace_back(type);
    std::reverse(chain.begin(), chain.end());
    return chain;
}

std::vector<Property> GetDeclaredEditableProperties(Type type) {
    std::vector<Property> properties;
    for (const auto& property : type.get_properties(rttr::filter_item::public_access |
                                                    rttr::filter_item::declared_only |
                                                    rttr::filter_item::static_item |
                                                    rttr::filter_item::instance_item)) {
        properties.emplace_back(property);
    }
    return properties;
}

std::vector<Property> GetEditableResourceProperties(Type type) {
    std::vector<Property> properties;
    for (const Type& inherited_type : BuildInheritanceChain(type)) {
        auto declared_properties = GetDeclaredEditableProperties(inherited_type);
        properties.insert(properties.end(), declared_properties.begin(), declared_properties.end());
    }
    return properties;
}

bool ShouldShowNestedResourceProperty(const Resource* resource, const Property& property) {
    if (resource == nullptr) {
        return false;
    }

    if (Object::PointerCastTo<PythonScript>(const_cast<Resource*>(resource)) != nullptr) {
        const std::string property_name = property.get_name().to_string();
        if (property_name == "source_code" ||
            property_name == "resource_name" ||
            property_name == "use_count") {
            return false;
        }
    }

    PropertyInfo property_info;
    const Variant property_metadata = property.get_metadata(PROPERTY_INFO_KEY);
    if (property_metadata.is_valid()) {
        property_info = property_metadata.get_value<PropertyInfo>();
    }

    USING_ENUM_BITWISE_OPERATORS;
    if (!static_cast<bool>(property_info.usage & PropertyUsageFlags::Editor)) {
        return false;
    }

    // Mesh material is an asset-level default. MeshInstance3D.material is the
    // scene instance override users edit from the node Inspector.
    if (Object::PointerCastTo<Mesh>(const_cast<Resource*>(resource)) != nullptr &&
        property.get_name() == "material") {
        return false;
    }

    return true;
}

ImVec4 WithAlpha(ImVec4 color, float alpha) {
    color.w = alpha;
    return color;
}

ImVec4 ScaleColor(ImVec4 color, float scale) {
    return {
            std::clamp(color.x * scale, 0.0f, 1.0f),
            std::clamp(color.y * scale, 0.0f, 1.0f),
            std::clamp(color.z * scale, 0.0f, 1.0f),
            color.w
    };
}

ImVec4 GetResourceTypeColor(Type type) {
    static constexpr std::array<ImVec4, 8> palette = {
            ImVec4{0.27f, 0.42f, 0.67f, 1.0f},
            ImVec4{0.55f, 0.35f, 0.72f, 1.0f},
            ImVec4{0.28f, 0.56f, 0.45f, 1.0f},
            ImVec4{0.68f, 0.43f, 0.24f, 1.0f},
            ImVec4{0.65f, 0.32f, 0.38f, 1.0f},
            ImVec4{0.42f, 0.50f, 0.25f, 1.0f},
            ImVec4{0.24f, 0.52f, 0.62f, 1.0f},
            ImVec4{0.48f, 0.42f, 0.70f, 1.0f},
    };

    const std::string type_name = type.get_name().data();
    const std::size_t index = std::hash<std::string>{}(type_name) % palette.size();
    return palette[index];
}

void PushResourceHeaderStyle(Type type) {
    const ImVec4 color = GetResourceTypeColor(type);
    ImGui::PushStyleColor(ImGuiCol_Header, WithAlpha(color, 0.78f));
    ImGui::PushStyleColor(ImGuiCol_HeaderHovered, WithAlpha(ScaleColor(color, 1.12f), 0.88f));
    ImGui::PushStyleColor(ImGuiCol_HeaderActive, WithAlpha(ScaleColor(color, 1.22f), 0.96f));
}

void PopResourceHeaderStyle() {
    ImGui::PopStyleColor(3);
}

void DrawResourceBodyAccent(const ImVec2& min, const ImVec2& max, Type type) {
    if (max.y <= min.y) {
        return;
    }

    const ImVec4 color = GetResourceTypeColor(type);
    ImGui::GetWindowDrawList()->AddRectFilled(
            min,
            {min.x + 3.0f, max.y},
            ImGui::ColorConvertFloat4ToU32(WithAlpha(color, 0.95f)),
            1.0f);
}

void DrawResourceMenu(PropertyDataModel* property_data_model) {
    if (!ImGui::BeginPopup("ResourceMenu")) {
        return;
    }

    if (IsNodeScriptProperty(property_data_model)) {
        Ref<Resource> current = GetResourceRef(property_data_model->GetValue());
        if (!current.IsValid()) {
            ImGui::TextDisabled("Attach scripts from the SceneTree node context menu.");
        } else {
            ImGui::TextDisabled("Script is attached from SceneTree.");
        }
        ImGui::EndPopup();
        return;
    }

    bool has_any_resource = false;
    for (std::size_t i = 0; i < property_data_model->GetTargetCount(); ++i) {
        if (GetResourceRef(property_data_model->GetValueForTarget(i)).IsValid()) {
            has_any_resource = true;
            break;
        }
    }
    if (has_any_resource) {
        const bool can_make_unique = EditorPropertyResource::CanMakeUnique(property_data_model);
        if (!can_make_unique) {
            ImGui::BeginDisabled();
        }
        if (ImGui::MenuItem(ICON_MDI_CONTENT_DUPLICATE " Make Unique")) {
            EditorPropertyResource::MakeUnique(property_data_model);
        }
        if (!can_make_unique) {
            ImGui::EndDisabled();
        }

        const bool can_clear = !property_data_model->IsPropertyReadOnly();
        if (!can_clear) {
            ImGui::BeginDisabled();
        }
        if (ImGui::MenuItem(ICON_MDI_CLOSE " Clear")) {
            EditorPropertyResource::ClearResource(property_data_model);
        }
        if (!can_clear) {
            ImGui::EndDisabled();
        }
        ImGui::Separator();
    }

    const auto creatable_types = ResourceCreationRegistry::GetCreatableTypesForProperty(
            property_data_model->GetValueType());
    if (creatable_types.empty()) {
        ImGui::TextDisabled("No compatible resource types.");
    } else {
        ImGui::TextDisabled("New");
        ImGui::Separator();
    }

    const bool can_create = !property_data_model->IsPropertyReadOnly();
    if (!can_create) {
        ImGui::BeginDisabled();
    }
    for (const auto* entry : creatable_types) {
        if (ImGui::MenuItem(entry->display_name.c_str())) {
            Variant created = ResourceCreationRegistry::CreateResourceVariant(
                    entry->id,
                    property_data_model->GetValueType());
            const Ref<Resource> created_res = GetResourceRef(created);
            const bool runtime_target = property_data_model->IsRuntimeTarget();
            if (AssignResourceVariant(property_data_model, std::move(created)) &&
                runtime_target &&
                created_res.IsValid()) {
                if (Editor* editor = Editor::GetInstanceOrNull(); editor != nullptr) {
                    editor->RegisterRuntimeResource(created_res.Get());
                }
            }
        }
    }
    if (!can_create) {
        ImGui::EndDisabled();
    }

    ImGui::EndPopup();
}

void DrawClippedResourceSlot(const char* text, const ImVec2& size) {
    ImGui::Selectable("##ResourceSlot", false, ImGuiSelectableFlags_None, size);

    const ImVec2 min = ImGui::GetItemRectMin();
    const ImVec2 max = ImGui::GetItemRectMax();
    const ImVec2 padding = ImGui::GetStyle().FramePadding;
    ImGui::RenderTextClipped({min.x + padding.x, min.y},
                             {max.x - padding.x, max.y},
                             text,
                             nullptr,
                             nullptr,
                             {0.0f, 0.5f});
}

float GetAvailableResourceSlotWidth() {
    float available_width = ImGui::GetContentRegionAvail().x;
    if (ImGuiTable* table = ImGui::GetCurrentTable()) {
        const int column_index = ImGui::TableGetColumnIndex();
        if (column_index >= 0) {
            const ImRect cell_rect = ImGui::TableGetCellBgRect(table, column_index);
            const float cell_available_width = cell_rect.Max.x -
                                               ImGui::GetCursorScreenPos().x -
                                               ImGui::GetStyle().CellPadding.x;
            available_width = std::min(available_width, cell_available_width);
        }
    }

    return std::max(1.0f, available_width);
}

} // namespace

EditorPropertyResource::~EditorPropertyResource() {
    ClearNestedEditorCache();
}

void EditorPropertyResource::ClearNestedEditorCache() {
    for (auto& [_, entry] : nested_editors_) {
        if (entry.editor != nullptr) {
            Object::Delete(entry.editor);
        }
    }
    nested_editors_.clear();
    nested_variant_cache_.reset();
    nested_resource_variant_ = Variant();
    nested_resource_id_ = ObjectID{};
}

void EditorPropertyResource::RenderNestedResourceInspector(Resource* resource,
                                                           const ResourceSharingInfo& sharing) {
    if (resource == nullptr) {
        ClearNestedEditorCache();
        return;
    }

    auto& context = GetResourceInspectorContext();
    if (context.depth > 4) {
        ClearNestedEditorCache();
        ImGui::TextDisabled("Max nested resource depth reached.");
        return;
    }

    if (context.visited.contains(resource)) {
        ClearNestedEditorCache();
        ImGui::TextDisabled("Recursive resource reference.");
        return;
    }

    const Type resource_type = resource->GetType();
    if (nested_defaults_type_ != resource_type) {
        ClearNestedEditorCache();
        nested_defaults_type_ = resource_type;
        nested_default_values_ = PropertyDataModel::CollectDefaultPropertyValues(resource_type);
    }

    const ObjectID resource_id = resource->GetInstanceId();
    if (nested_resource_id_ != resource_id || nested_variant_cache_ == nullptr) {
        ClearNestedEditorCache();
        nested_resource_id_ = resource_id;
        nested_resource_variant_ = Variant(resource);
        nested_variant_cache_ = std::make_unique<VariantCache>(nested_resource_variant_);
    }

    const bool prev_locked = context.inherited_shared_lock;
    const std::string prev_reason = context.inherited_shared_reason;
    const bool lock_subfields = prev_locked || sharing.is_shared;
    const std::string lock_reason = prev_locked ? prev_reason : sharing.reason;

    context.inherited_shared_lock = lock_subfields;
    context.inherited_shared_reason = lock_reason;
    context.visited.insert(resource);
    context.depth++;

    VariantCache& cache = *nested_variant_cache_;
    const auto properties = GetEditableResourceProperties(cache.type);

    ImGui::PushID(resource);
    ImGuiTreeNodeFlags flags = ImGuiTreeNodeFlags_DefaultOpen |
                               ImGuiTreeNodeFlags_Framed |
                               ImGuiTreeNodeFlags_SpanAvailWidth |
                               ImGuiTreeNodeFlags_FramePadding;
    PushResourceHeaderStyle(cache.type);
    const char* header_tag = "";
    if (sharing.is_external) {
        header_tag = "  [External]";
    } else if (lock_subfields) {
        header_tag = "  [Shared]";
    }
    const bool open = ImGui::TreeNodeEx(cache.type.get_name().data(),
                                        flags,
                                        "%s %s%s",
                                        GetTypeIcon(cache.type),
                                        cache.type.get_name().data(),
                                        header_tag);
    PopResourceHeaderStyle();
    if (open) {
        if (lock_subfields) {
            ImGui::PushStyleColor(ImGuiCol_Text, ImVec4(1.0f, 0.80f, 0.44f, 1.0f));
            ImGui::TextWrapped("%s",
                               lock_reason.empty()
                                       ? "Shared resource — click Make Unique to edit sub-properties."
                                       : lock_reason.c_str());
            ImGui::PopStyleColor();
            if (property_data_model_ != nullptr && EditorPropertyResource::CanMakeUnique(property_data_model_)) {
                if (ImGui::SmallButton(ICON_MDI_CONTENT_DUPLICATE " Make Unique")) {
                    EditorPropertyResource::MakeUnique(property_data_model_);
                }
            }
        }
        if (properties.empty()) {
            ImGui::TextDisabled("No editable properties.");
            for (auto& [_, entry] : nested_editors_) {
                if (entry.editor != nullptr) {
                    Object::Delete(entry.editor);
                }
            }
            nested_editors_.clear();
        } else {
            const ImVec2 body_min = ImGui::GetCursorScreenPos();
            ImGui::Indent(ImGui::GetStyle().IndentSpacing * 0.75f);

            struct NestedGroupBucket {
                std::string name;
                bool default_open{true};
                std::vector<Property> props;
            };
            std::vector<Property> ungrouped_props;
            std::vector<NestedGroupBucket> grouped_props;
            std::unordered_map<std::string, std::size_t> group_indices;

            for (const auto& property : properties) {
                if (!ShouldShowNestedResourceProperty(resource, property)) {
                    continue;
                }
                PropertyInfo prop_info;
                if (const Variant meta = property.get_metadata(PROPERTY_INFO_KEY); meta.is_valid()) {
                    prop_info = meta.get_value<PropertyInfo>();
                }
                if (!PropertyDataModel::EvaluateVisibleWhen(cache.instance, prop_info)) {
                    continue;
                }
                if (prop_info.group.empty()) {
                    ungrouped_props.push_back(property);
                } else {
                    auto it = group_indices.find(prop_info.group);
                    if (it == group_indices.end()) {
                        group_indices.emplace(prop_info.group, grouped_props.size());
                        grouped_props.push_back({prop_info.group, prop_info.group_default_open, {property}});
                    } else {
                        grouped_props[it->second].props.push_back(property);
                    }
                }
            }

            std::unordered_set<std::string> active_prop_names;
            auto render_property = [&](const Property& property) {
                const std::string prop_name(property.get_name().data());
                active_prop_names.insert(prop_name);
                auto it = nested_editors_.find(prop_name);
                const bool needs_rebuild =
                        it == nested_editors_.end() ||
                        it->second.editor == nullptr ||
                        it->second.lock_subfields != lock_subfields ||
                        it->second.lock_reason != lock_reason ||
                        it->second.runtime_mode != context.runtime_mode;
                if (needs_rebuild) {
                    if (it != nested_editors_.end() && it->second.editor != nullptr) {
                        Object::Delete(it->second.editor);
                        it->second.editor = nullptr;
                    }
                    ImGuiNode* editor = EditorInspectorDefaultPlugin::GetEditorForProperty(
                            std::make_unique<PropertyDataModel>(
                                    cache,
                                    property,
                                    &nested_default_values_,
                                    lock_subfields,
                                    lock_reason,
                                    context.runtime_mode));
                    nested_editors_[prop_name] = NestedEditorEntry{
                            editor,
                            lock_subfields,
                            lock_reason,
                            context.runtime_mode};
                    it = nested_editors_.find(prop_name);
                }
                if (it != nested_editors_.end() && it->second.editor != nullptr) {
                    it->second.editor->OnImGui();
                }
            };

            for (const auto& property : ungrouped_props) {
                render_property(property);
            }
            for (const auto& bucket : grouped_props) {
                ImGuiTreeNodeFlags group_flags = ImGuiTreeNodeFlags_Framed |
                                                 ImGuiTreeNodeFlags_SpanAvailWidth |
                                                 ImGuiTreeNodeFlags_FramePadding;
                if (bucket.default_open) {
                    group_flags |= ImGuiTreeNodeFlags_DefaultOpen;
                }
                const std::string group_id = fmt::format("{}##NestedResGroup_{}", bucket.name, fmt::ptr(resource));
                if (ImGui::TreeNodeEx(group_id.c_str(), group_flags)) {
                    ImGui::Indent(ImGui::GetStyle().IndentSpacing * 0.5f);
                    for (const auto& property : bucket.props) {
                        render_property(property);
                    }
                    ImGui::Unindent(ImGui::GetStyle().IndentSpacing * 0.5f);
                    ImGui::TreePop();
                }
            }

            for (auto it = nested_editors_.begin(); it != nested_editors_.end();) {
                if (!active_prop_names.contains(it->first)) {
                    if (it->second.editor != nullptr) {
                        Object::Delete(it->second.editor);
                    }
                    it = nested_editors_.erase(it);
                } else {
                    ++it;
                }
            }

            ImGui::Unindent(ImGui::GetStyle().IndentSpacing * 0.75f);
            const ImVec2 body_max = {
                    ImGui::GetWindowPos().x + ImGui::GetWindowContentRegionMax().x,
                    ImGui::GetItemRectMax().y + ImGui::GetStyle().ItemSpacing.y * 0.25f
            };
            DrawResourceBodyAccent(body_min, body_max, cache.type);
        }
        ImGui::TreePop();
    }
    ImGui::PopID();

    context.depth--;
    context.visited.erase(resource);
    context.inherited_shared_lock = prev_locked;
    context.inherited_shared_reason = prev_reason;
}

std::vector<std::string> EditorPropertyResource::GetVisibleNestedPropertyNames(const Resource* resource) {
    std::vector<std::string> names;
    if (resource == nullptr) {
        return names;
    }
    Variant resource_variant(const_cast<Resource*>(resource));
    VariantCache cache(resource_variant);
    const auto properties = GetEditableResourceProperties(cache.type);
    for (const auto& property : properties) {
        if (!ShouldShowNestedResourceProperty(resource, property)) {
            continue;
        }
        PropertyInfo prop_info;
        if (const Variant meta = property.get_metadata(PROPERTY_INFO_KEY); meta.is_valid()) {
            prop_info = meta.get_value<PropertyInfo>();
        }
        if (!PropertyDataModel::EvaluateVisibleWhen(cache.instance, prop_info)) {
            continue;
        }
        names.emplace_back(property.get_name().data());
    }
    return names;
}

ResourceSharingInfo EditorPropertyResource::InspectResourceSharing(
        const Resource* resource,
        const Node* owner_node,
        const std::string& owner_property,
        const Node* scene_root,
        const SceneCommandStack* command_stack) {
    ResourceSharingInfo info;
    if (resource == nullptr) {
        return info;
    }

    if (!resource->IsBuiltIn()) {
        info.is_shared = true;
        info.is_external = true;
        info.reason = "External resource (" + resource->GetPath() +
                      ") — click Make Unique to create an independent local copy before editing sub-properties.";
        return info;
    }

    const Node* scan_root = scene_root;
    if (scan_root == nullptr && owner_node != nullptr) {
        scan_root = owner_node;
        while (scan_root->GetParent() != nullptr) {
            scan_root = scan_root->GetParent();
        }
    }

    SceneInstanceOverrideTarget override_target;
    if (owner_node != nullptr && !owner_property.empty()) {
        override_target = Node::ResolvePropertyOverrideTarget(const_cast<Node*>(owner_node), scan_root);
        if (override_target.IsValid()) {
            PropertyOverride record;
            const bool has_applied_override =
                    override_target.instance_root->TryGetPropertyOverrideRecord(
                            override_target.target_path,
                            owner_property,
                            &record) &&
                    record.status == PropertyOverrideStatus::Applied;
            if (!has_applied_override) {
                info.is_shared = true;
                info.is_inherited_without_override = true;
                info.reason = "Inherited resource from scene instance — click Make Unique to create an independent override before editing sub-properties.";
                return info;
            }

            std::unordered_set<const PackedScene*> visited_scenes;
            std::unordered_set<const Resource*> visited_resources;
            if (PackedSceneReferencesResource(
                        override_target.instance_root->GetSceneInstance(),
                        resource,
                        visited_scenes,
                        visited_resources)) {
                info.is_shared = true;
                info.is_referenced_by_source_scene = true;
                info.reason = "Resource is still shared with the source scene asset — click Make Unique before editing sub-properties.";
                return info;
            }
        }
    }

    if (scan_root != nullptr) {
        std::unordered_set<const PackedScene*> visited_scenes;
        std::unordered_set<const Resource*> visited_resources;
        if (SubtreePackedScenesReferenceResource(scan_root, resource, visited_scenes, visited_resources)) {
            info.is_shared = true;
            info.is_referenced_by_source_scene = true;
            info.reason = "Resource is still shared with the source scene asset — click Make Unique before editing sub-properties.";
            return info;
        }
    }

    if (resource->IsBuiltIn() && resource->IsCachedInResourceCache()) {
        info.is_shared = true;
        info.is_referenced_by_source_scene = true;
        info.reason = "Resource is still shared with a cached source asset — click Make Unique before editing sub-properties.";
        return info;
    }

    {
        std::vector<Ref<PackedScene>> retained_scenes;
        if (command_stack != nullptr) {
            command_stack->CollectReferencedPackedScenes(&retained_scenes);
        } else if (Editor* editor = Editor::GetInstanceOrNull();
                   editor != nullptr && editor->GetEngineContext() != nullptr) {
            editor->GetEngineContext()->CollectCommandReferencedPackedScenes(&retained_scenes);
        }
        if (!retained_scenes.empty()) {
            std::unordered_set<const PackedScene*> visited_scenes;
            std::unordered_set<const Resource*> visited_resources;
            for (const Ref<PackedScene>& retained_scene : retained_scenes) {
                if (PackedSceneReferencesResource(
                            retained_scene, resource, visited_scenes, visited_resources)) {
                    info.is_shared = true;
                    info.is_referenced_by_source_scene = true;
                    info.reason = "Resource is still referenced by a source scene in undo history — click Make Unique before editing sub-properties.";
                    return info;
                }
            }
        }
    }

    if (scan_root != nullptr) {
        const bool has_skip_slot = (owner_node != nullptr && !owner_property.empty());
        const LogicalResourceSlot skip_slot = has_skip_slot
                                                      ? LogicalResourceSlot{owner_node, {}, owner_property}
                                                      : LogicalResourceSlot{};
        const std::size_t threshold = has_skip_slot ? 1u : 2u;
        std::unordered_set<LogicalResourceSlot, LogicalResourceSlotHash> scanned_root_slots;
        std::size_t occurrence_count = 0;
        if (ScanSubtreeForOtherResourceReferences(
                    scan_root,
                    resource,
                    has_skip_slot,
                    skip_slot,
                    scanned_root_slots,
                    occurrence_count,
                    threshold)) {
            info.is_shared = true;
            info.is_referenced_elsewhere_in_scene = true;
            info.reason = "Shared built-in resource (referenced by multiple nodes or properties in this scene) — click Make Unique before editing sub-properties.";
            return info;
        }
    }

    return info;
}

ResourceSharingInfo EditorPropertyResource::InspectRuntimeResourceSharing(
        const Resource* resource,
        const Editor* editor) {
    ResourceSharingInfo info;
    if (resource == nullptr) {
        return info;
    }

    if (!resource->IsBuiltIn()) {
        info.is_shared = true;
        info.is_external = true;
        info.reason = "External resource (" + resource->GetPath() + ") is read-only during Play Mode.";
        return info;
    }

    const bool isolated_runtime_resource =
            editor != nullptr ? editor->IsRuntimeObject(resource) : resource->ShouldCloneForRuntimeScene();
    if (!isolated_runtime_resource) {
        info.is_shared = true;
        info.reason = "Shared runtime asset is read-only during Play Mode to avoid mutating the edited scene.";
        return info;
    }

    if (editor != nullptr && editor->IsScenePlaySessionRunning()) {
        if (const Node* runtime_root = editor->GetActiveSceneRoot(); runtime_root != nullptr) {
            std::unordered_set<LogicalResourceSlot, LogicalResourceSlotHash> scanned_root_slots;
            std::size_t occurrence_count = 0;
            if (ScanSubtreeForOtherResourceReferences(
                        runtime_root,
                        resource,
                        false,
                        {},
                        scanned_root_slots,
                        occurrence_count,
                        2u)) {
                info.is_shared = true;
                info.is_referenced_elsewhere_in_scene = true;
                info.reason = "Shared runtime resource (referenced by multiple slots in the runtime scene) — click Make Unique before editing sub-properties.";
            }
        }
    }
    return info;
}

bool EditorPropertyResource::CanMakeUnique(const PropertyDataModel* property_data_model) {
    if (property_data_model == nullptr ||
        property_data_model->IsPropertyReadOnly() ||
        IsNodeScriptProperty(const_cast<PropertyDataModel*>(property_data_model))) {
        return false;
    }

    for (std::size_t i = 0; i < property_data_model->GetTargetCount(); ++i) {
        if (property_data_model->IsTargetReadOnly(i)) {
            continue;
        }
        const Ref<Resource> current = GetResourceRef(property_data_model->GetValueForTarget(i));
        if (!current.IsValid()) {
            continue;
        }
        if (dynamic_pointer_cast<PackedScene>(current).IsValid() ||
            dynamic_pointer_cast<PythonScript>(current).IsValid()) {
            continue;
        }
        return true;
    }
    return false;
}

bool EditorPropertyResource::MakeUnique(PropertyDataModel* property_data_model) {
    if (!CanMakeUnique(property_data_model)) {
        return false;
    }

    if (property_data_model->IsMultiTarget()) {
        const Type prop_type = property_data_model->GetValueType();
        std::unordered_set<ObjectID> all_created_ids;
        const bool ok = property_data_model->ApplyPerTargetValues(
                [&](std::size_t target_index, Variant* out_value) -> PropertyTargetApplyDecision {
                    const Ref<Resource> current = GetResourceRef(
                            property_data_model->GetValueForTarget(target_index));
                    if (!current.IsValid() ||
                        dynamic_pointer_cast<PackedScene>(current).IsValid() ||
                        dynamic_pointer_cast<PythonScript>(current).IsValid()) {
                        return PropertyTargetApplyDecision::Skip;
                    }
                    const bool runtime_target = property_data_model->IsTargetRuntime(target_index);
                    std::unordered_set<ObjectID> created_ids;
                    Ref<Resource> unique_copy = runtime_target
                            ? current->CloneCollectingCreatedIds(true, &created_ids)
                            : current->Clone(true);
                    if (!unique_copy.IsValid()) {
                        return PropertyTargetApplyDecision::Abort;
                    }
                    Variant v(unique_copy);
                    if (v.get_type() != prop_type && !v.convert(prop_type)) {
                        return PropertyTargetApplyDecision::Abort;
                    }
                    if (runtime_target) {
                        all_created_ids.insert(created_ids.begin(), created_ids.end());
                    }
                    *out_value = std::move(v);
                    return PropertyTargetApplyDecision::Write;
                },
                fmt::format("Make Unique {} ({} nodes)",
                            property_data_model->GetPropertyName(),
                            property_data_model->GetTargetCount()),
                false,
                0);
        if (ok && !all_created_ids.empty()) {
            if (Editor* editor = Editor::GetInstanceOrNull(); editor != nullptr) {
                for (const ObjectID created_id : all_created_ids) {
                    if (const auto* res = Object::PointerCastTo<Resource>(ObjectDB::GetInstance(created_id))) {
                        editor->RegisterRuntimeResource(res);
                    }
                }
            }
        }
        return ok;
    }

    const Ref<Resource> current = GetResourceRef(property_data_model->GetValue());
    if (!current.IsValid()) {
        return false;
    }

    const bool runtime_target = property_data_model->IsRuntimeTarget();
    std::unordered_set<ObjectID> created_ids;
    Ref<Resource> unique_copy = runtime_target
                                        ? current->CloneCollectingCreatedIds(true, &created_ids)
                                        : current->Clone(true);
    if (!unique_copy.IsValid()) {
        LOG_ERROR("Make Unique failed: could not clone resource '{}'.", current->GetType().get_name().data());
        return false;
    }

    if (!AssignResourceVariant(property_data_model, Variant(unique_copy), false)) {
        return false;
    }

    if (runtime_target) {
        if (Editor* editor = Editor::GetInstanceOrNull(); editor != nullptr) {
            for (const ObjectID created_id : created_ids) {
                if (const auto* res = Object::PointerCastTo<Resource>(ObjectDB::GetInstance(created_id))) {
                    editor->RegisterRuntimeResource(res);
                }
            }
        }
    }
    return true;
}

bool EditorPropertyResource::ClearResource(PropertyDataModel* property_data_model) {
    if (property_data_model == nullptr ||
        property_data_model->IsPropertyReadOnly() ||
        IsNodeScriptProperty(property_data_model)) {
        return false;
    }

    bool any_non_null = false;
    for (std::size_t i = 0; i < property_data_model->GetTargetCount(); ++i) {
        if (!property_data_model->IsTargetReadOnly(i) &&
            GetResourceRef(property_data_model->GetValueForTarget(i)).IsValid()) {
            any_non_null = true;
            break;
        }
    }
    if (!any_non_null) {
        return false;
    }

    if (property_data_model->IsMultiTarget()) {
        Variant empty_ref(Ref<Resource>{});
        const Type prop_type = property_data_model->GetValueType();
        if (empty_ref.get_type() != prop_type && !empty_ref.convert(prop_type)) {
            return false;
        }
        return property_data_model->ApplyPerTargetValues(
                [&](std::size_t target_index, Variant* out_value) -> PropertyTargetApplyDecision {
                    if (!GetResourceRef(property_data_model->GetValueForTarget(target_index)).IsValid()) {
                        return PropertyTargetApplyDecision::Skip;
                    }
                    *out_value = empty_ref;
                    return PropertyTargetApplyDecision::Write;
                },
                fmt::format("Clear {} ({} nodes)",
                            property_data_model->GetPropertyName(),
                            property_data_model->GetTargetCount()),
                false,
                0);
    }

    return AssignResourceVariant(property_data_model, Variant(Ref<Resource>()), false);
}

void EditorPropertyResource::OnImGuiContent() {
    const bool mixed = property_data_model_->HasMixedValues();
    Ref<Resource> resource = GetResourceRef(property_data_model_->GetValue());
    const float dropdown_width = ImGui::GetFrameHeight();
    const float available_width = GetAvailableResourceSlotWidth();
    const float slot_width = std::max(1.0f,
                                      available_width -
                                      dropdown_width -
                                      ImGui::GetStyle().ItemSpacing.x);

    std::string slot_label;
    if (mixed) {
        slot_label = "— (mixed)";
    } else if (!resource.IsValid()) {
        slot_label = "<empty>";
    } else {
        slot_label = std::string(GetTypeIcon(resource->GetType())) + "  " +
                     resource->GetType().get_name().data();

        const std::string path = resource->GetPath();
        if (!path.empty()) {
            slot_label += "  ";
            slot_label += path;
        }
    }

    DrawClippedResourceSlot(slot_label.c_str(), {slot_width, ImGui::GetFrameHeight()});
    if ((mixed || resource.IsValid()) &&
        ImGui::IsItemHovered(ImGuiHoveredFlags_DelayNormal | ImGuiHoveredFlags_NoSharedDelay)) {
        ImGui::BeginTooltip();
        ImGui::TextUnformatted(slot_label.c_str());
        ImGui::EndTooltip();
    }
    ImGui::SameLine();
    if (ImGui::Button(ICON_MDI_MENU_DOWN, {dropdown_width, ImGui::GetFrameHeight()})) {
        ImGui::OpenPopup("ResourceMenu");
    }
    DrawResourceMenu(property_data_model_);
}

void EditorPropertyResource::End() {
    Ref<Resource> resource = GetResourceRef(property_data_model_->GetValue());

    EditorBuiltInProperty::End();

    if (property_data_model_->IsMultiTarget()) {
        ClearNestedEditorCache();
        return;
    }

    if (!resource.IsValid()) {
        ClearNestedEditorCache();
        return;
    }

    auto& context = GetResourceInspectorContext();
    const bool root_call = (context.depth == 0);
    const Node* prev_scene_root = context.scene_root;
    const bool prev_runtime_mode = context.runtime_mode;

    Object* owner_object = property_data_model_->GetVariantCache().object;
    const Node* owner_node = owner_object != nullptr ? Object::PointerCastTo<Node>(owner_object) : nullptr;
    Editor* editor = Editor::GetInstanceOrNull();
    if (root_call) {
        context.runtime_mode =
                property_data_model_->IsRuntimeTarget() ||
                (owner_object != nullptr && editor != nullptr && editor->IsRuntimeObject(owner_object));
        context.scene_root = (editor != nullptr && !context.runtime_mode) ? editor->GetEditedSceneRoot() : nullptr;
    }

    ResourceSharingInfo sharing;
    if (!context.runtime_mode) {
        sharing = InspectResourceSharing(
                resource.Get(),
                owner_node,
                property_data_model_->GetPropertyName(),
                context.scene_root);
        if (!sharing.is_shared && context.scene_root == nullptr && owner_node == nullptr) {
            if (const auto* owner_resource = Object::PointerCastTo<Resource>(owner_object);
                owner_resource != nullptr) {
                std::unordered_set<const Resource*> active_stack;
                std::size_t occurrence_count = 0;
                CountResourceOccurrencesInTree(
                        owner_resource, resource.Get(), active_stack, occurrence_count, 2u);
                if (occurrence_count >= 2u) {
                    sharing.is_shared = true;
                    sharing.is_referenced_elsewhere_in_scene = true;
                    sharing.reason =
                            "Shared built-in resource (referenced by multiple properties) — click Make Unique before editing sub-properties.";
                }
            }
        }
    } else {
        sharing = InspectRuntimeResourceSharing(resource.Get(), editor);
    }

    ImGui::PushID(this);
    RenderNestedResourceInspector(resource.Get(), sharing);
    ImGui::PopID();

    if (root_call) {
        context.scene_root = prev_scene_root;
        context.runtime_mode = prev_runtime_mode;
    }
}

} // namespace gobot
