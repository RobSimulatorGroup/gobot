/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * This file is created by Qiqi Wu, 23-3-28
 * SPDX-License-Identifier: Apache-2.0
 */

#include "gobot/editor/property_inspector/editor_inspector.hpp"
#include "gobot/editor/property_inspector/editor_property.hpp"
#include "gobot/error_macros.hpp"
#include "gobot/editor/property_inspector/editor_property_primitives.hpp"
#include "gobot/editor/property_inspector/editor_property_math.hpp"
#include "gobot/editor/property_inspector/editor_property_resource.hpp"
#include "gobot/editor/property_inspector/editor_property_container.hpp"
#include "gobot/editor/imgui/type_icons.hpp"
#include "gobot/editor/editor.hpp"
#include "gobot/core/io/python_script.hpp"
#include "gobot/main/engine_context.hpp"
#include "gobot/scene/node.hpp"
#include "gobot/scene/node_3d.hpp"
#include "gobot/scene/scene_command.hpp"
#include "gobot/type_categroy.hpp"
#include "imgui_stdlib.h"
#include "imgui_extension/icon_fonts/icons_material_design_icons.h"
#include "imgui.h"
#include "imgui_internal.h"

#include <algorithm>
#include <cctype>
#include <set>
#include <string>
#include <string_view>


namespace gobot {

namespace {

bool IsEditorVisibleProperty(const Property& property) {
    PropertyInfo property_info;
    auto property_metadata = property.get_metadata(PROPERTY_INFO_KEY);
    if (property_metadata.is_valid()) {
        property_info = property_metadata.get_value<PropertyInfo>();
    }

    USING_ENUM_BITWISE_OPERATORS;
    return static_cast<bool>(property_info.usage & PropertyUsageFlags::Editor);
}

bool ContainsPropertyFilterCaseInsensitive(std::string_view text, std::string_view query) {
    if (query.empty()) {
        return true;
    }
    std::string lower_text;
    lower_text.reserve(text.size());
    for (unsigned char ch : text) {
        lower_text.push_back(static_cast<char>(std::tolower(ch)));
    }
    std::string lower_query;
    lower_query.reserve(query.size());
    for (unsigned char ch : query) {
        lower_query.push_back(static_cast<char>(std::tolower(ch)));
    }
    return lower_text.find(lower_query) != std::string::npos;
}

bool ShouldHidePropertyInInspector(const Type& owner_type, const Property& property) {
    const std::string property_name = property.get_name().data();
    if (owner_type == Type::get<PythonScript>() &&
            (property_name == "source_code" || property_name == "resource_name")) {
        return true;
    }
    if (owner_type == Type::get<Node>() && property_name == "scene_instance") {
        return true;
    }
    return false;
}

void DrawInspectorTypeHeader(const Type& type, const ImVec2& min, const ImVec2& max) {
    const auto name_view = type.get_name();
    const std::string type_name(name_view.data(), name_view.size());
    const ImGuiStyle& style = ImGui::GetStyle();
    const float icon_size = ImGui::GetTextLineHeight();
    ImDrawList* draw_list = ImGui::GetWindowDrawList();
    draw_list->AddRectFilled(min, max, ImGui::GetColorU32(ImGuiCol_Header), style.FrameRounding);

    ImGui::SetCursorScreenPos({
            min.x + style.FramePadding.x * 2.0f,
            min.y + (max.y - min.y - icon_size) * 0.5f
    });

    ImGui::AlignTextToFramePadding();
    DrawEditorIcon(GetTypeEditorIcon(type), {icon_size, icon_size});
    const bool icon_hovered = ImGui::IsItemHovered(ImGuiHoveredFlags_DelayNormal | ImGuiHoveredFlags_NoSharedDelay);

    ImGui::SameLine();
    ImGui::TextUnformatted(type_name.c_str());
    const bool label_hovered = ImGui::IsItemHovered(ImGuiHoveredFlags_DelayNormal | ImGuiHoveredFlags_NoSharedDelay);

    if (icon_hovered || label_hovered) {
        ImGui::BeginTooltip();
        ImGui::Text("Type group: %s", type_name.c_str());
        ImGui::TextUnformatted("Editor-visible properties declared by this type.");
        ImGui::EndTooltip();
    }
}

} // namespace

EditorInspectorGroup::EditorInspectorGroup(std::string group_name, bool default_open)
    : group_name_(std::move(group_name)),
      default_open_(default_open) {
}

bool EditorInspectorGroup::IsEffectivelyVisible() const {
    if (!filtered_visible_) {
        return false;
    }
    for (std::size_t i = 0; i < GetChildCount(); ++i) {
        const Node* child = GetChild(static_cast<int>(i));
        const auto* property_editor = dynamic_cast<const EditorProperty*>(child);
        if (property_editor == nullptr || property_editor->IsEffectivelyVisible()) {
            return true;
        }
    }
    return false;
}

bool EditorInspectorGroup::Begin() {
    tree_open_ = false;
    if (!IsEffectivelyVisible()) {
        return false;
    }

    ImGuiTreeNodeFlags flags = ImGuiTreeNodeFlags_Framed |
                               ImGuiTreeNodeFlags_SpanAvailWidth |
                               ImGuiTreeNodeFlags_FramePadding;
    if (default_open_) {
        flags |= ImGuiTreeNodeFlags_DefaultOpen;
    }
    if (force_open_for_filter_) {
        ImGui::SetNextItemOpen(true, ImGuiCond_Always);
    }

    const std::string header_id = fmt::format("{}##InspectorGroup_{}", group_name_, fmt::ptr(this));
    tree_open_ = ImGui::TreeNodeEx(header_id.c_str(), flags);
    if (!tree_open_) {
        return false;
    }

    ImGuiNode::Begin();
    ImGui::Indent(ImGui::GetStyle().IndentSpacing * 0.5f);
    return true;
}

void EditorInspectorGroup::End() {
    if (!tree_open_) {
        return;
    }
    ImGui::Unindent(ImGui::GetStyle().IndentSpacing * 0.5f);
    ImGui::TreePop();
    tree_open_ = false;
    ImGuiNode::End();
}

EditorInspectorSection::EditorInspectorSection(Type type)
    : type_(type) {
}

bool EditorInspectorSection::IsFilteredVisible() const {
    return IsEffectivelyVisible();
}

bool EditorInspectorSection::IsEffectivelyVisible() const {
    if (!filtered_visible_) {
        return false;
    }
    for (std::size_t i = 0; i < GetChildCount(); ++i) {
        const Node* child = GetChild(static_cast<int>(i));
        if (const auto* group = Object::PointerCastTo<EditorInspectorGroup>(const_cast<Node*>(child))) {
            if (group->IsEffectivelyVisible()) {
                return true;
            }
            continue;
        }
        if (const auto* property_editor = dynamic_cast<const EditorProperty*>(child)) {
            if (property_editor->IsEffectivelyVisible()) {
                return true;
            }
            continue;
        }
        return true;
    }
    return false;
}

bool EditorInspectorSection::Begin() {
    if (!IsEffectivelyVisible()) {
        return false;
    }
    const float header_height = ImGui::GetFrameHeight();
    const float header_width = ImGui::GetContentRegionAvail().x;
    ImGui::Dummy({header_width, header_height});
    const ImVec2 header_min = ImGui::GetItemRectMin();
    const ImVec2 header_max = ImGui::GetItemRectMax();
    DrawInspectorTypeHeader(type_, header_min, header_max);
    ImGui::SetCursorScreenPos({header_min.x, header_max.y});

    ImGuiNode::Begin();
    ImGui::Indent(ImGui::GetStyle().IndentSpacing);
    return true;
}

void EditorInspectorSection::End() {
    ImGui::Unindent(ImGui::GetStyle().IndentSpacing);
    ImGuiNode::End();
}

Ref<EditorInspectorPlugin> EditorInspector::s_inspector_plugins[MAX_PLUGINS];
int EditorInspector::s_inspector_plugin_count = 0;

EditorInspector::EditorInspector(Variant& variant)
    : cache_(variant)
{
    default_property_values_ = PropertyDataModel::CollectDefaultPropertyValues(cache_.type);
    default_values_by_type_.emplace(cache_.type, default_property_values_);

    // check variant has name
    auto name_property = cache_.type.get_property("name");
    if (name_property.is_valid()) {
        property_name_ = new PropertyDataModel(cache_, name_property, &default_property_values_);
    }

    BuildCommonPropertiesAndEditors();
}

EditorInspector::EditorInspector(std::vector<Variant> variants)
    : owned_variants_(std::move(variants)),
      cache_(owned_variants_.front())
{
    target_caches_.reserve(owned_variants_.size());
    for (Variant& v : owned_variants_) {
        auto target_cache = std::make_unique<VariantCache>(v);
        if (!default_values_by_type_.contains(target_cache->type)) {
            default_values_by_type_.emplace(
                    target_cache->type,
                    PropertyDataModel::CollectDefaultPropertyValues(target_cache->type));
        }
        target_caches_.push_back(std::move(target_cache));
    }

    if (const auto it = default_values_by_type_.find(cache_.type); it != default_values_by_type_.end()) {
        default_property_values_ = it->second;
    }

    if (!IsMultiTarget()) {
        auto name_property = cache_.type.get_property("name");
        if (name_property.is_valid()) {
            property_name_ = new PropertyDataModel(cache_, name_property, &default_property_values_);
        }
    }

    BuildCommonPropertiesAndEditors();
}

void EditorInspector::BuildCommonPropertiesAndEditors() {
    auto build_chain = [](const Type& type) {
        std::vector<Type> chain;
        for (const auto& base : type.get_base_classes()) {
            chain.emplace_back(base);
        }
        chain.emplace_back(type);
        std::reverse(chain.begin(), chain.end());
        return chain;
    };

    inheritance_chain_ = build_chain(cache_.type);
    if (IsMultiTarget()) {
        for (std::size_t i = 1; i < target_caches_.size(); ++i) {
            const auto other_chain = build_chain(target_caches_[i]->type);
            std::vector<Type> intersection;
            for (const auto& candidate : inheritance_chain_) {
                if (std::find(other_chain.begin(), other_chain.end(), candidate) != other_chain.end()) {
                    intersection.push_back(candidate);
                }
            }
            inheritance_chain_ = std::move(intersection);
        }
    }

    auto name_property = cache_.type.get_property("name");
    for (const auto& type : inheritance_chain_) {
        properties_map_.insert({type, {}});
        std::set<std::string> property_names;
        for (const auto& property : type.get_properties(rttr::filter_item::public_access |
                                                        rttr::filter_item::declared_only |
                                                        rttr::filter_item::static_item |
                                                        rttr::filter_item::instance_item)) {
            const std::string property_name = property.get_name().data();
            if (property_names.contains(property_name)) {
                continue;
            }
            property_names.insert(property_name);
            if (property_name == "name" || property == name_property) {
                continue;
            }
            if (!IsEditorVisibleProperty(property)) {
                continue;
            }
            if (ShouldHidePropertyInInspector(type, property)) {
                continue;
            }
            properties_map_.at(type).emplace_back(property);
        }
    }

#ifdef GOBOT_DEBUG
    PrintAllProperties();
#endif

    InitializeEditors();
}

EditorInspector::~EditorInspector() {
    delete property_name_;
}

void EditorInspector::PrintAllProperties() {
    for (const auto& type : inheritance_chain_) {
        LOG_INFO("Type: {}", type.get_name().data());
        for (const auto& prop : properties_map_.at(type)) {
            LOG_ERROR("-- {}", prop.get_name().data());
        }
    }
}

void EditorInspector::InitializeEditors() {
    if (s_inspector_plugin_count == 0) {
        return;
    }

    std::vector<Ref<EditorInspectorPlugin>> valid_plugins;

    for (int i = s_inspector_plugin_count - 1; i >= 0; i--) { //start by last, so lastly added can override newly added
        if (!s_inspector_plugins[i]->CanHandle(cache_)) {
            continue;
        }
        valid_plugins.push_back(s_inspector_plugins[i]);
    }

    for (const auto& type: inheritance_chain_) {
        if (properties_map_.at(type).empty()) {
            continue;
        }

        auto* section = Object::New<EditorInspectorSection>(type);
        AddChild(section);

        std::unordered_map<std::string, EditorInspectorGroup*> groups_by_name;
        for (const auto& prop : properties_map_.at(type)) {
            PropertyInfo prop_info;
            if (const Variant meta = prop.get_metadata(PROPERTY_INFO_KEY); meta.is_valid()) {
                prop_info = meta.get_value<PropertyInfo>();
            }

            Node* target_container = section;
            if (!prop_info.group.empty()) {
                auto group_it = groups_by_name.find(prop_info.group);
                if (group_it == groups_by_name.end()) {
                    auto* group_node = Object::New<EditorInspectorGroup>(
                            prop_info.group, prop_info.group_default_open);
                    section->AddChild(group_node);
                    group_it = groups_by_name.emplace(prop_info.group, group_node).first;
                }
                target_container = group_it->second;
            }

            std::vector<VariantCache*> multi_targets;
            if (IsMultiTarget()) {
                multi_targets.reserve(target_caches_.size());
                for (const auto& tc : target_caches_) {
                    multi_targets.push_back(tc.get());
                }
            }

            for (Ref<EditorInspectorPlugin> &valid_plugin : valid_plugins) {
                std::unique_ptr<PropertyDataModel> model = IsMultiTarget()
                        ? std::make_unique<PropertyDataModel>(multi_targets, prop, &default_values_by_type_)
                        : std::make_unique<PropertyDataModel>(cache_, prop, &default_property_values_);
                bool exclusive = valid_plugin->ParseProperty(std::move(model));
                for (const auto& editor : valid_plugin->GetAddEditors()) {
                    target_container->AddChild(editor);
                }
                valid_plugin->GetAddEditors().clear();
                if (exclusive) {
                    break;
                }
            }
        }
    }

    SetPropertyFilter(property_filter_);
}

void EditorInspector::SetPropertyFilter(const std::string& filter_text) {
    property_filter_ = filter_text;
    const bool has_filter = !property_filter_.empty();
    for (std::size_t i = 0; i < GetChildCount(); ++i) {
        auto* section = Object::PointerCastTo<EditorInspectorSection>(GetChild(static_cast<int>(i)));
        if (section == nullptr) {
            continue;
        }
        for (std::size_t j = 0; j < section->GetChildCount(); ++j) {
            Node* child = section->GetChild(static_cast<int>(j));
            if (auto* group = Object::PointerCastTo<EditorInspectorGroup>(child)) {
                const bool group_name_matches =
                        has_filter &&
                        ContainsPropertyFilterCaseInsensitive(group->GetGroupName(), property_filter_);
                for (std::size_t k = 0; k < group->GetChildCount(); ++k) {
                    Node* group_child = group->GetChild(static_cast<int>(k));
                    auto* property_editor = dynamic_cast<EditorProperty*>(group_child);
                    if (property_editor == nullptr) {
                        continue;
                    }
                    const bool matches =
                            !has_filter ||
                            group_name_matches ||
                            ContainsPropertyFilterCaseInsensitive(
                                    property_editor->GetPropertyName(), property_filter_) ||
                            ContainsPropertyFilterCaseInsensitive(
                                    property_editor->GetPropertyDisplayName(), property_filter_);
                    property_editor->SetFilteredVisible(matches);
                }
                group->SetFilteredVisible(true);
                group->SetForceOpenForFilter(has_filter);
                continue;
            }
            auto* property_editor = dynamic_cast<EditorProperty*>(child);
            if (property_editor == nullptr) {
                continue;
            }
            const bool matches =
                    !has_filter ||
                    ContainsPropertyFilterCaseInsensitive(
                            property_editor->GetPropertyName(), property_filter_) ||
                    ContainsPropertyFilterCaseInsensitive(
                            property_editor->GetPropertyDisplayName(), property_filter_);
            property_editor->SetFilteredVisible(matches);
        }
        section->SetFilteredVisible(true);
    }
}

std::vector<std::string> EditorInspector::GetVisiblePropertyNames() const {
    std::vector<std::string> names;
    for (std::size_t i = 0; i < GetChildCount(); ++i) {
        auto* section = Object::PointerCastTo<EditorInspectorSection>(GetChild(static_cast<int>(i)));
        if (section == nullptr || !section->IsEffectivelyVisible()) {
            continue;
        }
        for (std::size_t j = 0; j < section->GetChildCount(); ++j) {
            const Node* child = section->GetChild(static_cast<int>(j));
            if (const auto* group = Object::PointerCastTo<EditorInspectorGroup>(const_cast<Node*>(child))) {
                if (!group->IsEffectivelyVisible()) {
                    continue;
                }
                for (std::size_t k = 0; k < group->GetChildCount(); ++k) {
                    const auto* property_editor = dynamic_cast<const EditorProperty*>(
                            group->GetChild(static_cast<int>(k)));
                    if (property_editor != nullptr && property_editor->IsEffectivelyVisible()) {
                        names.push_back(property_editor->GetPropertyName());
                    }
                }
                continue;
            }
            const auto* property_editor = dynamic_cast<const EditorProperty*>(child);
            if (property_editor != nullptr && property_editor->IsEffectivelyVisible()) {
                names.push_back(property_editor->GetPropertyName());
            }
        }
    }
    return names;
}

std::vector<std::string> EditorInspector::GetVisibleSectionNames() const {
    std::vector<std::string> names;
    for (std::size_t i = 0; i < GetChildCount(); ++i) {
        auto* section = Object::PointerCastTo<EditorInspectorSection>(GetChild(static_cast<int>(i)));
        if (section != nullptr && section->IsEffectivelyVisible()) {
            const auto name_view = section->GetSectionType().get_name();
            names.emplace_back(name_view.data(), name_view.size());
        }
    }
    return names;
}

std::vector<std::string> EditorInspector::GetVisibleGroupNames() const {
    std::vector<std::string> names;
    for (std::size_t i = 0; i < GetChildCount(); ++i) {
        auto* section = Object::PointerCastTo<EditorInspectorSection>(GetChild(static_cast<int>(i)));
        if (section == nullptr || !section->IsEffectivelyVisible()) {
            continue;
        }
        for (std::size_t j = 0; j < section->GetChildCount(); ++j) {
            const auto* group = Object::PointerCastTo<EditorInspectorGroup>(
                    section->GetChild(static_cast<int>(j)));
            if (group != nullptr && group->IsEffectivelyVisible()) {
                names.push_back(group->GetGroupName());
            }
        }
    }
    return names;
}


void EditorInspector::AddInspectorPlugin(const Ref<EditorInspectorPlugin> &plugin) {
    ERR_FAIL_COND(s_inspector_plugin_count == MAX_PLUGINS);

    for (int i = 0; i < s_inspector_plugin_count; i++) {
        if (s_inspector_plugins[i] == plugin) {
            return; //already exists
        }
    }
    s_inspector_plugins[s_inspector_plugin_count++] = plugin;
}

void EditorInspector::RemoveInspectorPlugin(const Ref<EditorInspectorPlugin> &plugin) {
    ERR_FAIL_COND(s_inspector_plugin_count == MAX_PLUGINS);

    int idx = -1;
    for (int i = 0; i < s_inspector_plugin_count; i++) {
        if (s_inspector_plugins[i] == plugin) {
            idx = i;
            break;
        }
    }

    ERR_FAIL_COND_MSG(idx == -1, "Trying to remove nonexistent inspector plugin.");
    for (int i = idx; i < s_inspector_plugin_count - 1; i++) {
        s_inspector_plugins[i] = s_inspector_plugins[i + 1];
    }
    s_inspector_plugins[s_inspector_plugin_count - 1] = Ref<EditorInspectorPlugin>();

    s_inspector_plugin_count--;
}

void EditorInspector::CleanupPlugins() {
    for (int i = 0; i < s_inspector_plugin_count; i++) {
        s_inspector_plugins[i].Reset();
    }
    s_inspector_plugin_count = 0;
}

bool EditorInspector::Begin() {
    ImGui::BeginChild(fmt::format("##{}", fmt::ptr(this)).c_str());
    return true;
}

void EditorInspector::End() {
    ImGui::EndChild();
}

VariantCache& EditorInspector::GetVariantCache() {
    return cache_;
}

PropertyDataModel* EditorInspector::GetNameProperty() {
    return property_name_;
}

void EditorInspector::OnImGuiContent() {
    DrawOverrideWarningsSection();
}

std::vector<OverrideWarningEntry> EditorInspector::CollectOverrideWarnings(
        const Node* node,
        const Node* scene_root) {
    std::vector<OverrideWarningEntry> warnings;
    if (node == nullptr ||
        !node->GetSceneInstance().IsValid() ||
        Node::IsInheritedSceneInstanceNode(node, scene_root)) {
        return warnings;
    }

    for (const auto& entry : node->GetPropertyOverrides()) {
        if (entry.status == PropertyOverrideStatus::Applied) {
            continue;
        }
        OverrideWarningEntry item;
        item.target = entry.target;
        item.property = entry.property;
        item.status = entry.status;
        if (entry.value.is_valid()) {
            item.value_preview = PropertyDataModel::FormatVariantPreview(entry.value, 48);
            item.full_value_text = PropertyDataModel::FormatVariantPreview(entry.value, 256);
        } else if (entry.raw_json.has_value()) {
            item.full_value_text = entry.raw_json->dump();
            item.value_preview = item.full_value_text.size() > 48
                    ? item.full_value_text.substr(0, 45) + "..."
                    : item.full_value_text;
        } else {
            item.value_preview = "<empty>";
            item.full_value_text = "<empty>";
        }
        warnings.push_back(std::move(item));
    }
    return warnings;
}

std::vector<OverrideRebindCandidate> EditorInspector::CollectRebindCandidates(
        const Node* instance_root,
        const PropertyOverride& source_record,
        bool include_different_property_names) {
    std::vector<OverrideRebindCandidate> candidates;
    if (instance_root == nullptr ||
        !instance_root->GetSceneInstance().IsValid() ||
        Node::IsInheritedSceneInstanceNode(instance_root)) {
        return candidates;
    }

    NodePath normalized_old_target;
    const bool has_old_target = PackedScene::NormalizeOverrideTarget(source_record.target, &normalized_old_target);

    auto collect_from_node = [&](const Node* candidate_node, const auto& self_ref) -> void {
        if (candidate_node == nullptr) {
            return;
        }
        if (Node::FindOwningSceneInstance(candidate_node, instance_root) != instance_root) {
            return;
        }

        NodePath rel_path(".");
        if (candidate_node != instance_root) {
            if (!PackedScene::NormalizeOverrideTarget(instance_root->GetPathTo(candidate_node), &rel_path)) {
                return;
            }
        }

        const Type node_type = Object::GetDerivedTypeByInstance(Instance(const_cast<Node*>(candidate_node)));
        const std::string node_type_name = node_type.get_name().to_string();

        auto try_add_property = [&](const Property& prop) {
            if (!prop.is_valid() || prop.is_readonly()) {
                return;
            }
            const std::string prop_name = prop.get_name().to_string();
            if (prop_name == "name") {
                return;
            }
            if (has_old_target &&
                source_record.status == PropertyOverrideStatus::Rejected &&
                rel_path == normalized_old_target &&
                prop_name == source_record.property) {
                return;
            }
            PropertyInfo prop_info;
            if (const Variant meta = prop.get_metadata(PROPERTY_INFO_KEY); meta.is_valid()) {
                prop_info = meta.get_value<PropertyInfo>();
            }
            USING_ENUM_BITWISE_OPERATORS;
            if (!static_cast<bool>(prop_info.usage & PropertyUsageFlags::Storage) ||
                !prop_info.instance_overridable) {
                return;
            }
            if (!candidate_node->CanEditProperty(prop_name)) {
                return;
            }
            if (!PackedScene::ResolvePropertyOverrideValueForTarget(
                        candidate_node,
                        prop_name,
                        source_record,
                        nullptr,
                        nullptr)) {
                return;
            }

            OverrideRebindCandidate candidate;
            candidate.target = rel_path;
            candidate.node_name = candidate_node->GetName();
            candidate.node_type = node_type_name;
            candidate.property = prop_name;
            candidate.exact_property_match = (prop_name == source_record.property);
            candidates.push_back(std::move(candidate));
        };

        if (!include_different_property_names) {
            try_add_property(node_type.get_property(source_record.property));
        } else {
            std::set<std::string> seen;
            for (const auto& prop : node_type.get_properties()) {
                const std::string prop_name = prop.get_name().to_string();
                if (!seen.insert(prop_name).second) {
                    continue;
                }
                try_add_property(prop);
            }
        }

        for (std::size_t i = 0; i < candidate_node->GetChildCount(); ++i) {
            const Node* child = candidate_node->GetChild(static_cast<int>(i));
            if (child == nullptr || Node::FindOwningSceneInstance(child, instance_root) != instance_root) {
                continue;
            }
            self_ref(child, self_ref);
        }
    };

    collect_from_node(instance_root, collect_from_node);

    std::stable_sort(candidates.begin(), candidates.end(),
                     [](const OverrideRebindCandidate& a, const OverrideRebindCandidate& b) {
                         if (a.exact_property_match != b.exact_property_match) {
                             return a.exact_property_match;
                         }
                         const std::string path_a = static_cast<std::string>(a.target);
                         const std::string path_b = static_cast<std::string>(b.target);
                         if (path_a != path_b) {
                             return path_a < path_b;
                         }
                         return a.property < b.property;
                     });
    return candidates;
}

bool EditorInspector::DeleteOverrideWarning(Node* instance_root,
                                            const NodePath& target,
                                            const std::string& property,
                                            EngineContext* context) {
    if (instance_root == nullptr || !instance_root->GetSceneInstance().IsValid() || property.empty()) {
        return false;
    }
    if (context != nullptr) {
        return context->ExecuteSceneCommand(std::make_unique<ClearPropertyOverrideCommand>(
                instance_root->GetInstanceId(), target, property));
    }
    return instance_root->ClearPropertyOverride(target, property);
}

bool EditorInspector::RebindOverrideWarning(Node* instance_root,
                                            const NodePath& old_target,
                                            const std::string& old_property,
                                            const NodePath& new_target,
                                            const std::string& new_property,
                                            EngineContext* context) {
    if (instance_root == nullptr || !instance_root->GetSceneInstance().IsValid() ||
        old_property.empty() || new_property.empty()) {
        return false;
    }
    if (context != nullptr) {
        return context->ExecuteSceneCommand(std::make_unique<RebindPropertyOverrideCommand>(
                instance_root->GetInstanceId(),
                old_target,
                old_property,
                new_target,
                new_property));
    }
    RebindPropertyOverrideCommand command(
            instance_root->GetInstanceId(),
            old_target,
            old_property,
            new_target,
            new_property);
    return command.Do();
}

namespace {

std::string SuggestAvailableAttachmentName(const Node* parent, const std::string& base_name) {
    std::string seed = Node::NormalizeSerializedNodeName(base_name);
    if (seed.empty()) {
        seed = "Node";
    }
    if (parent == nullptr || parent->IsChildNameAvailable(nullptr, seed)) {
        return seed;
    }
    for (std::size_t suffix = 2; ; ++suffix) {
        std::string attempt = seed + std::to_string(suffix);
        if (parent->IsChildNameAvailable(nullptr, attempt)) {
            return attempt;
        }
    }
}

} // namespace

std::vector<UnresolvedAttachmentWarningEntry> EditorInspector::CollectUnresolvedAttachmentWarnings(
        const Node* node,
        const Node* scene_root) {
    std::vector<UnresolvedAttachmentWarningEntry> warnings;
    if (node == nullptr ||
        !node->GetSceneInstance().IsValid() ||
        Node::IsInheritedSceneInstanceNode(node, scene_root)) {
        return warnings;
    }

    for (const auto& entry : node->GetUnresolvedInstanceAttachments()) {
        UnresolvedAttachmentWarningEntry item;
        item.attachment_id = entry.id;
        item.parent_subpath = entry.parent_subpath;
        item.node_name = entry.node_name;
        item.node_type = entry.node_type;
        item.reason = entry.reason;
        if (entry.subtree.IsValid() && entry.subtree->GetState().IsValid()) {
            item.subtree_node_count = entry.subtree->GetState()->GetNodeCount();
        }
        warnings.push_back(std::move(item));
    }
    return warnings;
}

std::vector<AttachmentReattachCandidate> EditorInspector::CollectReattachParentCandidates(
        const Node* instance_root,
        const UnresolvedInstanceAttachment& attachment) {
    std::vector<AttachmentReattachCandidate> candidates;
    if (instance_root == nullptr ||
        !instance_root->GetSceneInstance().IsValid() ||
        Node::IsInheritedSceneInstanceNode(instance_root) ||
        !attachment.subtree.IsValid()) {
        return candidates;
    }

    // Instantiate a silent probe without firing OnSceneInstantiated() so we delegate
    // permission checks directly to cand->CanEditChildren(probe) without guessing node types.
    std::unique_ptr<Node, void (*)(Node*)> probe(
            attachment.subtree->InstantiateDeferred(nullptr),
            [](Node* p) {
                if (p != nullptr) {
                    Object::Delete(p);
                }
            });
    if (probe == nullptr) {
        return candidates;
    }

    NodePath normalized_original;
    const bool has_original = PackedScene::NormalizeLocalAttachmentParentSubpath(
            attachment.parent_subpath, &normalized_original);
    const std::string base_name = Node::NormalizeSerializedNodeName(attachment.node_name);

    auto collect_from_node = [&](const Node* candidate_node, const auto& self_ref) -> void {
        if (candidate_node == nullptr ||
            Node::FindOwningSceneInstance(candidate_node, instance_root) != instance_root) {
            return;
        }

        NodePath rel_path(".");
        if (candidate_node != instance_root) {
            if (!PackedScene::NormalizeLocalAttachmentParentSubpath(
                        instance_root->GetPathTo(candidate_node), &rel_path)) {
                return;
            }
        }

        if (candidate_node->CanEditChildren(probe.get())) {
            AttachmentReattachCandidate cand;
            cand.parent_subpath = rel_path;
            cand.node_name = candidate_node->GetName();
            const Type node_type = Object::GetDerivedTypeByInstance(Instance(const_cast<Node*>(candidate_node)));
            cand.node_type = node_type.get_name().to_string();
            cand.matches_original_parent = (has_original && rel_path == normalized_original);
            cand.has_name_conflict = base_name.empty() || !candidate_node->IsChildNameAvailable(nullptr, base_name);
            cand.suggested_name = SuggestAvailableAttachmentName(candidate_node, base_name);
            candidates.push_back(std::move(cand));
        }

        for (std::size_t i = 0; i < candidate_node->GetChildCount(); ++i) {
            const Node* child = candidate_node->GetChild(static_cast<int>(i));
            if (child == nullptr || Node::FindOwningSceneInstance(child, instance_root) != instance_root) {
                continue;
            }
            self_ref(child, self_ref);
        }
    };

    collect_from_node(instance_root, collect_from_node);

    std::stable_sort(candidates.begin(), candidates.end(),
                     [](const AttachmentReattachCandidate& a, const AttachmentReattachCandidate& b) {
                         if (a.matches_original_parent != b.matches_original_parent) {
                             return a.matches_original_parent;
                         }
                         if (a.has_name_conflict != b.has_name_conflict) {
                             return !a.has_name_conflict;
                         }
                         return static_cast<std::string>(a.parent_subpath) <
                                static_cast<std::string>(b.parent_subpath);
                     });
    return candidates;
}

bool EditorInspector::DeleteUnresolvedAttachmentWarning(Node* instance_root,
                                                        std::uint64_t attachment_id,
                                                        EngineContext* context) {
    if (instance_root == nullptr ||
        !instance_root->GetSceneInstance().IsValid() ||
        attachment_id == 0) {
        return false;
    }
    if (context != nullptr) {
        return context->ExecuteSceneCommand(std::make_unique<DeleteUnresolvedAttachmentCommand>(
                instance_root->GetInstanceId(), attachment_id));
    }
    DeleteUnresolvedAttachmentCommand command(instance_root->GetInstanceId(), attachment_id);
    return command.Do();
}

bool EditorInspector::ReattachUnresolvedAttachmentWarning(Node* instance_root,
                                                          std::uint64_t attachment_id,
                                                          const std::string& new_parent_subpath,
                                                          const std::string& target_name,
                                                          EngineContext* context) {
    if (instance_root == nullptr ||
        !instance_root->GetSceneInstance().IsValid() ||
        attachment_id == 0) {
        return false;
    }
    if (context != nullptr) {
        return context->ExecuteSceneCommand(std::make_unique<ReattachUnresolvedAttachmentCommand>(
                instance_root->GetInstanceId(),
                attachment_id,
                new_parent_subpath,
                target_name));
    }
    ReattachUnresolvedAttachmentCommand command(
            instance_root->GetInstanceId(),
            attachment_id,
            new_parent_subpath,
            target_name);
    return command.Do();
}

void EditorInspector::DrawOverrideWarningsSection() {
    if (IsMultiTarget()) {
        return;
    }
    auto* node = cache_.object != nullptr ? Object::PointerCastTo<Node>(cache_.object) : nullptr;
    if (node == nullptr) {
        return;
    }

    Editor* editor = Editor::GetInstanceOrNull();
    if (editor != nullptr && editor->IsRuntimeNode(node)) {
        return;
    }

    const Node* scene_root = editor != nullptr ? editor->GetEditedSceneRoot() : nullptr;
    const auto warnings = CollectOverrideWarnings(node, scene_root);
    const auto attachment_warnings = CollectUnresolvedAttachmentWarnings(node, scene_root);
    const std::size_t total_warnings = warnings.size() + attachment_warnings.size();
    if (total_warnings == 0) {
        return;
    }

    EngineContext* context = editor != nullptr ? editor->GetEngineContext() : nullptr;

    ImGui::PushStyleColor(ImGuiCol_Header, ImVec4(0.62f, 0.36f, 0.08f, 0.85f));
    ImGui::PushStyleColor(ImGuiCol_HeaderHovered, ImVec4(0.72f, 0.44f, 0.12f, 0.92f));
    ImGui::PushStyleColor(ImGuiCol_HeaderActive, ImVec4(0.80f, 0.48f, 0.14f, 0.98f));
    const std::string header_label = fmt::format(
            ICON_MDI_ALERT " Override Warnings ({})###OverrideWarningsSection",
            total_warnings);
    const bool section_open = ImGui::CollapsingHeader(header_label.c_str(), ImGuiTreeNodeFlags_DefaultOpen);
    ImGui::PopStyleColor(3);

    if (section_open) {
        ImGui::Indent(ImGui::GetStyle().IndentSpacing * 0.5f);
        ImGui::TextWrapped(
                "Some saved overrides or local child attachments could not be applied to this scene instance. "
                "They are preserved on save; delete or explicitly repair each entry below.");
        ImGui::Spacing();

        for (std::size_t i = 0; i < warnings.size(); ++i) {
            const auto& warning = warnings[i];
            const std::string target_str = static_cast<std::string>(warning.target);
            ImGui::PushID(static_cast<int>(i));

            const char* status_text = warning.status == PropertyOverrideStatus::Unresolved
                    ? "[Unresolved]"
                    : "[Rejected]";
            const ImVec4 status_color = warning.status == PropertyOverrideStatus::Unresolved
                    ? ImVec4(1.0f, 0.72f, 0.32f, 1.0f)
                    : ImVec4(1.0f, 0.46f, 0.40f, 1.0f);

            ImGui::PushStyleColor(ImGuiCol_Text, status_color);
            ImGui::TextUnformatted(status_text);
            ImGui::PopStyleColor();
            ImGui::SameLine();
            ImGui::Text("%s.%s", target_str.c_str(), warning.property.c_str());

            ImGui::TextDisabled("Value: %s", warning.value_preview.c_str());
            if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayNormal | ImGuiHoveredFlags_NoSharedDelay)) {
                ImGui::BeginTooltip();
                ImGui::Text("Target: %s", target_str.c_str());
                ImGui::Text("Property: %s", warning.property.c_str());
                ImGui::TextWrapped("Saved payload: %s", warning.full_value_text.c_str());
                ImGui::EndTooltip();
            }

            if (ImGui::SmallButton(ICON_MDI_LINK_VARIANT " Rebind...")) {
                rebind_old_target_ = warning.target;
                rebind_old_property_ = warning.property;
                rebind_filter_.clear();
                rebind_show_other_properties_ = false;
                open_rebind_popup_ = true;
            }
            ImGui::SameLine();
            if (ImGui::SmallButton(ICON_MDI_DELETE " Delete")) {
                DeleteOverrideWarning(node, warning.target, warning.property, context);
            }

            if (i + 1 < warnings.size() || !attachment_warnings.empty()) {
                ImGui::Separator();
            }
            ImGui::PopID();
        }

        for (std::size_t i = 0; i < attachment_warnings.size(); ++i) {
            const auto& att = attachment_warnings[i];
            const std::string parent_str = static_cast<std::string>(att.parent_subpath);
            ImGui::PushID(static_cast<int>(warnings.size() + i));

            const char* status_text = att.reason == UnresolvedAttachmentReason::MissingParent
                    ? "[Unresolved Child]"
                    : "[Name Conflict]";
            const ImVec4 status_color = att.reason == UnresolvedAttachmentReason::MissingParent
                    ? ImVec4(1.0f, 0.72f, 0.32f, 1.0f)
                    : ImVec4(1.0f, 0.50f, 0.38f, 1.0f);

            ImGui::PushStyleColor(ImGuiCol_Text, status_color);
            ImGui::TextUnformatted(status_text);
            ImGui::PopStyleColor();
            ImGui::SameLine();
            ImGui::Text("%s/%s (%s)", parent_str.c_str(), att.node_name.c_str(), att.node_type.c_str());

            if (att.subtree_node_count > 1) {
                ImGui::TextDisabled("Preserved subtree: %zu nodes", att.subtree_node_count);
            }

            if (ImGui::SmallButton(ICON_MDI_LINK_VARIANT " Reattach to...")) {
                reattach_attachment_id_ = att.attachment_id;
                reattach_target_name_ = Node::NormalizeSerializedNodeName(att.node_name);
                reattach_filter_.clear();
                reattach_candidates_valid_ = false;
                open_reattach_popup_ = true;
            }
            ImGui::SameLine();
            if (ImGui::SmallButton(ICON_MDI_DELETE " Delete")) {
                DeleteUnresolvedAttachmentWarning(node, att.attachment_id, context);
            }

            if (i + 1 < attachment_warnings.size()) {
                ImGui::Separator();
            }
            ImGui::PopID();
        }

        ImGui::Unindent(ImGui::GetStyle().IndentSpacing * 0.5f);
        ImGui::Spacing();
    }

    if (open_rebind_popup_) {
        ImGui::OpenPopup("RebindOverridePopup");
        open_rebind_popup_ = false;
    }

    if (ImGui::BeginPopupModal("RebindOverridePopup", nullptr, ImGuiWindowFlags_AlwaysAutoResize)) {
        PropertyOverride source_record;
        const bool record_exists = node->TryGetPropertyOverrideRecord(
                rebind_old_target_, rebind_old_property_, &source_record);
        if (!record_exists) {
            ImGui::TextDisabled("Override entry no longer exists.");
            if (ImGui::Button("Close")) {
                ImGui::CloseCurrentPopup();
            }
            ImGui::EndPopup();
            return;
        }

        const std::string old_target_str = static_cast<std::string>(rebind_old_target_);
        ImGui::Text("Rebind: %s.%s", old_target_str.c_str(), rebind_old_property_.c_str());
        ImGui::Checkbox("Show other compatible properties", &rebind_show_other_properties_);
        ImGui::SetNextItemWidth(340.0f);
        ImGui::InputTextWithHint("##RebindFilter", "Filter target path or property...", &rebind_filter_);
        ImGui::Separator();

        const auto candidates = CollectRebindCandidates(node, source_record, rebind_show_other_properties_);
        ImGui::BeginChild("RebindCandidates", ImVec2(420.0f, 220.0f), true);
        std::size_t shown = 0;
        for (std::size_t idx = 0; idx < candidates.size(); ++idx) {
            const auto& cand = candidates[idx];
            const std::string cand_path = static_cast<std::string>(cand.target);
            const std::string display = fmt::format(
                    "{}.{}  ({})", cand_path, cand.property, cand.node_type);
            if (!rebind_filter_.empty() &&
                !ContainsPropertyFilterCaseInsensitive(display, rebind_filter_)) {
                continue;
            }
            ++shown;
            ImGui::PushID(static_cast<int>(idx));
            if (ImGui::Selectable(display.c_str())) {
                if (RebindOverrideWarning(
                            node,
                            rebind_old_target_,
                            rebind_old_property_,
                            cand.target,
                            cand.property,
                            context)) {
                    ImGui::CloseCurrentPopup();
                }
            }
            ImGui::PopID();
        }
        if (shown == 0) {
            ImGui::TextDisabled("No compatible editable target properties found.");
        }
        ImGui::EndChild();

        if (ImGui::Button("Cancel")) {
            ImGui::CloseCurrentPopup();
        }
        ImGui::EndPopup();
    }

    if (open_reattach_popup_) {
        ImGui::OpenPopup("ReattachAttachmentPopup");
        open_reattach_popup_ = false;
    }

    if (ImGui::BeginPopupModal("ReattachAttachmentPopup", nullptr, ImGuiWindowFlags_AlwaysAutoResize)) {
        UnresolvedInstanceAttachment source_att;
        if (!node->TryGetUnresolvedInstanceAttachment(reattach_attachment_id_, &source_att)) {
            ImGui::TextDisabled("Unresolved attachment entry no longer exists.");
            if (ImGui::Button("Close")) {
                ImGui::CloseCurrentPopup();
            }
            ImGui::EndPopup();
            return;
        }

        const std::uint64_t scene_version = editor != nullptr ? editor->GetSceneChangeVersion() : 0;
        if (!reattach_candidates_valid_ ||
            reattach_cached_instance_id_ != node->GetInstanceId() ||
            reattach_cached_attachment_id_ != reattach_attachment_id_ ||
            reattach_cached_scene_version_ != scene_version) {
            reattach_candidates_ = CollectReattachParentCandidates(node, source_att);
            reattach_cached_instance_id_ = node->GetInstanceId();
            reattach_cached_attachment_id_ = reattach_attachment_id_;
            reattach_cached_scene_version_ = scene_version;
            reattach_candidates_valid_ = true;
        }

        const std::string orig_parent_str = static_cast<std::string>(source_att.parent_subpath);
        ImGui::Text("Reattach: %s/%s (%s)",
                    orig_parent_str.c_str(),
                    source_att.node_name.c_str(),
                    source_att.node_type.c_str());
        ImGui::SetNextItemWidth(340.0f);
        ImGui::InputText("Node name", &reattach_target_name_);
        ImGui::SetNextItemWidth(340.0f);
        ImGui::InputTextWithHint("##ReattachFilter", "Filter mount parent path...", &reattach_filter_);
        ImGui::Separator();

        ImGui::BeginChild("ReattachCandidates", ImVec2(460.0f, 220.0f), true);
        std::size_t shown = 0;
        for (std::size_t idx = 0; idx < reattach_candidates_.size(); ++idx) {
            const auto& cand = reattach_candidates_[idx];
            const std::string cand_path = static_cast<std::string>(cand.parent_subpath);
            const Node* live_parent = node->ResolveOwnedOverrideTarget(cand.parent_subpath);
            const bool live_conflict =
                    reattach_target_name_.empty() ||
                    live_parent == nullptr ||
                    !live_parent->IsChildNameAvailable(nullptr, reattach_target_name_);
            const std::string display = fmt::format(
                    "{}  ({}){}",
                    cand_path,
                    cand.node_type,
                    live_conflict ? "  [Name Conflict]" : "");
            if (!reattach_filter_.empty() &&
                !ContainsPropertyFilterCaseInsensitive(display, reattach_filter_)) {
                continue;
            }
            ++shown;
            ImGui::PushID(static_cast<int>(idx));
            if (live_conflict) {
                ImGui::BeginDisabled();
                ImGui::Selectable(display.c_str(), false);
                ImGui::EndDisabled();
                ImGui::SameLine();
                if (ImGui::SmallButton("Use suggested")) {
                    reattach_target_name_ = SuggestAvailableAttachmentName(live_parent, source_att.node_name);
                }
            } else if (ImGui::Selectable(display.c_str())) {
                if (ReattachUnresolvedAttachmentWarning(
                            node,
                            reattach_attachment_id_,
                            cand_path,
                            reattach_target_name_,
                            context)) {
                    reattach_candidates_valid_ = false;
                    ImGui::CloseCurrentPopup();
                }
            }
            ImGui::PopID();
        }
        if (shown == 0) {
            ImGui::TextDisabled("No compatible editable mount targets found.");
        }
        ImGui::EndChild();

        if (ImGui::Button("Cancel")) {
            ImGui::CloseCurrentPopup();
        }
        ImGui::EndPopup();
    }
}


//////////////////////////////////////////////////////////////////////////////

bool EditorInspectorDefaultPlugin::CanHandle(VariantCache& variant_cache) {
    return true; // Can handle everything.
}

bool EditorInspectorDefaultPlugin::ParseProperty(std::unique_ptr<VariantDataModel> variant_data) {
    auto editor = GetEditorForProperty(std::move(variant_data));
    if (editor) {
        AddEditor(editor);
    }
    return false;
}

ImGuiNode* EditorInspectorDefaultPlugin::GetEditorForProperty(std::unique_ptr<VariantDataModel> variant_data) {
    auto type_category = GetTypeCategory(variant_data->GetValueType());
    switch (type_category) {
        case TypeCategory::Bool: {
            auto* editor = EditorPropertyBool::New<EditorPropertyBool>(type_category, std::move(variant_data));
            return editor;
        } break;
        case TypeCategory::UInt8:
        case TypeCategory::UInt16:
        case TypeCategory::UInt32:
        case TypeCategory::UInt64:
        case TypeCategory::Int8:
        case TypeCategory::Int16:
        case TypeCategory::Int32:
        case TypeCategory::Int64: {
            auto* editor = Object::New<EditorPropertyInteger>(type_category, std::move(variant_data));
            return editor;
        } break;
        case TypeCategory::Float:
        case TypeCategory::Double: {
            auto* editor = Object::New<EditorPropertyFloat>(type_category, std::move(variant_data));
            return editor;
        } break;
        case TypeCategory::Enum: {
            if ((dynamic_cast<PropertyDataModel*>(variant_data.get())->GetPropertyInfo().hint == PropertyHint::Flags)) {
                auto* editor = Object::New<EditorPropertyFlags>(type_category, std::move(variant_data));
                return editor;
            } else {
                auto* editor = Object::New<EditorPropertyEnum>(type_category, std::move(variant_data));
                return editor;
            }
        } break;
        case TypeCategory::String: {
            auto hint = dynamic_cast<PropertyDataModel*>(variant_data.get())->GetPropertyInfo().hint;
            if (hint == PropertyHint::MultilineText) {
                auto* editor = Object::New<EditorPropertyMultilineText>(type_category, std::move(variant_data));
                return editor;
            } else if (hint == PropertyHint::File || hint == PropertyHint::Dir ||
                       hint == PropertyHint::GlobalFile || hint == PropertyHint::GlobalDir) {
                auto* editor = Object::New<EditorPropertyPath>(type_category, std::move(variant_data));
                return editor;
            } else {
                auto* editor = Object::New<EditorPropertyText>(type_category, std::move(variant_data));
                return editor;
            }
        } break;
        case TypeCategory::NodePath: {
            auto* editor = Object::New<EditorPropertyNodePath>(type_category, std::move(variant_data));
            return editor;
        }
        case TypeCategory::Color: {
            auto* editor = Object::New<EditorPropertyColor>(type_category, std::move(variant_data));
            return editor;
        } break;
        case TypeCategory::ObjectID: {
            auto* editor = Object::New<EditorPropertyObjectID>(type_category, std::move(variant_data));
            return editor;
        } break;
        case TypeCategory::RID: {
            auto* editor = Object::New<EditorPropertyRID>(type_category, std::move(variant_data));
            return editor;
        } break;
        case TypeCategory::Vector2i:
        case TypeCategory::Vector2f:
        case TypeCategory::Vector2d: {
            auto* editor = Object::New<EditorPropertyVector2>(type_category, std::move(variant_data));
            return editor;
        } break;
        case TypeCategory::Vector3i:
        case TypeCategory::Vector3f:
        case TypeCategory::Vector3d: {
            auto* editor = Object::New<EditorPropertyVector3>(type_category, std::move(variant_data));
            return editor;
        } break;
        case TypeCategory::Vector4i:
        case TypeCategory::Vector4f:
        case TypeCategory::Vector4d: {
            auto* editor = Object::New<EditorPropertyVector4>(type_category, std::move(variant_data));
            return editor;
        } break;

        case TypeCategory::Matrix2i:
        case TypeCategory::Matrix2f:
        case TypeCategory::Matrix2d: {
            auto* editor = Object::New<EditorPropertyMatrix2>(type_category, std::move(variant_data));
            return editor;
        } break;
        case TypeCategory::Matrix3i:
        case TypeCategory::Matrix3f:
        case TypeCategory::Matrix3d: {
            auto* editor = Object::New<EditorPropertyMatrix3>(type_category, std::move(variant_data));
            return editor;
        } break;
        case TypeCategory::VectorXi:
        case TypeCategory::VectorXf:
        case TypeCategory::VectorXd: {
            auto* editor = Object::New<EditorPropertyVectorX>(type_category, std::move(variant_data));
            return editor;
        } break;
        case TypeCategory::MatrixXi:
        case TypeCategory::MatrixXf:
        case TypeCategory::MatrixXd: {
            auto* editor = Object::New<EditorPropertyMatrixX>(type_category, std::move(variant_data));
            return editor;
        } break;
        case TypeCategory::Quaternionf:
        case TypeCategory::Quaterniond: {
            auto* editor = Object::New<EditorPropertyQuaternion>(type_category, std::move(variant_data));
            return editor;
        } break;
        case TypeCategory::Isometry2f:
        case TypeCategory::Isometry2d:
        case TypeCategory::Affine2f:
        case TypeCategory::Affine2d:
        case TypeCategory::Projective2f:
        case TypeCategory::Projective2d: {
            auto* editor = Object::New<EditorPropertyTransform2>(type_category, std::move(variant_data));
            return editor;
        } break;
        case TypeCategory::Isometry3f:
        case TypeCategory::Isometry3d:
        case TypeCategory::Affine3f:
        case TypeCategory::Affine3d:
        case TypeCategory::Projective3f:
        case TypeCategory::Projective3d: {
            auto* editor = Object::New<EditorPropertyTransform3>(type_category, std::move(variant_data));
            return editor;
        } break;
        case TypeCategory::Ref:
            return Object::New<EditorPropertyResource>(type_category, std::move(variant_data));
        case TypeCategory::Array:
            return Object::New<EditorPropertySequenceContainer>(type_category, std::move(variant_data));
        case TypeCategory::Dictionary:
            return Object::New<EditorPropertyAssociativeContainer>(type_category, std::move(variant_data));
        case TypeCategory::Compound:
            break;
        case TypeCategory::Unsupported:
            break;
        case TypeCategory::Invalid:
            break;
    }

    return nullptr;
}

}
