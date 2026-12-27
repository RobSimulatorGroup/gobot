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
#include "gobot/scene/scene_identity.hpp"
#include "gobot/scene/scene_tree.hpp"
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

void PushRawStringID(std::string_view key) {
    ImGuiWindow* window = ImGui::GetCurrentWindow();
    const ImGuiID seed = window->IDStack.back();
    const char* data = key.empty() ? "" : key.data();
    const ImGuiID id = ImHashData(data, key.size(), seed);
    ImGui::PushOverrideID(id);
}

bool LiteralTextButtonEx(const char* widget_id,
                         std::string_view label,
                         ImGuiButtonFlags flags) {
    ImGuiWindow* window = ImGui::GetCurrentWindow();
    if (window->SkipItems) {
        return false;
    }

    ImGuiContext& g = *GImGui;
    const ImGuiStyle& style = g.Style;
    const ImGuiID id = window->GetID(widget_id);
    const char* text_begin = label.empty() ? "" : label.data();
    const char* text_end = text_begin + label.size();
    const ImVec2 label_size = ImGui::CalcTextSize(text_begin, text_end, false);

    ImVec2 pos = window->DC.CursorPos;
    if ((flags & ImGuiButtonFlags_AlignTextBaseLine) &&
        style.FramePadding.y < window->DC.CurrLineTextBaseOffset) {
        pos.y += window->DC.CurrLineTextBaseOffset - style.FramePadding.y;
    }
    const ImVec2 size = ImGui::CalcItemSize(
            ImVec2(0.0f, 0.0f),
            label_size.x + style.FramePadding.x * 2.0f,
            label_size.y + style.FramePadding.y * 2.0f);

    const ImRect bb(pos, ImVec2(pos.x + size.x, pos.y + size.y));
    ImGui::ItemSize(size, style.FramePadding.y);
    if (!ImGui::ItemAdd(bb, id)) {
        return false;
    }

    bool hovered = false;
    bool held = false;
    const bool pressed = ImGui::ButtonBehavior(bb, id, &hovered, &held, flags);

    const ImU32 col = ImGui::GetColorU32(
            (held && hovered) ? ImGuiCol_ButtonActive
                              : (hovered ? ImGuiCol_ButtonHovered : ImGuiCol_Button));
    ImGui::RenderNavCursor(bb, id);
    ImGui::RenderFrame(bb.Min, bb.Max, col, true, style.FrameRounding);

    if (!label.empty()) {
        const ImVec2 text_min(bb.Min.x + style.FramePadding.x, bb.Min.y + style.FramePadding.y);
        const ImVec2 text_max(bb.Max.x - style.FramePadding.x, bb.Max.y - style.FramePadding.y);
        if (g.LogEnabled) {
            ImGui::LogSetNextTextDecoration("[", "]");
            ImGui::LogRenderedText(&text_min, text_begin, text_end);
        }
        ImGui::RenderTextClippedEx(window->DrawList,
                                   text_min,
                                   text_max,
                                   text_begin,
                                   text_end,
                                   &label_size,
                                   style.ButtonTextAlign,
                                   &bb);
    }
    return pressed;
}

bool SmallLiteralTextButton(const char* widget_id, std::string_view label) {
    ImGuiContext& g = *GImGui;
    const float backup_padding_y = g.Style.FramePadding.y;
    g.Style.FramePadding.y = 0.0f;
    const bool pressed = LiteralTextButtonEx(widget_id, label, ImGuiButtonFlags_AlignTextBaseLine);
    g.Style.FramePadding.y = backup_padding_y;
    return pressed;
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
    ImGui::Indent(std::min(6.0f, ImGui::GetStyle().IndentSpacing * 0.3f));
    return true;
}

void EditorInspectorGroup::End() {
    if (!tree_open_) {
        return;
    }
    ImGui::Unindent(std::min(6.0f, ImGui::GetStyle().IndentSpacing * 0.3f));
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
    ImGui::Spacing();
    const float header_height = ImGui::GetFrameHeight();
    const float header_width = ImGui::GetContentRegionAvail().x;
    ImGui::Dummy({header_width, header_height});
    const ImVec2 header_min = ImGui::GetItemRectMin();
    const ImVec2 header_max = ImGui::GetItemRectMax();
    DrawInspectorTypeHeader(type_, header_min, header_max);
    ImGui::SetCursorScreenPos({header_min.x, header_max.y});

    ImGuiNode::Begin();
    ImGui::Indent(std::min(8.0f, ImGui::GetStyle().IndentSpacing * 0.4f));
    return true;
}

void EditorInspectorSection::End() {
    ImGui::Unindent(std::min(8.0f, ImGui::GetStyle().IndentSpacing * 0.4f));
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
    DrawInstanceOverridesSection();
    DrawGroupsSection();
    DrawIdentitySection();
    DrawSemanticLabelSection();
    ImGui::Dummy(ImVec2(0.0f, ImGui::GetStyle().FramePadding.y * 2.0f));
}

std::vector<ActiveOverrideEntry> EditorInspector::CollectActiveOverrides(
        const Node* node,
        const Node* scene_root) {
    std::vector<ActiveOverrideEntry> entries;
    if (node == nullptr) {
        return entries;
    }

    const Node* owner = Node::FindOwningSceneInstance(node, scene_root);
    if (owner == nullptr || !owner->GetSceneInstance().IsValid()) {
        return entries;
    }
    const bool is_owner_root = (owner == node);
    NodePath node_relative_path(".");
    if (!is_owner_root) {
        if (!PackedScene::NormalizeOverrideTarget(owner->GetPathTo(node), &node_relative_path)) {
            return entries;
        }
    }

    const Ref<PackedScene> source_scene = owner->GetSceneInstance();
    for (const PropertyOverride& record : owner->GetPropertyOverrides()) {
        if (record.status != PropertyOverrideStatus::Applied) {
            continue;
        }
        if (!is_owner_root && record.target != node_relative_path) {
            continue;
        }
        ActiveOverrideEntry item;
        item.instance_root_id = owner->GetInstanceId();
        item.target = record.target;
        item.property = record.property;
        if (record.value.is_valid()) {
            item.value_preview = PropertyDataModel::FormatVariantPreview(record.value, 48);
        } else if (record.raw_json.has_value()) {
            item.value_preview = record.raw_json->dump();
            if (item.value_preview.size() > 48) {
                item.value_preview = item.value_preview.substr(0, 45) + "...";
            }
        }
        if (source_scene.IsValid()) {
            Variant inherited_val;
            if (source_scene->TryGetInheritedProperty(record.target, record.property, &inherited_val) &&
                inherited_val.is_valid()) {
                item.has_inherited_value = true;
                item.inherited_preview = PropertyDataModel::FormatVariantPreview(inherited_val, 48);
            }
        }
        entries.push_back(std::move(item));
    }
    return entries;
}

bool EditorInspector::RevertNodeOverridesToSource(
        Node* node,
        const Node* scene_root,
        EngineContext* context) {
    if (node == nullptr) {
        return false;
    }
    const SceneInstanceOverrideTarget resolved = Node::ResolvePropertyOverrideTarget(node, scene_root);
    if (!resolved.IsValid()) {
        return false;
    }

    std::vector<std::unique_ptr<SceneCommand>> commands;
    for (const PropertyOverride& record : resolved.instance_root->GetPropertyOverrides()) {
        if (record.target != resolved.target_path) {
            continue;
        }
        if (record.status != PropertyOverrideStatus::Applied &&
            record.status != PropertyOverrideStatus::Rejected) {
            continue;
        }
        commands.push_back(std::make_unique<ClearPropertyOverrideCommand>(
                resolved.instance_root->GetInstanceId(),
                record.target,
                record.property));
    }
    if (commands.empty()) {
        return false;
    }

    std::unique_ptr<SceneCommand> command =
            commands.size() == 1
                    ? std::move(commands.front())
                    : std::make_unique<CompoundSceneCommand>(
                              fmt::format("Revert Node Overrides ({})", commands.size()),
                              std::move(commands),
                              /*allow_merge=*/false,
                              /*merge_group_id=*/0);
    return context != nullptr ? context->ExecuteSceneCommand(std::move(command)) : command->Do();
}

bool EditorInspector::RevertAllInstanceOverrides(
        Node* instance_root,
        EngineContext* context) {
    if (instance_root == nullptr ||
        !instance_root->GetSceneInstance().IsValid() ||
        Node::IsInheritedSceneInstanceNode(instance_root)) {
        return false;
    }

    std::vector<std::unique_ptr<SceneCommand>> commands;
    for (const PropertyOverride& record : instance_root->GetPropertyOverrides()) {
        if (record.status != PropertyOverrideStatus::Applied &&
            record.status != PropertyOverrideStatus::Rejected) {
            continue;
        }
        commands.push_back(std::make_unique<ClearPropertyOverrideCommand>(
                instance_root->GetInstanceId(),
                record.target,
                record.property));
    }
    if (commands.empty()) {
        return false;
    }

    std::unique_ptr<SceneCommand> command =
            commands.size() == 1
                    ? std::move(commands.front())
                    : std::make_unique<CompoundSceneCommand>(
                              fmt::format("Revert All Overrides ({})", commands.size()),
                              std::move(commands),
                              /*allow_merge=*/false,
                              /*merge_group_id=*/0);
    return context != nullptr ? context->ExecuteSceneCommand(std::move(command)) : command->Do();
}

void EditorInspector::DrawInstanceOverridesSection() {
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
    const std::vector<ActiveOverrideEntry> overrides = CollectActiveOverrides(node, scene_root);
    if (overrides.empty()) {
        return;
    }

    const Node* owner = Node::FindOwningSceneInstance(node, scene_root);
    const bool is_owner_root = (owner == node && owner != nullptr);
    EngineContext* context = editor != nullptr ? editor->GetEngineContext() : nullptr;
    const bool play_active =
            (editor != nullptr && editor->IsPlayActiveOrResetPending()) ||
            (context != nullptr && context->IsScenePlayActive());

    ImGui::PushID("InspectorActiveOverridesSection");
    const float overrides_avail_w = ImGui::GetContentRegionAvail().x;
    const bool compact_overrides = overrides_avail_w < 175.0f;
    const bool narrow_overrides = overrides_avail_w < 225.0f;
    const std::string header = compact_overrides
            ? fmt::format("Overrides ({})###ActiveOverridesHeader", overrides.size())
            : (narrow_overrides
                       ? fmt::format("{} Overrides ({})###ActiveOverridesHeader",
                                     ICON_MDI_PENCIL_OUTLINE,
                                     overrides.size())
                       : (is_owner_root
                                  ? fmt::format("{} Instance Overrides ({})###ActiveOverridesHeader",
                                                ICON_MDI_PENCIL_OUTLINE,
                                                overrides.size())
                                  : fmt::format("{} Node Overrides ({})###ActiveOverridesHeader",
                                                ICON_MDI_PENCIL_OUTLINE,
                                                overrides.size())));
    if (ImGui::CollapsingHeader(header.c_str())) {
        if (play_active) {
            ImGui::BeginDisabled();
        }
        const std::string revert_all_label = narrow_overrides
                ? fmt::format("{} Revert All ({})", ICON_MDI_BACKUP_RESTORE, overrides.size())
                : (is_owner_root
                           ? fmt::format("{} Revert All Overrides ({})", ICON_MDI_BACKUP_RESTORE, overrides.size())
                           : fmt::format("{} Revert Node Overrides ({})", ICON_MDI_BACKUP_RESTORE, overrides.size()));
        if (ImGui::SmallButton(revert_all_label.c_str())) {
            if (is_owner_root) {
                RevertAllInstanceOverrides(node, context);
            } else {
                RevertNodeOverridesToSource(node, scene_root, context);
            }
        }
        if (play_active) {
            ImGui::EndDisabled();
        }
        if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayShort | ImGuiHoveredFlags_NoSharedDelay)) {
            ImGui::SetTooltip("Restore all listed overridden properties back to their source scene values (Ctrl+Z to undo).");
        }

        ImGui::Spacing();
        for (std::size_t i = 0; i < overrides.size(); ++i) {
            const ActiveOverrideEntry& entry = overrides[i];
            ImGui::PushID(static_cast<int>(i));

            const std::string target_str = static_cast<std::string>(entry.target);
            const std::string label = (is_owner_root && target_str != ".")
                    ? (target_str + " : " + entry.property)
                    : entry.property;

            if (play_active) {
                ImGui::BeginDisabled();
            }
            if (ImGui::SmallButton(ICON_MDI_UNDO_VARIANT "##RevertOne")) {
                if (auto* owner_mut = Object::PointerCastTo<Node>(ObjectDB::GetInstance(entry.instance_root_id))) {
                    DeleteOverrideWarning(owner_mut, entry.target, entry.property, context);
                }
            }
            if (play_active) {
                ImGui::EndDisabled();
            }
            if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayShort | ImGuiHoveredFlags_NoSharedDelay)) {
                ImGui::BeginTooltip();
                ImGui::Text("Revert '%s' to source", label.c_str());
                if (entry.has_inherited_value) {
                    ImGui::TextDisabled("Inherited: %s", entry.inherited_preview.c_str());
                }
                ImGui::EndTooltip();
            }

            ImGui::SameLine();
            ImGui::TextColored(ImVec4(0.58f, 0.84f, 1.0f, 1.0f), "%s", label.c_str());
            if (!entry.value_preview.empty()) {
                ImGui::SameLine();
                ImGui::TextDisabled("= %s", entry.value_preview.c_str());
            }
            if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayNormal | ImGuiHoveredFlags_NoSharedDelay)) {
                ImGui::BeginTooltip();
                ImGui::Text("Target: %s", target_str.c_str());
                ImGui::Text("Property: %s", entry.property.c_str());
                ImGui::Text("Override: %s", entry.value_preview.c_str());
                if (entry.has_inherited_value) {
                    ImGui::Text("Source: %s", entry.inherited_preview.c_str());
                }
                ImGui::EndTooltip();
            }
            ImGui::PopID();
        }
        ImGui::Separator();
    }
    ImGui::PopID();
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

namespace {

int InspectorConfidenceRank(RepairMatchConfidence confidence) {
    switch (confidence) {
        case RepairMatchConfidence::High:
            return 3;
        case RepairMatchConfidence::Medium:
            return 2;
        case RepairMatchConfidence::Low:
            return 1;
    }
    return 0;
}

int InspectorMatchReasonRank(RepairMatchReason reason) {
    switch (reason) {
        case RepairMatchReason::UniqueAncestorPreservingPath:
            return 8;
        case RepairMatchReason::AutoGeneratedNamePathMatch:
            return 7;
        case RepairMatchReason::UniquePathSuffix:
            return 6;
        case RepairMatchReason::PathSuffixAncestorConflict:
            return 5;
        case RepairMatchReason::UniqueLeafName:
            return 4;
        case RepairMatchReason::UniqueBaseName:
            return 3;
        case RepairMatchReason::UniqueSemanticLabel:
            return 2;
        case RepairMatchReason::CompatibleFallback:
            return 1;
    }
    return 0;
}

const char* FormatConfidenceBadge(RepairMatchConfidence confidence) {
    switch (confidence) {
        case RepairMatchConfidence::High:
            return "[High]";
        case RepairMatchConfidence::Medium:
            return "[Medium]";
        case RepairMatchConfidence::Low:
            return "[Low]";
    }
    return "[Low]";
}

ImVec4 ConfidenceBadgeColor(RepairMatchConfidence confidence) {
    switch (confidence) {
        case RepairMatchConfidence::High:
            return ImVec4(0.36f, 0.86f, 0.48f, 1.0f);
        case RepairMatchConfidence::Medium:
            return ImVec4(1.0f, 0.78f, 0.30f, 1.0f);
        case RepairMatchConfidence::Low:
            return ImVec4(0.68f, 0.72f, 0.78f, 1.0f);
    }
    return ImVec4(0.68f, 0.72f, 0.78f, 1.0f);
}

const char* FormatMatchReasonLabel(RepairMatchReason reason) {
    switch (reason) {
        case RepairMatchReason::UniqueAncestorPreservingPath:
            return "Unique ancestor-preserving path";
        case RepairMatchReason::AutoGeneratedNamePathMatch:
            return "Auto-generated name match (manual confirmation)";
        case RepairMatchReason::UniquePathSuffix:
            return "Unique path suffix (manual confirmation)";
        case RepairMatchReason::PathSuffixAncestorConflict:
            return "Path suffix with different ancestor";
        case RepairMatchReason::UniqueLeafName:
            return "Unique leaf name";
        case RepairMatchReason::UniqueBaseName:
            return "Unique logical base name";
        case RepairMatchReason::UniqueSemanticLabel:
            return "Unique semantic label";
        case RepairMatchReason::CompatibleFallback:
            return "Compatible fallback";
    }
    return "Compatible fallback";
}

const char* FormatBlockReasonLabel(RepairBlockReason reason) {
    switch (reason) {
        case RepairBlockReason::NoCompatibleCandidate:
            return "No compatible target found";
        case RepairBlockReason::AmbiguousTie:
            return "Multiple ambiguous candidates";
        case RepairBlockReason::BelowHighConfidence:
            return "Requires manual confirmation";
        case RepairBlockReason::TargetSlotOccupied:
            return "Destination override slot already occupied";
        case RepairBlockReason::TargetEditLocked:
            return "Target is currently edit-locked";
        case RepairBlockReason::BatchTargetCollision:
            return "Collides with another pending repair";
        case RepairBlockReason::ValueWouldChange:
            return "Value would be clamped or converted";
        case RepairBlockReason::DependentPropertyConflict:
            return "Conflicts with dependent or coupled property";
        case RepairBlockReason::RejectedOverride:
            return "Override value was rejected on its target";
        case RepairBlockReason::TargetPropertyIncompatible:
            return "Target property is missing or incompatible";
        case RepairBlockReason::AttachmentNameConflict:
            return "Child name already exists on mount target";
        case RepairBlockReason::InvalidSourceOrTarget:
            return "Invalid source or target path";
    }
    return "Manual review required";
}

std::string FormatVariantShort(const Variant& value, std::size_t max_len = 48) {
    if (!value.is_valid()) {
        return "<empty>";
    }
    return PropertyDataModel::FormatVariantPreview(value, max_len);
}

std::size_t CountNonAppliedOverridesForInspector(const Node* instance_root) {
    if (instance_root == nullptr) {
        return 0;
    }
    std::size_t count = 0;
    for (const auto& entry : instance_root->GetPropertyOverrides()) {
        if (entry.status != PropertyOverrideStatus::Applied) {
            ++count;
        }
    }
    return count;
}

} // namespace

std::vector<InspectorOverrideRebindCandidate> EditorInspector::CollectRebindCandidates(
        const Node* instance_root,
        const PropertyOverride& source_record,
        bool include_different_property_names) {
    std::vector<InspectorOverrideRebindCandidate> candidates;
    if (instance_root == nullptr ||
        !instance_root->GetSceneInstance().IsValid() ||
        Node::IsInheritedSceneInstanceNode(instance_root)) {
        return candidates;
    }

    OverrideRebindCandidateOptions opts;
    opts.include_different_property_names = include_different_property_names;
    opts.include_instance_root = true;
    opts.include_edit_locked = false;

    const auto scene_candidates = CollectOverrideRebindCandidates(instance_root, source_record, opts);
    candidates.reserve(scene_candidates.size());
    for (const auto& sc : scene_candidates) {
        InspectorOverrideRebindCandidate cand;
        cand.target = sc.target_path;
        cand.node_name = sc.node_name;
        cand.node_type = sc.node_type;
        cand.property = sc.property;
        cand.exact_property_match = sc.exact_property_match;
        cand.confidence = sc.confidence;
        cand.match_reason = sc.match_reason;
        cand.slot_occupied = sc.slot_occupied;
        cand.value_would_change = sc.value_would_change;
        cand.original_value_preview = FormatVariantShort(sc.original_value, 48);
        cand.expected_effective_value_preview = FormatVariantShort(sc.expected_effective_value, 48);
        candidates.push_back(std::move(cand));
    }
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

std::vector<InspectorAttachmentReattachCandidate> EditorInspector::CollectReattachParentCandidates(
        const Node* instance_root,
        const UnresolvedInstanceAttachment& attachment) {
    std::vector<InspectorAttachmentReattachCandidate> candidates;
    if (instance_root == nullptr ||
        !instance_root->GetSceneInstance().IsValid() ||
        Node::IsInheritedSceneInstanceNode(instance_root) ||
        !attachment.subtree.IsValid()) {
        return candidates;
    }

    AttachmentReattachCandidateOptions opts;
    opts.include_instance_root = true;
    opts.include_edit_locked = false;
    opts.include_name_occupied = true;

    const auto scene_candidates = CollectAttachmentReattachCandidates(instance_root, attachment, opts);
    NodePath normalized_original;
    const bool has_original = PackedScene::NormalizeLocalAttachmentParentSubpath(
            attachment.parent_subpath, &normalized_original);
    const std::string base_name = Node::NormalizeSerializedNodeName(attachment.node_name);

    candidates.reserve(scene_candidates.size());
    for (const auto& sc : scene_candidates) {
        const Node* live_parent = instance_root->ResolveOwnedOverrideTarget(sc.parent_subpath);
        InspectorAttachmentReattachCandidate cand;
        cand.parent_subpath = sc.parent_subpath;
        cand.node_name = sc.node_name;
        cand.node_type = sc.node_type;
        cand.matches_original_parent = (has_original && sc.parent_subpath == normalized_original);
        cand.has_name_conflict = sc.name_occupied;
        cand.suggested_name = SuggestAvailableAttachmentName(live_parent, base_name);
        cand.confidence = sc.confidence;
        cand.match_reason = sc.match_reason;
        candidates.push_back(std::move(cand));
    }

    std::stable_sort(candidates.begin(), candidates.end(),
                     [](const InspectorAttachmentReattachCandidate& a,
                        const InspectorAttachmentReattachCandidate& b) {
                         if (a.matches_original_parent != b.matches_original_parent) {
                             return a.matches_original_parent;
                         }
                         const int conf_a = InspectorConfidenceRank(a.confidence);
                         const int conf_b = InspectorConfidenceRank(b.confidence);
                         if (conf_a != conf_b) {
                             return conf_a > conf_b;
                         }
                         const int reason_a = InspectorMatchReasonRank(a.match_reason);
                         const int reason_b = InspectorMatchReasonRank(b.match_reason);
                         if (reason_a != reason_b) {
                             return reason_a > reason_b;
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

OverrideRepairPlan EditorInspector::BuildOverrideRepairPlan(const Node* instance_root) {
    return gobot::BuildOverrideRepairPlan(instance_root);
}

OverrideRepairApplyResult EditorInspector::ApplyPreparedOverrideRepairPlan(
        Node* instance_root,
        const OverrideRepairPlan& plan,
        EngineContext* context) {
    OverrideRepairApplyResult result;
    result.remaining_overrides = CountNonAppliedOverridesForInspector(instance_root);
    result.remaining_attachments =
            instance_root != nullptr ? instance_root->GetUnresolvedInstanceAttachments().size() : 0;

    if (instance_root == nullptr || instance_root->IsDeletedInUndo()) {
        result.status = OverrideRepairApplyStatus::StalePlan;
        result.error = "Scene instance root is no longer valid.";
        return result;
    }

    if (context != nullptr && context->IsScenePlayActive()) {
        result.status = OverrideRepairApplyStatus::FailedRolledBack;
        result.error = "Cannot apply override repairs while Play Mode is active.";
        return result;
    }

    std::string stale_reason;
    if (!IsOverrideRepairPlanFresh(instance_root, plan, &stale_reason)) {
        result.status = OverrideRepairApplyStatus::StalePlan;
        result.error = std::move(stale_reason);
        return result;
    }

    if (!plan.HasSafeActions()) {
        result.status = OverrideRepairApplyStatus::NothingToApply;
        return result;
    }

    auto shared_result = std::make_shared<OverrideRepairApplyResult>();
    auto command = std::make_unique<ApplyOverrideRepairPlanCommand>(plan, shared_result);
    if (context != nullptr) {
        // Never touch `command` after ExecuteSceneCommand(): zero-history stacks destroy it synchronously.
        (void)context->ExecuteSceneCommand(std::move(command));
    } else {
        (void)command->Do();
    }
    return *shared_result;
}

OverrideRepairApplyResult EditorInspector::ApplySafeRepairPlan(
        Node* instance_root,
        EngineContext* context) {
    if (context != nullptr && context->IsScenePlayActive()) {
        OverrideRepairApplyResult result;
        result.status = OverrideRepairApplyStatus::FailedRolledBack;
        result.remaining_overrides = CountNonAppliedOverridesForInspector(instance_root);
        result.remaining_attachments =
                instance_root != nullptr ? instance_root->GetUnresolvedInstanceAttachments().size() : 0;
        result.error = "Cannot apply override repairs while Play Mode is active.";
        return result;
    }
    const OverrideRepairPlan fresh_plan = BuildOverrideRepairPlan(instance_root);
    return ApplyPreparedOverrideRepairPlan(instance_root, fresh_plan, context);
}

EditorInspector::RepairPlanDisplayCacheKey EditorInspector::BuildRepairPlanDisplayCacheKey(
        const Node* instance_root,
        std::uint64_t scene_version,
        std::size_t unresolved_override_count) {
    RepairPlanDisplayCacheKey key;
    if (instance_root != nullptr) {
        key.instance_id = instance_root->GetInstanceId();
        key.scene_version = scene_version;
        key.override_count = instance_root->GetPropertyOverrides().size();
        key.unresolved_override_count = unresolved_override_count;
        key.attachment_count = instance_root->GetUnresolvedInstanceAttachments().size();
        if (const Ref<PackedScene> inst_scene = instance_root->GetSceneInstance(); inst_scene.IsValid()) {
            key.scene_instance_ptr = inst_scene.Get();
            key.scene_instance_revision = inst_scene->GetRevision();
            if (const Ref<SceneState> inst_state = inst_scene->GetState(); inst_state.IsValid()) {
                key.scene_instance_state_ptr = inst_state.Get();
                key.scene_instance_state_revision = inst_state->GetRevision();
            }
        }
    }
    return key;
}

const OverrideRepairPlan& EditorInspector::EnsureRepairPlanDisplayCache(
        const Node* instance_root,
        std::uint64_t scene_version,
        std::size_t unresolved_override_count) {
    const RepairPlanDisplayCacheKey key =
            BuildRepairPlanDisplayCacheKey(instance_root, scene_version, unresolved_override_count);

    if (!repair_plan_cache_valid_ || repair_plan_cache_key_ != key) {
        repair_plan_cache_ = BuildOverrideRepairPlan(instance_root);
        repair_plan_cache_key_ = key;
        repair_plan_cache_valid_ = true;
        ++repair_plan_cache_rebuilds_;
    }
    return repair_plan_cache_;
}

void EditorInspector::InvalidateRepairPlanDisplayCache() {
    repair_plan_cache_valid_ = false;
    rebind_candidates_valid_ = false;
    reattach_candidates_valid_ = false;
}

void EditorInspector::OpenApplySafeRepairsModal(
        const Node* instance_root,
        std::uint64_t scene_version) {
    modal_repair_plan_ = BuildOverrideRepairPlan(instance_root);
    modal_stale_notice_.clear();
    modal_error_notice_.clear();
    open_apply_safe_modal_ = true;
    apply_safe_modal_open_ = true;

    // Keep display cache synchronized with the freshly rebuilt modal plan without double-building.
    repair_plan_cache_ = modal_repair_plan_;
    repair_plan_cache_key_ = BuildRepairPlanDisplayCacheKey(
            instance_root, scene_version, CountNonAppliedOverridesForInspector(instance_root));
    repair_plan_cache_valid_ = true;
    ++repair_plan_cache_rebuilds_;
}

OverrideRepairApplyResult EditorInspector::ConfirmApplySafeRepairsModal(
        Node* instance_root,
        EngineContext* context,
        std::uint64_t scene_version) {
    const OverrideRepairApplyResult result =
            ApplyPreparedOverrideRepairPlan(instance_root, modal_repair_plan_, context);
    if (result.status == OverrideRepairApplyStatus::Applied ||
        result.status == OverrideRepairApplyStatus::NothingToApply) {
        InvalidateRepairPlanDisplayCache();
        modal_stale_notice_.clear();
        modal_error_notice_.clear();
        apply_safe_modal_open_ = false;
    } else if (result.status == OverrideRepairApplyStatus::StalePlan) {
        // Force-rebuild fresh plan and keep modal open so the user reviews the updated actions.
        modal_repair_plan_ = BuildOverrideRepairPlan(instance_root);
        repair_plan_cache_ = modal_repair_plan_;
        repair_plan_cache_key_ = BuildRepairPlanDisplayCacheKey(
                instance_root, scene_version, CountNonAppliedOverridesForInspector(instance_root));
        repair_plan_cache_valid_ = true;
        ++repair_plan_cache_rebuilds_;
        modal_error_notice_.clear();
        modal_stale_notice_ = result.error.empty()
                ? "Scene changed since preview — safe repair plan refreshed; please review and confirm again."
                : fmt::format("Scene changed since preview ({}) — plan refreshed; please review and confirm again.",
                              result.error);
        apply_safe_modal_open_ = true;
    } else {
        InvalidateRepairPlanDisplayCache();
        modal_stale_notice_.clear();
        modal_error_notice_ = result.error.empty()
                ? "Failed to apply safe repair plan."
                : result.error;
        apply_safe_modal_open_ = true;
    }
    return result;
}

bool EditorInspector::ApplyInlineSafeOverrideSuggestion(
        Node* instance_root,
        const NodePath& old_target,
        const std::string& old_property,
        const NodePath& expected_new_target,
        const std::string& expected_new_property,
        EngineContext* context) {
    if (instance_root == nullptr ||
        instance_root->IsDeletedInUndo() ||
        (context != nullptr && context->IsScenePlayActive())) {
        return false;
    }
    // Re-verify freshness on click (zero per-frame overhead) so stale display cache never silently clamps.
    const OverrideRepairPlan fresh_plan = BuildOverrideRepairPlan(instance_root);
    bool still_safe = false;
    for (const auto& action : fresh_plan.safe_overrides) {
        if (action.source_record.target == old_target &&
            action.source_record.property == old_property &&
            action.new_target_path == expected_new_target &&
            action.new_property == expected_new_property) {
            still_safe = true;
            break;
        }
    }
    if (!still_safe) {
        InvalidateRepairPlanDisplayCache();
        return false;
    }
    const bool ok = RebindOverrideWarning(
            instance_root, old_target, old_property, expected_new_target, expected_new_property, context);
    InvalidateRepairPlanDisplayCache();
    return ok;
}

bool EditorInspector::ApplyInlineSafeAttachmentSuggestion(
        Node* instance_root,
        std::uint64_t attachment_id,
        const NodePath& expected_new_parent_subpath,
        const std::string& expected_effective_name,
        EngineContext* context) {
    if (instance_root == nullptr ||
        instance_root->IsDeletedInUndo() ||
        attachment_id == 0 ||
        (context != nullptr && context->IsScenePlayActive())) {
        return false;
    }
    const OverrideRepairPlan fresh_plan = BuildOverrideRepairPlan(instance_root);
    bool still_safe = false;
    for (const auto& action : fresh_plan.safe_attachments) {
        if (action.attachment_id == attachment_id &&
            action.new_parent_subpath == expected_new_parent_subpath &&
            action.effective_node_name == expected_effective_name) {
            still_safe = true;
            break;
        }
    }
    if (!still_safe) {
        InvalidateRepairPlanDisplayCache();
        return false;
    }
    const bool ok = ReattachUnresolvedAttachmentWarning(
            instance_root,
            attachment_id,
            static_cast<std::string>(expected_new_parent_subpath),
            expected_effective_name,
            context);
    InvalidateRepairPlanDisplayCache();
    return ok;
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
        apply_safe_modal_open_ = false;
        return;
    }

    EngineContext* context = editor != nullptr ? editor->GetEngineContext() : nullptr;
    const bool play_active =
            (editor != nullptr && editor->IsPlayActiveOrResetPending()) ||
            (context != nullptr && context->IsScenePlayActive());
    const std::uint64_t scene_version =
            editor != nullptr
                    ? editor->GetSceneChangeVersion()
                    : (context != nullptr ? context->GetSceneCommandVersion() : 0);

    // Display-only cache: avoids per-frame recursive resource fingerprinting and shadow simulation.
    const OverrideRepairPlan& display_plan =
            EnsureRepairPlanDisplayCache(node, scene_version, warnings.size());

    auto find_safe_override = [&](const NodePath& target, const std::string& prop)
            -> const OverrideRepairAction* {
        for (const auto& action : display_plan.safe_overrides) {
            if (action.source_record.target == target && action.source_record.property == prop) {
                return &action;
            }
        }
        return nullptr;
    };
    auto find_manual_override = [&](const NodePath& target, const std::string& prop)
            -> const OverrideRepairManualItem* {
        for (const auto& item : display_plan.manual_overrides) {
            if (item.source_record.target == target && item.source_record.property == prop) {
                return &item;
            }
        }
        return nullptr;
    };
    auto find_safe_attachment = [&](std::uint64_t att_id) -> const AttachmentRepairAction* {
        for (const auto& action : display_plan.safe_attachments) {
            if (action.attachment_id == att_id) {
                return &action;
            }
        }
        return nullptr;
    };
    auto find_manual_attachment = [&](std::uint64_t att_id) -> const AttachmentRepairManualItem* {
        for (const auto& item : display_plan.manual_attachments) {
            if (item.attachment_id == att_id) {
                return &item;
            }
        }
        return nullptr;
    };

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

        const std::size_t safe_count = display_plan.SafeActionCount();
        if (safe_count > 0) {
            ImGui::Spacing();
            if (play_active) {
                ImGui::BeginDisabled();
            }
            const std::string apply_label = fmt::format(
                    ICON_MDI_CHECK_ALL " Apply Safe Suggestions ({})...", safe_count);
            if (ImGui::Button(apply_label.c_str())) {
                OpenApplySafeRepairsModal(node, scene_version);
            }
            if (play_active) {
                ImGui::EndDisabled();
                if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)) {
                    ImGui::SetTooltip("Disabled while Play Mode is active.");
                }
            }
        } else {
            ImGui::TextDisabled("No high-confidence auto-repairs available; review manual items below.");
        }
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

            const OverrideRepairAction* safe_ov = find_safe_override(warning.target, warning.property);
            const OverrideRepairManualItem* manual_ov =
                    safe_ov == nullptr ? find_manual_override(warning.target, warning.property) : nullptr;

            if (safe_ov != nullptr) {
                const std::string new_path = static_cast<std::string>(safe_ov->new_target_path);
                ImGui::PushStyleColor(ImGuiCol_Text, ConfidenceBadgeColor(safe_ov->confidence));
                ImGui::TextUnformatted(FormatConfidenceBadge(safe_ov->confidence));
                ImGui::PopStyleColor();
                ImGui::SameLine();
                ImGui::Text("Suggested: -> %s.%s", new_path.c_str(), safe_ov->new_property.c_str());
                if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayNormal | ImGuiHoveredFlags_NoSharedDelay)) {
                    ImGui::SetTooltip("%s", FormatMatchReasonLabel(safe_ov->match_reason));
                }
            } else if (manual_ov != nullptr) {
                if (manual_ov->suggested_candidate.has_value()) {
                    const auto& cand = *manual_ov->suggested_candidate;
                    const std::string cand_path = static_cast<std::string>(cand.target_path);
                    ImGui::PushStyleColor(ImGuiCol_Text, ConfidenceBadgeColor(cand.confidence));
                    ImGui::TextUnformatted(FormatConfidenceBadge(cand.confidence));
                    ImGui::PopStyleColor();
                    ImGui::SameLine();
                    ImGui::Text("Suggested: -> %s.%s", cand_path.c_str(), cand.property.c_str());
                    if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayNormal | ImGuiHoveredFlags_NoSharedDelay)) {
                        ImGui::SetTooltip("%s", FormatMatchReasonLabel(cand.match_reason));
                    }
                    if (cand.value_would_change) {
                        const std::string orig_str = FormatVariantShort(cand.original_value, 48);
                        const std::string eff_str = FormatVariantShort(cand.expected_effective_value, 48);
                        ImGui::PushStyleColor(ImGuiCol_Text, ImVec4(1.0f, 0.78f, 0.30f, 1.0f));
                        ImGui::TextWrapped("Value will change: %s -> %s", orig_str.c_str(), eff_str.c_str());
                        ImGui::PopStyleColor();
                    }
                }
                ImGui::TextDisabled("Manual: %s", FormatBlockReasonLabel(manual_ov->block_reason));
                if (!manual_ov->detail.empty() &&
                    ImGui::IsItemHovered(ImGuiHoveredFlags_DelayNormal | ImGuiHoveredFlags_NoSharedDelay)) {
                    ImGui::SetTooltip("%s", manual_ov->detail.c_str());
                }
            }

            if (play_active) {
                ImGui::BeginDisabled();
            }
            if (safe_ov != nullptr) {
                if (ImGui::SmallButton(ICON_MDI_CHECK " Apply Suggestion")) {
                    (void)ApplyInlineSafeOverrideSuggestion(
                            node,
                            warning.target,
                            warning.property,
                            safe_ov->new_target_path,
                            safe_ov->new_property,
                            context);
                }
                ImGui::SameLine();
            }
            if (ImGui::SmallButton(ICON_MDI_LINK_VARIANT " Rebind...")) {
                rebind_old_target_ = warning.target;
                rebind_old_property_ = warning.property;
                rebind_filter_.clear();
                rebind_show_other_properties_ = false;
                rebind_candidates_valid_ = false;
                rebind_pending_confirm_index_.reset();
                open_rebind_popup_ = true;
            }
            ImGui::SameLine();
            if (ImGui::SmallButton(ICON_MDI_DELETE " Delete")) {
                if (DeleteOverrideWarning(node, warning.target, warning.property, context)) {
                    InvalidateRepairPlanDisplayCache();
                }
            }
            if (play_active) {
                ImGui::EndDisabled();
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

            const AttachmentRepairAction* safe_att = find_safe_attachment(att.attachment_id);
            const AttachmentRepairManualItem* manual_att =
                    safe_att == nullptr ? find_manual_attachment(att.attachment_id) : nullptr;

            if (safe_att != nullptr) {
                const std::string new_parent_str = static_cast<std::string>(safe_att->new_parent_subpath);
                ImGui::PushStyleColor(ImGuiCol_Text, ConfidenceBadgeColor(safe_att->confidence));
                ImGui::TextUnformatted(FormatConfidenceBadge(safe_att->confidence));
                ImGui::PopStyleColor();
                ImGui::SameLine();
                ImGui::Text("Suggested mount: -> %s/%s",
                            new_parent_str.c_str(),
                            safe_att->effective_node_name.c_str());
                if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayNormal | ImGuiHoveredFlags_NoSharedDelay)) {
                    ImGui::SetTooltip("%s", FormatMatchReasonLabel(safe_att->match_reason));
                }
            } else if (manual_att != nullptr) {
                if (manual_att->suggested_candidate.has_value()) {
                    const auto& cand = *manual_att->suggested_candidate;
                    const std::string cand_parent_str = static_cast<std::string>(cand.parent_subpath);
                    ImGui::PushStyleColor(ImGuiCol_Text, ConfidenceBadgeColor(cand.confidence));
                    ImGui::TextUnformatted(FormatConfidenceBadge(cand.confidence));
                    ImGui::PopStyleColor();
                    ImGui::SameLine();
                    ImGui::Text("Suggested mount: -> %s", cand_parent_str.c_str());
                    if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayNormal | ImGuiHoveredFlags_NoSharedDelay)) {
                        ImGui::SetTooltip("%s", FormatMatchReasonLabel(cand.match_reason));
                    }
                }
                ImGui::TextDisabled("Manual: %s", FormatBlockReasonLabel(manual_att->block_reason));
                if (!manual_att->detail.empty() &&
                    ImGui::IsItemHovered(ImGuiHoveredFlags_DelayNormal | ImGuiHoveredFlags_NoSharedDelay)) {
                    ImGui::SetTooltip("%s", manual_att->detail.c_str());
                }
            }

            if (play_active) {
                ImGui::BeginDisabled();
            }
            if (safe_att != nullptr) {
                if (ImGui::SmallButton(ICON_MDI_CHECK " Apply Suggestion")) {
                    (void)ApplyInlineSafeAttachmentSuggestion(
                            node,
                            att.attachment_id,
                            safe_att->new_parent_subpath,
                            safe_att->effective_node_name,
                            context);
                }
                ImGui::SameLine();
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
                if (DeleteUnresolvedAttachmentWarning(node, att.attachment_id, context)) {
                    InvalidateRepairPlanDisplayCache();
                }
            }
            if (play_active) {
                ImGui::EndDisabled();
            }

            if (i + 1 < attachment_warnings.size()) {
                ImGui::Separator();
            }
            ImGui::PopID();
        }

        ImGui::Unindent(ImGui::GetStyle().IndentSpacing * 0.5f);
        ImGui::Spacing();
    }

    if (open_apply_safe_modal_) {
        ImGui::OpenPopup("Apply Safe Repair Suggestions");
        open_apply_safe_modal_ = false;
    }

    if (ImGui::BeginPopupModal("Apply Safe Repair Suggestions",
                               nullptr,
                               ImGuiWindowFlags_AlwaysAutoResize | ImGuiWindowFlags_NoSavedSettings)) {
        apply_safe_modal_open_ = true;
        if (!modal_stale_notice_.empty()) {
            ImGui::PushStyleColor(ImGuiCol_Text, ImVec4(1.0f, 0.78f, 0.30f, 1.0f));
            ImGui::TextWrapped("%s", modal_stale_notice_.c_str());
            ImGui::PopStyleColor();
            ImGui::Separator();
        }
        if (!modal_error_notice_.empty()) {
            ImGui::PushStyleColor(ImGuiCol_Text, ImVec4(1.0f, 0.45f, 0.40f, 1.0f));
            ImGui::TextWrapped("%s", modal_error_notice_.c_str());
            ImGui::PopStyleColor();
            ImGui::Separator();
        }

        ImGui::Text("Safe repairs to apply in one undoable step: %zu override(s), %zu attachment(s).",
                    modal_repair_plan_.safe_overrides.size(),
                    modal_repair_plan_.safe_attachments.size());
        ImGui::Separator();

        ImGui::BeginChild("SafeRepairPlanList", ImVec2(520.0f, 240.0f), true);
        if (!modal_repair_plan_.HasSafeActions()) {
            ImGui::TextDisabled("No safe repair actions remain in the refreshed plan.");
        } else {
            for (const auto& att : modal_repair_plan_.safe_attachments) {
                const std::string old_parent = static_cast<std::string>(att.old_parent_subpath);
                const std::string new_parent = static_cast<std::string>(att.new_parent_subpath);
                ImGui::PushStyleColor(ImGuiCol_Text, ConfidenceBadgeColor(att.confidence));
                ImGui::TextUnformatted(FormatConfidenceBadge(att.confidence));
                ImGui::PopStyleColor();
                ImGui::SameLine();
                ImGui::TextWrapped("Attach %s/%s -> %s/%s (%s)",
                                   old_parent.c_str(),
                                   att.node_name.c_str(),
                                   new_parent.c_str(),
                                   att.effective_node_name.c_str(),
                                   att.node_type.c_str());
            }
            for (const auto& ov : modal_repair_plan_.safe_overrides) {
                const std::string old_target = static_cast<std::string>(ov.source_record.target);
                const std::string new_target = static_cast<std::string>(ov.new_target_path);
                const std::string val_str = FormatVariantShort(ov.original_value, 48);
                ImGui::PushStyleColor(ImGuiCol_Text, ConfidenceBadgeColor(ov.confidence));
                ImGui::TextUnformatted(FormatConfidenceBadge(ov.confidence));
                ImGui::PopStyleColor();
                ImGui::SameLine();
                ImGui::TextWrapped("Override %s.%s -> %s.%s  (%s)",
                                   old_target.c_str(),
                                   ov.source_record.property.c_str(),
                                   new_target.c_str(),
                                   ov.new_property.c_str(),
                                   val_str.c_str());
            }
        }
        ImGui::EndChild();

        const bool disable_confirm = play_active || !modal_repair_plan_.HasSafeActions();
        if (disable_confirm) {
            ImGui::BeginDisabled();
        }
        if (ImGui::Button("Confirm Apply")) {
            const auto apply_result = ConfirmApplySafeRepairsModal(node, context, scene_version);
            if (apply_result.status == OverrideRepairApplyStatus::Applied ||
                apply_result.status == OverrideRepairApplyStatus::NothingToApply) {
                ImGui::CloseCurrentPopup();
            }
        }
        if (disable_confirm) {
            ImGui::EndDisabled();
        }
        ImGui::SameLine();
        if (ImGui::Button("Refresh")) {
            OpenApplySafeRepairsModal(node, scene_version);
            open_apply_safe_modal_ = false;
        }
        ImGui::SameLine();
        if (ImGui::Button("Cancel")) {
            apply_safe_modal_open_ = false;
            modal_stale_notice_.clear();
            modal_error_notice_.clear();
            ImGui::CloseCurrentPopup();
        }
        ImGui::EndPopup();
    } else {
        apply_safe_modal_open_ = false;
    }

    if (open_rebind_popup_) {
        ImGui::OpenPopup("RebindOverridePopup");
        open_rebind_popup_ = false;
    }

    if (ImGui::BeginPopupModal("RebindOverridePopup",
                               nullptr,
                               ImGuiWindowFlags_AlwaysAutoResize | ImGuiWindowFlags_NoSavedSettings)) {
        PropertyOverride source_record;
        const bool record_exists = node->TryGetPropertyOverrideRecord(
                rebind_old_target_, rebind_old_property_, &source_record);
        if (!record_exists) {
            ImGui::TextDisabled("Override entry no longer exists.");
            if (ImGui::Button("Close")) {
                rebind_pending_confirm_index_.reset();
                ImGui::CloseCurrentPopup();
            }
            ImGui::EndPopup();
            return;
        }

        const std::string old_target_str = static_cast<std::string>(rebind_old_target_);
        ImGui::Text("Rebind: %s.%s", old_target_str.c_str(), rebind_old_property_.c_str());
        if (ImGui::Checkbox("Show other compatible properties", &rebind_show_other_properties_)) {
            rebind_candidates_valid_ = false;
            rebind_pending_confirm_index_.reset();
        }
        ImGui::SetNextItemWidth(380.0f);
        ImGui::InputTextWithHint("##RebindFilter", "Filter target path or property...", &rebind_filter_);
        ImGui::Separator();

        if (!rebind_candidates_valid_ ||
            rebind_cached_instance_id_ != node->GetInstanceId() ||
            rebind_cached_old_target_ != rebind_old_target_ ||
            rebind_cached_old_property_ != rebind_old_property_ ||
            rebind_cached_show_other_ != rebind_show_other_properties_ ||
            rebind_cached_scene_version_ != scene_version) {
            rebind_candidates_ = CollectRebindCandidates(node, source_record, rebind_show_other_properties_);
            rebind_cached_instance_id_ = node->GetInstanceId();
            rebind_cached_old_target_ = rebind_old_target_;
            rebind_cached_old_property_ = rebind_old_property_;
            rebind_cached_show_other_ = rebind_show_other_properties_;
            rebind_cached_scene_version_ = scene_version;
            rebind_candidates_valid_ = true;
            rebind_pending_confirm_index_.reset();
        }

        ImGui::BeginChild("RebindCandidates", ImVec2(520.0f, 240.0f), true);
        std::size_t shown = 0;
        for (std::size_t idx = 0; idx < rebind_candidates_.size(); ++idx) {
            const auto& cand = rebind_candidates_[idx];
            const std::string cand_path = static_cast<std::string>(cand.target);
            std::string display = fmt::format(
                    "{} {}.{}  ({})",
                    FormatConfidenceBadge(cand.confidence),
                    cand_path,
                    cand.property,
                    cand.node_type);
            if (cand.value_would_change) {
                display += fmt::format("  [Value: {} -> {}]",
                                       cand.original_value_preview,
                                       cand.expected_effective_value_preview);
            }
            if (cand.slot_occupied) {
                display += "  [Overwrites existing]";
            }
            if (!rebind_filter_.empty() &&
                !ContainsPropertyFilterCaseInsensitive(display, rebind_filter_)) {
                continue;
            }
            ++shown;
            ImGui::PushID(static_cast<int>(idx));
            const bool is_selected =
                    rebind_pending_confirm_index_.has_value() && *rebind_pending_confirm_index_ == idx;
            if (ImGui::Selectable(display.c_str(), is_selected)) {
                if (cand.value_would_change) {
                    rebind_pending_confirm_index_ = idx;
                } else if (!play_active && RebindOverrideWarning(
                                   node,
                                   rebind_old_target_,
                                   rebind_old_property_,
                                   cand.target,
                                   cand.property,
                                   context)) {
                    InvalidateRepairPlanDisplayCache();
                    rebind_pending_confirm_index_.reset();
                    ImGui::CloseCurrentPopup();
                }
            }
            if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayNormal | ImGuiHoveredFlags_NoSharedDelay)) {
                ImGui::BeginTooltip();
                ImGui::Text("%s", FormatMatchReasonLabel(cand.match_reason));
                if (cand.value_would_change) {
                    ImGui::Text("Value will change: %s -> %s",
                                cand.original_value_preview.c_str(),
                                cand.expected_effective_value_preview.c_str());
                }
                ImGui::EndTooltip();
            }
            ImGui::PopID();
        }
        if (shown == 0) {
            ImGui::TextDisabled("No compatible editable target properties found.");
        }
        ImGui::EndChild();

        if (rebind_pending_confirm_index_.has_value() &&
            *rebind_pending_confirm_index_ < rebind_candidates_.size()) {
            const auto& pending = rebind_candidates_[*rebind_pending_confirm_index_];
            const std::string pending_path = static_cast<std::string>(pending.target);
            ImGui::Separator();
            ImGui::PushStyleColor(ImGuiCol_Text, ImVec4(1.0f, 0.78f, 0.30f, 1.0f));
            ImGui::TextWrapped("Confirm value change on %s.%s: %s -> %s",
                               pending_path.c_str(),
                               pending.property.c_str(),
                               pending.original_value_preview.c_str(),
                               pending.expected_effective_value_preview.c_str());
            ImGui::PopStyleColor();
            if (play_active) {
                ImGui::BeginDisabled();
            }
            if (ImGui::Button("Confirm Rebind")) {
                if (RebindOverrideWarning(
                            node,
                            rebind_old_target_,
                            rebind_old_property_,
                            pending.target,
                            pending.property,
                            context)) {
                    InvalidateRepairPlanDisplayCache();
                    rebind_pending_confirm_index_.reset();
                    ImGui::CloseCurrentPopup();
                }
            }
            if (play_active) {
                ImGui::EndDisabled();
            }
            ImGui::SameLine();
            if (ImGui::Button("Clear Selection")) {
                rebind_pending_confirm_index_.reset();
            }
        }

        if (ImGui::Button("Cancel")) {
            rebind_pending_confirm_index_.reset();
            ImGui::CloseCurrentPopup();
        }
        ImGui::EndPopup();
    }

    if (open_reattach_popup_) {
        ImGui::OpenPopup("ReattachAttachmentPopup");
        open_reattach_popup_ = false;
    }

    if (ImGui::BeginPopupModal("ReattachAttachmentPopup",
                               nullptr,
                               ImGuiWindowFlags_AlwaysAutoResize | ImGuiWindowFlags_NoSavedSettings)) {
        UnresolvedInstanceAttachment source_att;
        if (!node->TryGetUnresolvedInstanceAttachment(reattach_attachment_id_, &source_att)) {
            ImGui::TextDisabled("Unresolved attachment entry no longer exists.");
            if (ImGui::Button("Close")) {
                ImGui::CloseCurrentPopup();
            }
            ImGui::EndPopup();
            return;
        }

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
        ImGui::SetNextItemWidth(380.0f);
        ImGui::InputText("Node name", &reattach_target_name_);
        ImGui::SetNextItemWidth(380.0f);
        ImGui::InputTextWithHint("##ReattachFilter", "Filter mount parent path...", &reattach_filter_);
        ImGui::Separator();

        ImGui::BeginChild("ReattachCandidates", ImVec2(500.0f, 220.0f), true);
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
                    "{} {}  ({}){}",
                    FormatConfidenceBadge(cand.confidence),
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
            } else if (!play_active && ImGui::Selectable(display.c_str())) {
                if (ReattachUnresolvedAttachmentWarning(
                            node,
                            reattach_attachment_id_,
                            cand_path,
                            reattach_target_name_,
                            context)) {
                    InvalidateRepairPlanDisplayCache();
                    ImGui::CloseCurrentPopup();
                }
            }
            if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayNormal | ImGuiHoveredFlags_NoSharedDelay)) {
                ImGui::SetTooltip("%s", FormatMatchReasonLabel(cand.match_reason));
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

std::vector<Node*> EditorInspector::CollectGroupTargetNodes() const {
    std::vector<Node*> nodes;
    std::vector<ObjectID> seen_ids;
    auto push_cache = [&](const VariantCache& target_cache) -> bool {
        auto* node = target_cache.object != nullptr ? Object::PointerCastTo<Node>(target_cache.object) : nullptr;
        if (node == nullptr || node->IsDeletedInUndo()) {
            return false;
        }
        const ObjectID id = node->GetInstanceId();
        if (std::find(seen_ids.begin(), seen_ids.end(), id) == seen_ids.end()) {
            seen_ids.push_back(id);
            nodes.push_back(node);
        }
        return true;
    };

    if (!target_caches_.empty()) {
        nodes.reserve(target_caches_.size());
        for (const auto& target_cache : target_caches_) {
            if (!target_cache || !push_cache(*target_cache)) {
                return {};
            }
        }
    } else {
        if (!push_cache(cache_)) {
            return {};
        }
    }
    return nodes;
}

bool EditorInspector::AreGroupTargetsReadOnly(
        const std::vector<Node*>& nodes,
        EngineContext* context) const {
    if (nodes.empty()) {
        return true;
    }
    Editor* editor = Editor::GetInstanceOrNull();
    EngineContext* effective_context =
            context != nullptr ? context : (editor != nullptr ? editor->GetEngineContext() : nullptr);
    if ((editor != nullptr && editor->IsPlayActiveOrResetPending()) ||
        (effective_context != nullptr && effective_context->IsScenePlayActive())) {
        return true;
    }
    for (const Node* node : nodes) {
        if (node == nullptr || node->IsDeletedInUndo()) {
            return true;
        }
        if (editor != nullptr && editor->IsRuntimeNode(node)) {
            return true;
        }
        std::string edit_error;
        if (!node->CanEditProperty("groups", &edit_error)) {
            return true;
        }
    }
    return false;
}

InspectorGroupsSummary EditorInspector::InspectGroups(const Node* scope_root) const {
    InspectorGroupsSummary summary;
    const std::vector<Node*> nodes = CollectGroupTargetNodes();
    if (nodes.empty()) {
        return summary;
    }

    summary.visible = true;
    summary.target_count = nodes.size();
    summary.is_multi_target = nodes.size() > 1;
    summary.read_only = AreGroupTargetsReadOnly(nodes);

    Editor* editor = Editor::GetInstanceOrNull();
    const Node* edited_scene_root =
            scope_root != nullptr
                    ? scope_root
                    : (editor != nullptr ? editor->GetEditedSceneRoot() : nullptr);
    summary.edit_scope = DescribeEditScope(nodes, edited_scene_root, summary.read_only);

    struct GroupCounts {
        std::size_t total_count{0};
        std::size_t persistent_count{0};
        std::size_t runtime_count{0};
    };
    std::map<std::string, GroupCounts> group_counts;

    bool any_rejected = false;
    bool any_authored = false;
    bool any_inherited = false;
    bool any_modified = false;

    for (Node* node : nodes) {
        const std::vector<NodeGroupInfo> infos = node->GetGroupInfos();
        for (const auto& info : infos) {
            auto& counts = group_counts[info.name];
            ++counts.total_count;
            if (info.persistent) {
                ++counts.persistent_count;
            }
            if (info.runtime) {
                ++counts.runtime_count;
            }
        }

        const bool has_persistent = !node->GetPersistentGroups().empty();
        if (!summary.read_only && has_persistent) {
            summary.can_clear_all = true;
        }

        const bool is_runtime_node = editor != nullptr && editor->IsRuntimeNode(node);
        SceneInstanceOverrideTarget override_target;
        if (!is_runtime_node) {
            override_target = Node::ResolvePropertyOverrideTarget(node, edited_scene_root);
        }

        if (override_target.IsValid()) {
            summary.is_scene_instance_property = true;
            PropertyOverride record;
            if (override_target.instance_root->TryGetPropertyOverrideRecord(
                        override_target.target_path, "groups", &record)) {
                if (record.status == PropertyOverrideStatus::Applied) {
                    any_authored = true;
                    if (!summary.read_only) {
                        summary.can_revert_to_source = true;
                    }
                    if (!has_persistent) {
                        summary.has_explicit_empty_override = true;
                    }
                } else if (record.status == PropertyOverrideStatus::Rejected) {
                    any_rejected = true;
                    if (!summary.read_only) {
                        summary.can_revert_to_source = true;
                    }
                }
            } else if (has_persistent) {
                any_inherited = true;
            }
        } else if (has_persistent) {
            any_modified = true;
        }
    }

    if (any_rejected) {
        summary.provenance = PropertyProvenance::RejectedOverride;
    } else if (any_authored) {
        summary.provenance = PropertyProvenance::AuthoredOverride;
    } else if (any_inherited) {
        summary.provenance = PropertyProvenance::InheritedValue;
    } else if (any_modified) {
        summary.provenance = PropertyProvenance::ModifiedFromDefault;
    } else {
        summary.provenance = PropertyProvenance::ClassDefault;
    }

    summary.chips.reserve(group_counts.size());
    for (const auto& [name, counts] : group_counts) {
        InspectorGroupChip chip;
        chip.name = name;
        chip.in_all_targets = counts.total_count == nodes.size();
        chip.has_persistent = counts.persistent_count > 0;
        chip.persistent_in_all = counts.persistent_count == nodes.size();
        chip.has_runtime = counts.runtime_count > 0;
        chip.runtime_only = counts.persistent_count == 0 && counts.runtime_count > 0;
        summary.chips.push_back(std::move(chip));
    }

    const Node* suggestion_scope_root = scope_root;
    if (suggestion_scope_root == nullptr && editor != nullptr) {
        suggestion_scope_root = summary.read_only ? editor->GetActiveSceneRoot()
                                                  : editor->GetEditedSceneRoot();
    }
    if (suggestion_scope_root != nullptr) {
        if (const SceneTree* tree = suggestion_scope_root->GetTree(); tree != nullptr) {
            const std::vector<std::string> scene_groups = tree->GetGroupNames(suggestion_scope_root);
            summary.autocomplete_suggestions.reserve(scene_groups.size());
            for (const std::string& candidate : scene_groups) {
                const auto it = group_counts.find(candidate);
                if (it != group_counts.end() && it->second.persistent_count == nodes.size()) {
                    continue;
                }
                summary.autocomplete_suggestions.push_back(candidate);
            }
        }
    }

    return summary;
}

bool EditorInspector::AddPersistentGroupToTargets(
        std::string_view group,
        EngineContext* context) {
    groups_error_notice_.clear();
    const std::vector<Node*> nodes = CollectGroupTargetNodes();
    if (nodes.empty() || AreGroupTargetsReadOnly(nodes, context)) {
        groups_error_notice_ = "Groups are read-only in the current mode.";
        return false;
    }
    if (!Node::IsValidGroupName(group)) {
        groups_error_notice_ =
                "Invalid group name (non-empty UTF-8, <= 256 bytes, no leading/trailing spaces or control characters).";
        return false;
    }

    std::vector<std::unique_ptr<SceneCommand>> commands;
    commands.reserve(nodes.size());
    for (Node* node : nodes) {
        if (auto cmd = MakeAddNodeToGroupCommand(node, group)) {
            commands.push_back(std::move(cmd));
        }
    }
    if (commands.empty()) {
        return false;
    }

    Editor* editor = Editor::GetInstanceOrNull();
    EngineContext* effective_context =
            context != nullptr ? context : (editor != nullptr ? editor->GetEngineContext() : nullptr);

    std::unique_ptr<SceneCommand> command =
            commands.size() == 1
                    ? std::move(commands.front())
                    : std::make_unique<CompoundSceneCommand>(
                              fmt::format("Add Group '{}' ({} nodes)", group, commands.size()),
                              std::move(commands),
                              /*allow_merge=*/false,
                              /*merge_group_id=*/0);

    const bool ok = effective_context != nullptr
                            ? effective_context->ExecuteSceneCommand(std::move(command))
                            : command->Do();
    if (!ok) {
        groups_error_notice_ = fmt::format("Failed to add group '{}'.", group);
    }
    return ok;
}

bool EditorInspector::RemovePersistentGroupFromTargets(
        std::string_view group,
        EngineContext* context) {
    groups_error_notice_.clear();
    const std::vector<Node*> nodes = CollectGroupTargetNodes();
    if (nodes.empty() || AreGroupTargetsReadOnly(nodes, context)) {
        groups_error_notice_ = "Groups are read-only in the current mode.";
        return false;
    }
    if (!Node::IsValidGroupName(group)) {
        return false;
    }

    std::vector<std::unique_ptr<SceneCommand>> commands;
    commands.reserve(nodes.size());
    for (Node* node : nodes) {
        if (auto cmd = MakeRemoveNodeFromGroupCommand(node, group)) {
            commands.push_back(std::move(cmd));
        }
    }
    if (commands.empty()) {
        return false;
    }

    Editor* editor = Editor::GetInstanceOrNull();
    EngineContext* effective_context =
            context != nullptr ? context : (editor != nullptr ? editor->GetEngineContext() : nullptr);

    std::unique_ptr<SceneCommand> command =
            commands.size() == 1
                    ? std::move(commands.front())
                    : std::make_unique<CompoundSceneCommand>(
                              fmt::format("Remove Group '{}' ({} nodes)", group, commands.size()),
                              std::move(commands),
                              /*allow_merge=*/false,
                              /*merge_group_id=*/0);

    const bool ok = effective_context != nullptr
                            ? effective_context->ExecuteSceneCommand(std::move(command))
                            : command->Do();
    if (!ok) {
        groups_error_notice_ = fmt::format("Failed to remove group '{}'.", group);
    }
    return ok;
}

bool EditorInspector::ClearPersistentGroupsOnTargets(EngineContext* context) {
    groups_error_notice_.clear();
    const std::vector<Node*> nodes = CollectGroupTargetNodes();
    if (nodes.empty() || AreGroupTargetsReadOnly(nodes, context)) {
        groups_error_notice_ = "Groups are read-only in the current mode.";
        return false;
    }

    std::vector<std::unique_ptr<SceneCommand>> commands;
    commands.reserve(nodes.size());
    for (Node* node : nodes) {
        if (node->GetPersistentGroups().empty()) {
            continue;
        }
        commands.push_back(std::make_unique<SetNodePropertyCommand>(
                node->GetInstanceId(),
                "groups",
                Variant(std::vector<std::string>{}),
                /*allow_merge=*/false,
                "Clear Groups"));
    }
    if (commands.empty()) {
        return false;
    }

    Editor* editor = Editor::GetInstanceOrNull();
    EngineContext* effective_context =
            context != nullptr ? context : (editor != nullptr ? editor->GetEngineContext() : nullptr);

    std::unique_ptr<SceneCommand> command =
            commands.size() == 1
                    ? std::move(commands.front())
                    : std::make_unique<CompoundSceneCommand>(
                              fmt::format("Clear Groups ({} nodes)", commands.size()),
                              std::move(commands),
                              /*allow_merge=*/false,
                              /*merge_group_id=*/0);

    const bool ok = effective_context != nullptr
                            ? effective_context->ExecuteSceneCommand(std::move(command))
                            : command->Do();
    if (!ok) {
        groups_error_notice_ = "Failed to clear persistent groups.";
    }
    return ok;
}

bool EditorInspector::RevertGroupsToSource(EngineContext* context) {
    groups_error_notice_.clear();
    const std::vector<Node*> nodes = CollectGroupTargetNodes();
    if (nodes.empty() || AreGroupTargetsReadOnly(nodes, context)) {
        groups_error_notice_ = "Groups are read-only in the current mode.";
        return false;
    }

    Editor* editor = Editor::GetInstanceOrNull();
    const Node* edited_scene_root = editor != nullptr ? editor->GetEditedSceneRoot() : nullptr;

    std::vector<std::unique_ptr<SceneCommand>> commands;
    commands.reserve(nodes.size());
    for (Node* node : nodes) {
        const SceneInstanceOverrideTarget resolved =
                Node::ResolvePropertyOverrideTarget(node, edited_scene_root);
        if (!resolved.IsValid()) {
            continue;
        }
        PropertyOverride record;
        if (!resolved.instance_root->TryGetPropertyOverrideRecord(
                    resolved.target_path, "groups", &record)) {
            continue;
        }
        if (record.status != PropertyOverrideStatus::Applied &&
            record.status != PropertyOverrideStatus::Rejected) {
            continue;
        }
        commands.push_back(std::make_unique<ClearPropertyOverrideCommand>(
                resolved.instance_root->GetInstanceId(),
                resolved.target_path,
                "groups"));
    }
    if (commands.empty()) {
        return false;
    }

    EngineContext* effective_context =
            context != nullptr ? context : (editor != nullptr ? editor->GetEngineContext() : nullptr);

    std::unique_ptr<SceneCommand> command =
            commands.size() == 1
                    ? std::move(commands.front())
                    : std::make_unique<CompoundSceneCommand>(
                              fmt::format("Revert groups ({} nodes)", commands.size()),
                              std::move(commands),
                              /*allow_merge=*/false,
                              /*merge_group_id=*/0);

    const bool ok = effective_context != nullptr
                            ? effective_context->ExecuteSceneCommand(std::move(command))
                            : command->Do();
    if (!ok) {
        groups_error_notice_ = "Failed to revert groups override.";
    }
    return ok;
}

void EditorInspector::DrawGroupsSection() {
    const InspectorGroupsSummary summary = InspectGroups();
    if (!summary.visible) {
        return;
    }

    if (!property_filter_.empty()) {
        bool matches_filter = ContainsPropertyFilterCaseInsensitive("groups", property_filter_);
        if (!matches_filter) {
            for (const auto& chip : summary.chips) {
                if (ContainsPropertyFilterCaseInsensitive(chip.name, property_filter_)) {
                    matches_filter = true;
                    break;
                }
            }
        }
        if (!matches_filter) {
            return;
        }
    }

    ImGui::PushID("InspectorGroupsSection");
    if (!ImGui::CollapsingHeader("Groups", ImGuiTreeNodeFlags_DefaultOpen)) {
        ImGui::PopID();
        return;
    }

    if (summary.edit_scope.kind == InspectorEditScopeKind::InstanceRootOverride ||
        summary.edit_scope.kind == InspectorEditScopeKind::InheritedNodeOverride) {
        ImGui::PushTextWrapPos(0.0f);
        ImGui::TextColored(ImVec4(0.38f, 0.74f, 1.0f, 1.0f),
                           "%s %s",
                           ICON_MDI_LINK_VARIANT,
                           summary.edit_scope.badge_text.c_str());
        ImGui::PopTextWrapPos();
        if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayShort | ImGuiHoveredFlags_NoSharedDelay)) {
            ImGui::BeginTooltip();
            ImGui::PushTextWrapPos(ImGui::GetFontSize() * 28.0f);
            ImGui::TextUnformatted(summary.edit_scope.detail_text.c_str());
            ImGui::PopTextWrapPos();
            ImGui::EndTooltip();
        }
    }

    if (summary.read_only) {
        ImGui::TextDisabled("Read-only in Play Mode");
    } else if (summary.provenance == PropertyProvenance::AuthoredOverride) {
        ImGui::TextColored(ImVec4(0.35f, 0.72f, 1.0f, 1.0f),
                           "%s",
                           summary.has_explicit_empty_override ? "Override (Cleared)" : "Override");
    } else if (summary.provenance == PropertyProvenance::RejectedOverride) {
        ImGui::TextColored(ImVec4(0.95f, 0.55f, 0.25f, 1.0f), "Rejected Override");
    } else if (summary.provenance == PropertyProvenance::InheritedValue) {
        ImGui::TextDisabled("Inherited");
    }

    if (summary.can_revert_to_source) {
        ImGui::SameLine();
        if (SmallLiteralTextButton("GroupsRevert", "Revert")) {
            RevertGroupsToSource();
        }
        if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayNormal | ImGuiHoveredFlags_NoSharedDelay)) {
            ImGui::SetTooltip("Revert persistent groups override to source scene");
        }
    }
    if (summary.can_clear_all) {
        if (summary.read_only ||
            summary.provenance == PropertyProvenance::AuthoredOverride ||
            summary.provenance == PropertyProvenance::RejectedOverride ||
            summary.provenance == PropertyProvenance::InheritedValue ||
            summary.can_revert_to_source) {
            ImGui::SameLine();
        }
        if (SmallLiteralTextButton("GroupsClear", "Clear")) {
            ClearPersistentGroupsOnTargets();
        }
        if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayNormal | ImGuiHoveredFlags_NoSharedDelay)) {
            ImGui::SetTooltip("Clear persistent groups (writes explicit [] override on scene instances)");
        }
    }

    if (summary.chips.empty()) {
        ImGui::TextDisabled("%s",
                            summary.has_explicit_empty_override
                                    ? "None (explicit empty override)"
                                    : "No groups");
    } else {
        std::string pending_remove;
        const float wrap_x = ImGui::GetWindowPos().x + ImGui::GetWindowContentRegionMax().x;
        const ImGuiStyle& style = ImGui::GetStyle();
        const float remove_btn_width =
                ImGui::CalcTextSize("x", nullptr, false).x + style.FramePadding.x * 2.0f + 2.0f;
        ImGui::PushID("GroupChips");
        for (std::size_t idx = 0; idx < summary.chips.size(); ++idx) {
            const InspectorGroupChip& chip = summary.chips[idx];
            PushRawStringID(chip.name);

            std::string chip_label = chip.name;
            if (chip.has_runtime) {
                chip_label += " [Runtime]";
            }
            if (summary.is_multi_target && !chip.in_all_targets) {
                chip_label += "*";
            }

            const bool removable = !summary.read_only && chip.has_persistent;
            const float chip_width =
                    ImGui::CalcTextSize(chip_label.data(), chip_label.data() + chip_label.size(), false).x +
                    style.FramePadding.x * 2.0f +
                    (removable ? remove_btn_width : 0.0f);
            if (idx > 0 && ImGui::GetItemRectMax().x + style.ItemSpacing.x + chip_width < wrap_x) {
                ImGui::SameLine(0.0f, style.ItemSpacing.x);
            }

            if (chip.runtime_only) {
                ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.28f, 0.34f, 0.42f, 0.65f));
                ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ImVec4(0.28f, 0.34f, 0.42f, 0.65f));
                ImGui::PushStyleColor(ImGuiCol_ButtonActive, ImVec4(0.28f, 0.34f, 0.42f, 0.65f));
                SmallLiteralTextButton("GroupChip", chip_label);
                ImGui::PopStyleColor(3);
                if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayNormal | ImGuiHoveredFlags_NoSharedDelay)) {
                    ImGui::SetTooltip("Runtime-only group (not saved to .jscn; read-only in Inspector)");
                }
            } else {
                SmallLiteralTextButton("GroupChip", chip_label);
                if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayNormal | ImGuiHoveredFlags_NoSharedDelay)) {
                    if (chip.has_runtime) {
                        ImGui::SetTooltip("Persistent + Runtime group. Removing here clears persistent membership and preserves runtime membership.");
                    } else if (summary.is_multi_target && !chip.persistent_in_all) {
                        ImGui::SetTooltip("Persistent group assigned to part of the current selection.");
                    } else {
                        ImGui::SetTooltip("Persistent group saved in .jscn.");
                    }
                }
                if (removable) {
                    ImGui::SameLine(0.0f, 2.0f);
                    if (SmallLiteralTextButton("GroupRemove", "x")) {
                        pending_remove = chip.name;
                    }
                    if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayNormal | ImGuiHoveredFlags_NoSharedDelay)) {
                        ImGui::SetTooltip("Remove persistent group '%s'", chip.name.c_str());
                    }
                }
            }
            ImGui::PopID();
        }
        ImGui::PopID();
        if (!pending_remove.empty()) {
            RemovePersistentGroupFromTargets(pending_remove);
        }
    }

    if (!summary.read_only) {
        const float add_button_width = ImGui::CalcTextSize("Add").x + ImGui::GetStyle().FramePadding.x * 2.0f;
        const float input_width = std::max(
                64.0f,
                ImGui::GetContentRegionAvail().x - add_button_width - ImGui::GetStyle().ItemSpacing.x);
        ImGui::SetNextItemWidth(input_width);
        const bool submitted = ImGui::InputTextWithHint(
                "##GroupAddInput",
                "Add group...",
                &groups_add_input_,
                ImGuiInputTextFlags_EnterReturnsTrue);
        ImGui::SameLine();
        const bool clicked_add = ImGui::Button("Add");
        if ((submitted || clicked_add) && !groups_add_input_.empty()) {
            if (AddPersistentGroupToTargets(groups_add_input_)) {
                groups_add_input_.clear();
            }
        }

        if (!summary.autocomplete_suggestions.empty()) {
            std::vector<std::string> filtered_suggestions;
            for (const std::string& suggestion : summary.autocomplete_suggestions) {
                if (groups_add_input_.empty() ||
                    ContainsPropertyFilterCaseInsensitive(suggestion, groups_add_input_)) {
                    filtered_suggestions.push_back(suggestion);
                    if (filtered_suggestions.size() >= 6) {
                        break;
                    }
                }
            }
            if (!filtered_suggestions.empty()) {
                std::string pending_add;
                const float wrap_x = ImGui::GetWindowPos().x + ImGui::GetWindowContentRegionMax().x;
                const ImGuiStyle& style = ImGui::GetStyle();
                ImGui::TextDisabled("Existing:");
                ImGui::PushID("GroupSuggestions");
                for (const std::string& suggestion : filtered_suggestions) {
                    const float suggestion_width =
                            ImGui::CalcTextSize(suggestion.data(), suggestion.data() + suggestion.size(), false).x +
                            style.FramePadding.x * 2.0f;
                    if (ImGui::GetItemRectMax().x + style.ItemSpacing.x + suggestion_width < wrap_x) {
                        ImGui::SameLine(0.0f, style.ItemSpacing.x);
                    }
                    PushRawStringID(suggestion);
                    if (SmallLiteralTextButton("GroupSuggestion", suggestion)) {
                        pending_add = suggestion;
                    }
                    ImGui::PopID();
                }
                ImGui::PopID();
                if (!pending_add.empty() && AddPersistentGroupToTargets(pending_add)) {
                    groups_add_input_.clear();
                }
            }
        }
    }

    if (!groups_error_notice_.empty()) {
        ImGui::TextColored(ImVec4(0.95f, 0.35f, 0.35f, 1.0f), "%s", groups_error_notice_.c_str());
    }

    ImGui::Separator();
    ImGui::PopID();
}

namespace {

std::string ExtractInspectorFilename(const std::string& path) {
    const std::size_t slash = path.find_last_of("/\\");
    if (slash == std::string::npos || slash + 1 >= path.size()) {
        return path;
    }
    return path.substr(slash + 1);
}

const char* StableIdentitySourceLabel(StableIdentitySource source) {
    switch (source) {
        case StableIdentitySource::Authored:
            return "Authored";
        case StableIdentitySource::InstanceScoped:
            return "InstanceScoped";
        case StableIdentitySource::PathFallback:
            return "PathFallback";
    }
    return "PathFallback";
}

} // namespace

InspectorEditScopeInfo EditorInspector::DescribeEditScope(
        const std::vector<Node*>& nodes,
        const Node* edited_scene_root,
        bool is_runtime_or_play) {
    InspectorEditScopeInfo info;
    if (nodes.empty()) {
        return info;
    }
    if (is_runtime_or_play) {
        info.kind = InspectorEditScopeKind::RuntimeReadOnly;
        info.badge_text = "Runtime Clone (Read-Only)";
        info.detail_text = "Play Mode is active. Scene authoring edits are disabled.";
        return info;
    }

    auto describe_single = [&](Node* node) -> InspectorEditScopeInfo {
        InspectorEditScopeInfo single;
        if (node == nullptr) {
            return single;
        }
        const SceneInstanceOverrideTarget override_target =
                Node::ResolvePropertyOverrideTarget(node, edited_scene_root);
        if (!override_target.IsValid() || override_target.instance_root == nullptr) {
            single.kind = InspectorEditScopeKind::SourceLocalNode;
            single.badge_text = "Source Scene (Direct Edit)";
            single.detail_text = "Edits modify this node directly in the current scene file.";
            return single;
        }

        const Node* owner = override_target.instance_root;
        single.owning_instance_name = owner->GetName();
        if (owner->GetSceneInstance().IsValid()) {
            single.source_scene_path = owner->GetSceneInstance()->GetPath();
        }
        single.relative_override_path = static_cast<std::string>(override_target.target_path);
        const std::string file_label = single.source_scene_path.empty()
                ? std::string("source scene")
                : ExtractInspectorFilename(single.source_scene_path);
        if (owner == node) {
            single.kind = InspectorEditScopeKind::InstanceRootOverride;
            single.badge_text = "Instance Override: " + owner->GetName();
            single.detail_text =
                    "Edits apply ONLY to instance '" + owner->GetName() + "'. Source '" +
                    file_label + "' and sibling instances remain untouched.";
        } else {
            single.kind = InspectorEditScopeKind::InheritedNodeOverride;
            single.badge_text = "Instance Override: " + owner->GetName() + " -> " +
                                single.relative_override_path;
            single.detail_text =
                    "Inherited from '" + file_label + "'. Edits are stored as instance-only overrides on '" +
                    owner->GetName() + "'; source asset and sibling instances remain untouched.";
        }
        return single;
    };

    if (nodes.size() == 1) {
        return describe_single(nodes.front());
    }

    const InspectorEditScopeInfo first = describe_single(nodes.front());
    bool all_same_kind = true;
    bool all_same_owner = true;
    for (std::size_t i = 1; i < nodes.size(); ++i) {
        const InspectorEditScopeInfo cur = describe_single(nodes[i]);
        if (cur.kind != first.kind) {
            all_same_kind = false;
        }
        if (cur.owning_instance_name != first.owning_instance_name ||
            cur.source_scene_path != first.source_scene_path) {
            all_same_owner = false;
        }
    }
    if (all_same_kind && first.kind == InspectorEditScopeKind::SourceLocalNode) {
        info.kind = InspectorEditScopeKind::SourceLocalNode;
        info.badge_text = fmt::format("Source Scene ({} Local Nodes)", nodes.size());
        info.detail_text = "Edits modify all selected local nodes directly in the current scene.";
        return info;
    }
    if (all_same_kind && all_same_owner &&
        (first.kind == InspectorEditScopeKind::InstanceRootOverride ||
         first.kind == InspectorEditScopeKind::InheritedNodeOverride)) {
        info = first;
        info.badge_text = fmt::format("Instance Override: {} ({} nodes)", first.owning_instance_name, nodes.size());
        return info;
    }
    info.kind = InspectorEditScopeKind::MixedMultiSelection;
    info.badge_text = fmt::format("Mixed Edit Scope ({} nodes)", nodes.size());
    info.detail_text =
            "Selection mixes local nodes and/or multiple scene instances. Local nodes edit directly; "
            "instance nodes write isolated per-instance overrides without modifying source assets.";
    return info;
}

InspectorIdentitySummary EditorInspector::InspectIdentity(const Node* scope_root) const {
    InspectorIdentitySummary summary;
    const std::vector<Node*> nodes = CollectGroupTargetNodes();
    if (nodes.empty()) {
        return summary;
    }

    Editor* editor = Editor::GetInstanceOrNull();
    const Node* edited_scene_root =
            scope_root != nullptr
                    ? scope_root
                    : (editor != nullptr ? editor->GetEditedSceneRoot() : nullptr);

    bool read_only = false;
    EngineContext* context = editor != nullptr ? editor->GetEngineContext() : nullptr;
    if ((editor != nullptr && editor->IsPlayActiveOrResetPending()) ||
        (context != nullptr && context->IsScenePlayActive())) {
        read_only = true;
    }
    for (const Node* node : nodes) {
        if (node == nullptr || node->IsDeletedInUndo() ||
            (editor != nullptr && editor->IsRuntimeNode(node)) ||
            !node->CanEditProperty("stable_id")) {
            read_only = true;
            break;
        }
    }

    summary.visible = true;
    summary.read_only = read_only;
    summary.is_multi_target = nodes.size() > 1;
    summary.target_count = nodes.size();
    summary.edit_scope = DescribeEditScope(nodes, edited_scene_root, read_only);

    for (const Node* node : nodes) {
        if (node->GetStableId().empty()) {
            ++summary.missing_stable_id_count;
        }
        const ResolvedStableIdentity resolved = ResolveNodeStableIdentity(node, edited_scene_root);
        if (resolved.source == StableIdentitySource::PathFallback) {
            ++summary.path_fallback_count;
        }
    }

    if (nodes.size() == 1) {
        Node* node = nodes.front();
        summary.authored_stable_id = node->GetStableId();
        const ResolvedStableIdentity resolved = ResolveNodeStableIdentity(node, edited_scene_root);
        summary.resolved_stable_key = resolved.stable_key;
        summary.resolved_stable_id = resolved.stable_id;
        summary.resolved_stable_id_hex = fmt::format("0x{:016x}", resolved.stable_id);
        summary.source = resolved.source;

        const bool is_runtime = editor != nullptr && editor->IsRuntimeNode(node);
        SceneInstanceOverrideTarget override_target;
        if (!is_runtime) {
            override_target = Node::ResolvePropertyOverrideTarget(node, edited_scene_root);
        }
        if (override_target.IsValid()) {
            summary.is_scene_instance_property = true;
            PropertyOverride record;
            if (override_target.instance_root->TryGetPropertyOverrideRecord(
                        override_target.target_path, "stable_id", &record)) {
                if (record.status == PropertyOverrideStatus::Applied) {
                    summary.stable_id_provenance = PropertyProvenance::AuthoredOverride;
                    summary.can_revert_stable_id_to_source = !read_only;
                } else if (record.status == PropertyOverrideStatus::Rejected) {
                    summary.stable_id_provenance = PropertyProvenance::RejectedOverride;
                    summary.can_revert_stable_id_to_source = !read_only;
                }
            } else if (!summary.authored_stable_id.empty()) {
                summary.stable_id_provenance = PropertyProvenance::InheritedValue;
            }
        } else if (!summary.authored_stable_id.empty()) {
            summary.stable_id_provenance = PropertyProvenance::ModifiedFromDefault;
        }

        // Check duplicate resolved stable_id across edited_scene_root so collisions surface immediately.
        if (edited_scene_root != nullptr && resolved.stable_id != 0) {
            auto scan_dups = [&](const Node* cursor, auto&& self_ref) -> void {
                if (cursor == nullptr) {
                    return;
                }
                if (cursor != node) {
                    const ResolvedStableIdentity other = ResolveNodeStableIdentity(cursor, edited_scene_root);
                    if (other.stable_id == resolved.stable_id ||
                        (!resolved.stable_key.empty() && other.stable_key == resolved.stable_key)) {
                        summary.duplicate_node_paths.push_back(CanonicalScenePath(cursor, edited_scene_root));
                    }
                }
                for (std::size_t i = 0; i < cursor->GetChildCount(); ++i) {
                    self_ref(cursor->GetChild(static_cast<int>(i)), self_ref);
                }
            };
            scan_dups(edited_scene_root, scan_dups);
            summary.has_duplicate_resolved_id = !summary.duplicate_node_paths.empty();
        }
    }

    return summary;
}

bool EditorInspector::SetStableIdOnTargets(std::string_view stable_id, EngineContext* context) {
    identity_error_notice_.clear();
    const std::vector<Node*> nodes = CollectGroupTargetNodes();
    if (nodes.empty()) {
        identity_error_notice_ = "No target node selected.";
        return false;
    }
    Editor* editor = Editor::GetInstanceOrNull();
    EngineContext* effective_context =
            context != nullptr ? context : (editor != nullptr ? editor->GetEngineContext() : nullptr);
    if ((editor != nullptr && editor->IsPlayActiveOrResetPending()) ||
        (effective_context != nullptr && effective_context->IsScenePlayActive())) {
        identity_error_notice_ = "Stable ID is read-only while Play Mode is active.";
        return false;
    }
    if (!Node::IsValidStableId(stable_id)) {
        identity_error_notice_ =
                "Invalid stable_id (<= 128 bytes, no leading/trailing spaces, no '::', no control characters).";
        return false;
    }

    const std::string value_str(stable_id);
    std::vector<std::unique_ptr<SceneCommand>> commands;
    commands.reserve(nodes.size());
    for (Node* node : nodes) {
        if (node == nullptr || node->IsDeletedInUndo() ||
            (editor != nullptr && editor->IsRuntimeNode(node))) {
            identity_error_notice_ = "Target node is read-only.";
            return false;
        }
        std::string edit_err;
        if (!node->CanEditProperty("stable_id", &edit_err)) {
            identity_error_notice_ = edit_err.empty() ? "Stable ID is read-only." : edit_err;
            return false;
        }
        if (node->GetStableId() == value_str) {
            continue;
        }
        commands.push_back(std::make_unique<SetNodePropertyCommand>(
                node->GetInstanceId(),
                "stable_id",
                Variant(value_str),
                /*allow_merge=*/false,
                value_str.empty() ? "Clear Stable ID" : fmt::format("Set Stable ID '{}'", value_str)));
    }
    if (commands.empty()) {
        return true;
    }

    std::unique_ptr<SceneCommand> command =
            commands.size() == 1
                    ? std::move(commands.front())
                    : std::make_unique<CompoundSceneCommand>(
                              fmt::format("Set Stable ID ({} nodes)", commands.size()),
                              std::move(commands),
                              /*allow_merge=*/false,
                              /*merge_group_id=*/0);
    const bool ok = effective_context != nullptr
                            ? effective_context->ExecuteSceneCommand(std::move(command))
                            : command->Do();
    if (!ok) {
        identity_error_notice_ = "Failed to set stable_id.";
    }
    return ok;
}

bool EditorInspector::RevertStableIdToSource(EngineContext* context) {
    identity_error_notice_.clear();
    const std::vector<Node*> nodes = CollectGroupTargetNodes();
    if (nodes.empty()) {
        return false;
    }
    Editor* editor = Editor::GetInstanceOrNull();
    EngineContext* effective_context =
            context != nullptr ? context : (editor != nullptr ? editor->GetEngineContext() : nullptr);
    if ((editor != nullptr && editor->IsPlayActiveOrResetPending()) ||
        (effective_context != nullptr && effective_context->IsScenePlayActive())) {
        identity_error_notice_ = "Stable ID is read-only while Play Mode is active.";
        return false;
    }
    const Node* edited_scene_root = editor != nullptr ? editor->GetEditedSceneRoot() : nullptr;

    std::vector<std::unique_ptr<SceneCommand>> commands;
    for (Node* node : nodes) {
        const SceneInstanceOverrideTarget resolved =
                Node::ResolvePropertyOverrideTarget(node, edited_scene_root);
        if (!resolved.IsValid()) {
            continue;
        }
        PropertyOverride record;
        if (!resolved.instance_root->TryGetPropertyOverrideRecord(
                    resolved.target_path, "stable_id", &record)) {
            continue;
        }
        if (record.status != PropertyOverrideStatus::Applied &&
            record.status != PropertyOverrideStatus::Rejected) {
            continue;
        }
        commands.push_back(std::make_unique<ClearPropertyOverrideCommand>(
                resolved.instance_root->GetInstanceId(),
                resolved.target_path,
                "stable_id"));
    }
    if (commands.empty()) {
        return false;
    }

    std::unique_ptr<SceneCommand> command =
            commands.size() == 1
                    ? std::move(commands.front())
                    : std::make_unique<CompoundSceneCommand>(
                              fmt::format("Revert Stable ID ({} nodes)", commands.size()),
                              std::move(commands),
                              /*allow_merge=*/false,
                              /*merge_group_id=*/0);
    const bool ok = effective_context != nullptr
                            ? effective_context->ExecuteSceneCommand(std::move(command))
                            : command->Do();
    if (!ok) {
        identity_error_notice_ = "Failed to revert stable_id override.";
    }
    return ok;
}

void EditorInspector::DrawIdentitySection() {
    const InspectorIdentitySummary summary = InspectIdentity();
    if (!summary.visible) {
        return;
    }

    if (!property_filter_.empty()) {
        const bool matches =
                ContainsPropertyFilterCaseInsensitive("identity", property_filter_) ||
                ContainsPropertyFilterCaseInsensitive("stable_id", property_filter_) ||
                ContainsPropertyFilterCaseInsensitive(summary.resolved_stable_key, property_filter_) ||
                ContainsPropertyFilterCaseInsensitive(summary.authored_stable_id, property_filter_);
        if (!matches) {
            return;
        }
    }

    Editor* editor = Editor::GetInstanceOrNull();
    ImGui::PushID("InspectorIdentitySection");
    if (!ImGui::CollapsingHeader("Identity", ImGuiTreeNodeFlags_DefaultOpen)) {
        ImGui::PopID();
        return;
    }

    // 1. Explicit Editing Scope banner distinguishing Source Scene direct edit vs Instance Override.
    if (summary.edit_scope.kind != InspectorEditScopeKind::None) {
        ImVec4 scope_color(0.70f, 0.74f, 0.78f, 1.0f);
        const char* scope_icon = ICON_MDI_INFORMATION_OUTLINE;
        switch (summary.edit_scope.kind) {
            case InspectorEditScopeKind::SourceLocalNode:
                scope_color = ImVec4(0.42f, 0.88f, 0.56f, 1.0f);
                scope_icon = ICON_MDI_FILE_DOCUMENT_EDIT_OUTLINE;
                break;
            case InspectorEditScopeKind::InstanceRootOverride:
            case InspectorEditScopeKind::InheritedNodeOverride:
                scope_color = ImVec4(0.38f, 0.74f, 1.0f, 1.0f);
                scope_icon = ICON_MDI_LINK_VARIANT;
                break;
            case InspectorEditScopeKind::MixedMultiSelection:
                scope_color = ImVec4(0.95f, 0.74f, 0.30f, 1.0f);
                scope_icon = ICON_MDI_LAYERS_OUTLINE;
                break;
            case InspectorEditScopeKind::RuntimeReadOnly:
            case InspectorEditScopeKind::None:
                scope_color = ImVec4(0.68f, 0.70f, 0.74f, 1.0f);
                scope_icon = ICON_MDI_LOCK_OUTLINE;
                break;
        }
        ImGui::PushTextWrapPos(0.0f);
        ImGui::TextColored(scope_color, "%s %s", scope_icon, summary.edit_scope.badge_text.c_str());
        ImGui::PopTextWrapPos();
        if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayShort | ImGuiHoveredFlags_NoSharedDelay) &&
            !summary.edit_scope.detail_text.empty()) {
            ImGui::BeginTooltip();
            ImGui::PushTextWrapPos(ImGui::GetFontSize() * 28.0f);
            ImGui::TextUnformatted(summary.edit_scope.detail_text.c_str());
            ImGui::PopTextWrapPos();
            ImGui::EndTooltip();
        }
    }

    if (summary.is_multi_target) {
        ImGui::TextDisabled("%zu selected: %zu missing stable_id, %zu PathFallback",
                            summary.target_count,
                            summary.missing_stable_id_count,
                            summary.path_fallback_count);
    } else {
        auto* node = cache_.object != nullptr ? Object::PointerCastTo<Node>(cache_.object) : nullptr;
        const ObjectID node_id = node != nullptr ? node->GetInstanceId() : ObjectID{};
        if (node_id != identity_input_node_id_ ||
            summary.authored_stable_id != identity_synced_authored_id_) {
            identity_input_node_id_ = node_id;
            identity_input_buffer_ = summary.authored_stable_id;
            identity_synced_authored_id_ = summary.authored_stable_id;
            identity_error_notice_.clear();
        }

        // Editable stable_id input with live validation and optional Revert to Source button.
        const bool invalid_draft = !Node::IsValidStableId(identity_input_buffer_);
        if (summary.read_only) {
            ImGui::BeginDisabled();
        }
        if (invalid_draft) {
            ImGui::PushStyleColor(ImGuiCol_Border, ImVec4(0.95f, 0.30f, 0.30f, 1.0f));
            ImGui::PushStyleVar(ImGuiStyleVar_FrameBorderSize, 1.5f);
        }
        const float revert_w = summary.can_revert_stable_id_to_source
                ? (ImGui::CalcTextSize("Revert").x + ImGui::GetStyle().FramePadding.x * 2.0f +
                   ImGui::GetStyle().ItemSpacing.x)
                : 0.0f;
        ImGui::AlignTextToFramePadding();
        ImGui::TextUnformatted("Stable ID");
        ImGui::SameLine();
        ImGui::SetNextItemWidth(std::max(72.0f, ImGui::GetContentRegionAvail().x - revert_w));
        const bool submitted = ImGui::InputTextWithHint(
                "##StableIdInput",
                "<unset: PathFallback>",
                &identity_input_buffer_,
                ImGuiInputTextFlags_EnterReturnsTrue);
        const bool deactivated = ImGui::IsItemDeactivatedAfterEdit();
        if (invalid_draft) {
            ImGui::PopStyleVar();
            ImGui::PopStyleColor();
        }
        if (summary.read_only) {
            ImGui::EndDisabled();
        }

        if (!summary.read_only && (submitted || deactivated)) {
            if (SetStableIdOnTargets(identity_input_buffer_)) {
                identity_synced_authored_id_ = identity_input_buffer_;
            }
        }

        if (summary.can_revert_stable_id_to_source) {
            ImGui::SameLine();
            if (SmallLiteralTextButton("StableIdRevert", "Revert")) {
                if (RevertStableIdToSource()) {
                    identity_synced_authored_id_.clear();
                    identity_input_node_id_ = ObjectID{};
                }
            }
            if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayShort | ImGuiHoveredFlags_NoSharedDelay)) {
                ImGui::SetTooltip("Revert stable_id override to source scene value");
            }
        }

        if (invalid_draft) {
            ImGui::TextColored(
                    ImVec4(0.95f, 0.35f, 0.35f, 1.0f),
                    "Invalid stable_id (no leading/trailing whitespace, '::', or control chars).");
        } else if (!identity_error_notice_.empty()) {
            ImGui::TextColored(ImVec4(0.95f, 0.35f, 0.35f, 1.0f), "%s", identity_error_notice_.c_str());
        }

        // Source badge (Authored / InstanceScoped / PathFallback).
        ImVec4 src_color(0.95f, 0.74f, 0.28f, 1.0f);
        const char* src_tip =
                "Derived from canonical scene path. Renaming or reparenting will drift downstream IDs.";
        if (summary.source == StableIdentitySource::Authored) {
            src_color = ImVec4(0.35f, 0.90f, 0.56f, 1.0f);
            src_tip = "Directly authored stable_id (invariant to node renames and remounts).";
        } else if (summary.source == StableIdentitySource::InstanceScoped) {
            src_color = ImVec4(0.38f, 0.76f, 1.0f, 1.0f);
            src_tip = "Composed from enclosing scene instance identity + local identity (isolated per instance).";
        }
        ImGui::TextDisabled("Source:");
        ImGui::SameLine();
        ImGui::PushTextWrapPos(0.0f);
        ImGui::TextColored(src_color, "%s", StableIdentitySourceLabel(summary.source));
        ImGui::PopTextWrapPos();
        if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayShort | ImGuiHoveredFlags_NoSharedDelay)) {
            ImGui::SetTooltip("%s", src_tip);
        }

        // Resolved Key + Copy button.
        ImGui::TextDisabled("Key:");
        ImGui::SameLine();
        if (SmallLiteralTextButton("CopyResolvedKey", ICON_MDI_CONTENT_COPY)) {
            ImGui::SetClipboardText(summary.resolved_stable_key.c_str());
        }
        if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayShort | ImGuiHoveredFlags_NoSharedDelay)) {
            ImGui::SetTooltip("Copy resolved stable_key");
        }
        ImGui::SameLine();
        ImGui::PushTextWrapPos(0.0f);
        ImGui::TextUnformatted(summary.resolved_stable_key.c_str());
        ImGui::PopTextWrapPos();

        // Resolved u64 ID (hex) + Copy button.
        ImGui::TextDisabled("ID (u64):");
        ImGui::SameLine();
        if (SmallLiteralTextButton("CopyResolvedId", ICON_MDI_CONTENT_COPY)) {
            ImGui::SetClipboardText(summary.resolved_stable_id_hex.c_str());
        }
        if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayShort | ImGuiHoveredFlags_NoSharedDelay)) {
            ImGui::SetTooltip("Copy 64-bit FNV-1a stable_id (%llu)",
                              static_cast<unsigned long long>(summary.resolved_stable_id));
        }
        ImGui::SameLine();
        ImGui::PushTextWrapPos(0.0f);
        ImGui::TextUnformatted(summary.resolved_stable_id_hex.c_str());
        ImGui::PopTextWrapPos();

        if (summary.has_duplicate_resolved_id) {
            ImGui::TextColored(ImVec4(0.96f, 0.34f, 0.34f, 1.0f),
                               "%s Duplicate resolved stable_id with %zu other node(s)!",
                               ICON_MDI_ALERT_CIRCLE,
                               summary.duplicate_node_paths.size());
            if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayShort | ImGuiHoveredFlags_NoSharedDelay)) {
                ImGui::BeginTooltip();
                ImGui::TextUnformatted("Colliding node(s):");
                for (const std::string& p : summary.duplicate_node_paths) {
                    ImGui::Text("  - %s", p.c_str());
                }
                ImGui::EndTooltip();
            }
        }

        if (!summary.read_only && editor != nullptr && node != nullptr) {
            const bool narrow_ids = ImGui::GetContentRegionAvail().x < 195.0f;
            const char* assign_label = narrow_ids
                    ? (ICON_MDI_FINGERPRINT " Assign IDs")
                    : (ICON_MDI_FINGERPRINT " Assign Missing IDs");
            if (SmallLiteralTextButton("AssignMissingIdsSubtree", assign_label)) {
                editor->AssignMissingStableIds(node);
                identity_input_node_id_ = ObjectID{};
            }
            if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayShort | ImGuiHoveredFlags_NoSharedDelay)) {
                ImGui::SetTooltip(
                        "Non-destructively assign readable stable_id slugs to entities missing an ID in this subtree "
                        "(never overwrites existing IDs; Ctrl+Z to undo).");
            }
        }
    }

    ImGui::Separator();
    ImGui::PopID();
}

InspectorSemanticLabelSummary EditorInspector::InspectSemanticLabel(const Node* scope_root) const {
    InspectorSemanticLabelSummary summary;
    const std::vector<Node*> nodes = CollectGroupTargetNodes();
    if (nodes.empty()) {
        return summary;
    }

    Editor* editor = Editor::GetInstanceOrNull();
    EngineContext* context = editor != nullptr ? editor->GetEngineContext() : nullptr;
    const Node* edited_scene_root =
            scope_root != nullptr
                    ? scope_root
                    : (editor != nullptr ? editor->GetEditedSceneRoot() : nullptr);

    bool read_only = false;
    if ((editor != nullptr && editor->IsPlayActiveOrResetPending()) ||
        (context != nullptr && context->IsScenePlayActive())) {
        read_only = true;
    }
    for (const Node* node : nodes) {
        if (node == nullptr || node->IsDeletedInUndo() ||
            (editor != nullptr && editor->IsRuntimeNode(node)) ||
            !node->CanEditProperty("semantic_label")) {
            read_only = true;
            break;
        }
    }

    summary.visible = true;
    summary.read_only = read_only;
    summary.is_multi_target = nodes.size() > 1;
    summary.target_count = nodes.size();
    summary.edit_scope = DescribeEditScope(nodes, edited_scene_root, read_only);
    summary.value = nodes.front()->GetSemanticLabel();

    bool any_rejected = false;
    bool any_authored = false;
    bool any_inherited = false;
    bool any_modified = false;

    for (Node* node : nodes) {
        const std::string& label = node->GetSemanticLabel();
        if (label != summary.value) {
            summary.is_mixed_value = true;
        }
        const bool is_runtime = editor != nullptr && editor->IsRuntimeNode(node);
        SceneInstanceOverrideTarget override_target;
        if (!is_runtime) {
            override_target = Node::ResolvePropertyOverrideTarget(node, edited_scene_root);
        }
        if (override_target.IsValid()) {
            summary.is_scene_instance_property = true;
            PropertyOverride record;
            if (override_target.instance_root->TryGetPropertyOverrideRecord(
                        override_target.target_path, "semantic_label", &record)) {
                if (record.status == PropertyOverrideStatus::Applied) {
                    any_authored = true;
                    if (!read_only) {
                        summary.can_revert_to_source = true;
                    }
                    if (label.empty()) {
                        summary.has_explicit_empty_override = true;
                    }
                } else if (record.status == PropertyOverrideStatus::Rejected) {
                    any_rejected = true;
                    if (!read_only) {
                        summary.can_revert_to_source = true;
                    }
                }
            } else if (!label.empty()) {
                any_inherited = true;
            }
        } else if (!label.empty()) {
            any_modified = true;
        }
    }

    if (any_rejected) {
        summary.provenance = PropertyProvenance::RejectedOverride;
    } else if (any_authored) {
        summary.provenance = PropertyProvenance::AuthoredOverride;
    } else if (any_inherited) {
        summary.provenance = PropertyProvenance::InheritedValue;
    } else if (any_modified) {
        summary.provenance = PropertyProvenance::ModifiedFromDefault;
    } else {
        summary.provenance = PropertyProvenance::ClassDefault;
    }

    if (edited_scene_root != nullptr) {
        std::set<std::string> existing_labels;
        auto collect_labels = [&](const Node* cursor, auto&& self_ref) -> void {
            if (cursor == nullptr) {
                return;
            }
            if (!cursor->GetSemanticLabel().empty()) {
                existing_labels.insert(cursor->GetSemanticLabel());
            }
            for (std::size_t i = 0; i < cursor->GetChildCount(); ++i) {
                self_ref(cursor->GetChild(static_cast<int>(i)), self_ref);
            }
        };
        collect_labels(edited_scene_root, collect_labels);
        for (const std::string& candidate : existing_labels) {
            if (!summary.is_mixed_value && candidate == summary.value) {
                continue;
            }
            summary.autocomplete_suggestions.push_back(candidate);
        }
    }

    return summary;
}

bool EditorInspector::SetSemanticLabelOnTargets(std::string_view label, EngineContext* context) {
    semantic_label_error_notice_.clear();
    const std::vector<Node*> nodes = CollectGroupTargetNodes();
    if (nodes.empty()) {
        semantic_label_error_notice_ = "No target node selected.";
        return false;
    }
    Editor* editor = Editor::GetInstanceOrNull();
    EngineContext* effective_context =
            context != nullptr ? context : (editor != nullptr ? editor->GetEngineContext() : nullptr);
    if ((editor != nullptr && editor->IsPlayActiveOrResetPending()) ||
        (effective_context != nullptr && effective_context->IsScenePlayActive())) {
        semantic_label_error_notice_ = "Semantic label is read-only while Play Mode is active.";
        return false;
    }
    for (unsigned char ch : label) {
        if (ch < 0x20u || ch == 0x7fu) {
            semantic_label_error_notice_ = "Invalid semantic_label (control characters are not allowed).";
            return false;
        }
    }

    const std::string value_str(label);
    std::vector<std::unique_ptr<SceneCommand>> commands;
    commands.reserve(nodes.size());
    for (Node* node : nodes) {
        if (node == nullptr || node->IsDeletedInUndo() ||
            (editor != nullptr && editor->IsRuntimeNode(node))) {
            semantic_label_error_notice_ = "Target node is read-only.";
            return false;
        }
        std::string edit_err;
        if (!node->CanEditProperty("semantic_label", &edit_err)) {
            semantic_label_error_notice_ = edit_err.empty() ? "Semantic label is read-only." : edit_err;
            return false;
        }
        if (node->GetSemanticLabel() == value_str) {
            continue;
        }
        commands.push_back(std::make_unique<SetNodePropertyCommand>(
                node->GetInstanceId(),
                "semantic_label",
                Variant(value_str),
                /*allow_merge=*/false,
                value_str.empty() ? "Clear Semantic Label"
                                  : fmt::format("Set Semantic Label '{}'", value_str)));
    }
    if (commands.empty()) {
        return true;
    }

    std::unique_ptr<SceneCommand> command =
            commands.size() == 1
                    ? std::move(commands.front())
                    : std::make_unique<CompoundSceneCommand>(
                              fmt::format("Set Semantic Label ({} nodes)", commands.size()),
                              std::move(commands),
                              /*allow_merge=*/false,
                              /*merge_group_id=*/0);
    const bool ok = effective_context != nullptr
                            ? effective_context->ExecuteSceneCommand(std::move(command))
                            : command->Do();
    if (!ok) {
        semantic_label_error_notice_ = "Failed to set semantic_label.";
    }
    return ok;
}

bool EditorInspector::RevertSemanticLabelToSource(EngineContext* context) {
    semantic_label_error_notice_.clear();
    const std::vector<Node*> nodes = CollectGroupTargetNodes();
    if (nodes.empty()) {
        return false;
    }
    Editor* editor = Editor::GetInstanceOrNull();
    EngineContext* effective_context =
            context != nullptr ? context : (editor != nullptr ? editor->GetEngineContext() : nullptr);
    if ((editor != nullptr && editor->IsPlayActiveOrResetPending()) ||
        (effective_context != nullptr && effective_context->IsScenePlayActive())) {
        semantic_label_error_notice_ = "Semantic label is read-only while Play Mode is active.";
        return false;
    }
    const Node* edited_scene_root = editor != nullptr ? editor->GetEditedSceneRoot() : nullptr;

    std::vector<std::unique_ptr<SceneCommand>> commands;
    for (Node* node : nodes) {
        const SceneInstanceOverrideTarget resolved =
                Node::ResolvePropertyOverrideTarget(node, edited_scene_root);
        if (!resolved.IsValid()) {
            continue;
        }
        PropertyOverride record;
        if (!resolved.instance_root->TryGetPropertyOverrideRecord(
                    resolved.target_path, "semantic_label", &record)) {
            continue;
        }
        if (record.status != PropertyOverrideStatus::Applied &&
            record.status != PropertyOverrideStatus::Rejected) {
            continue;
        }
        commands.push_back(std::make_unique<ClearPropertyOverrideCommand>(
                resolved.instance_root->GetInstanceId(),
                resolved.target_path,
                "semantic_label"));
    }
    if (commands.empty()) {
        return false;
    }

    std::unique_ptr<SceneCommand> command =
            commands.size() == 1
                    ? std::move(commands.front())
                    : std::make_unique<CompoundSceneCommand>(
                              fmt::format("Revert Semantic Label ({} nodes)", commands.size()),
                              std::move(commands),
                              /*allow_merge=*/false,
                              /*merge_group_id=*/0);
    const bool ok = effective_context != nullptr
                            ? effective_context->ExecuteSceneCommand(std::move(command))
                            : command->Do();
    if (!ok) {
        semantic_label_error_notice_ = "Failed to revert semantic_label override.";
    }
    return ok;
}

void EditorInspector::DrawSemanticLabelSection() {
    const InspectorSemanticLabelSummary summary = InspectSemanticLabel();
    if (!summary.visible) {
        return;
    }

    if (!property_filter_.empty()) {
        const bool matches =
                ContainsPropertyFilterCaseInsensitive("semantic", property_filter_) ||
                ContainsPropertyFilterCaseInsensitive("semantic_label", property_filter_) ||
                ContainsPropertyFilterCaseInsensitive(summary.value, property_filter_);
        if (!matches) {
            return;
        }
    }

    ImGui::PushID("InspectorSemanticLabelSection");
    const char* semantic_header = (ImGui::GetContentRegionAvail().x < 175.0f)
            ? "Semantic###InspectorSemanticHeader"
            : "Semantic Label###InspectorSemanticHeader";
    if (!ImGui::CollapsingHeader(semantic_header, ImGuiTreeNodeFlags_DefaultOpen)) {
        ImGui::PopID();
        return;
    }

    if (summary.read_only) {
        ImGui::TextDisabled("Read-only in Play Mode");
    } else if (summary.provenance == PropertyProvenance::AuthoredOverride) {
        ImGui::TextColored(ImVec4(0.35f, 0.72f, 1.0f, 1.0f),
                           "%s",
                           summary.has_explicit_empty_override ? "Override (Cleared)" : "Override");
    } else if (summary.provenance == PropertyProvenance::RejectedOverride) {
        ImGui::TextColored(ImVec4(0.95f, 0.55f, 0.25f, 1.0f), "Rejected Override");
    } else if (summary.provenance == PropertyProvenance::InheritedValue) {
        ImGui::TextDisabled("Inherited");
    }

    if (summary.can_revert_to_source) {
        ImGui::SameLine();
        if (SmallLiteralTextButton("SemanticLabelRevert", "Revert")) {
            if (RevertSemanticLabelToSource()) {
                semantic_input_node_id_ = ObjectID{};
            }
        }
        if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayShort | ImGuiHoveredFlags_NoSharedDelay)) {
            ImGui::SetTooltip("Revert semantic_label override to source scene value");
        }
    }
    if (!summary.read_only && (!summary.value.empty() || summary.is_mixed_value)) {
        if (summary.read_only ||
            summary.provenance == PropertyProvenance::AuthoredOverride ||
            summary.provenance == PropertyProvenance::RejectedOverride ||
            summary.provenance == PropertyProvenance::InheritedValue ||
            summary.can_revert_to_source) {
            ImGui::SameLine();
        }
        if (SmallLiteralTextButton("SemanticLabelClear", "Clear")) {
            if (SetSemanticLabelOnTargets("")) {
                semantic_input_buffer_.clear();
                semantic_synced_value_.clear();
            }
        }
        if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayShort | ImGuiHoveredFlags_NoSharedDelay)) {
            ImGui::SetTooltip("Clear semantic_label (writes explicit empty override on scene instances)");
        }
    }

    auto* node = (!summary.is_multi_target && cache_.object != nullptr)
            ? Object::PointerCastTo<Node>(cache_.object)
            : nullptr;
    const ObjectID node_id = node != nullptr ? node->GetInstanceId() : ObjectID{};
    const std::string sync_target = summary.is_mixed_value ? std::string() : summary.value;
    if (node_id != semantic_input_node_id_ || sync_target != semantic_synced_value_) {
        semantic_input_node_id_ = node_id;
        semantic_input_buffer_ = sync_target;
        semantic_synced_value_ = sync_target;
        semantic_label_error_notice_.clear();
    }

    if (summary.read_only) {
        ImGui::BeginDisabled();
    }
    ImGui::SetNextItemWidth(-1.0f);
    const char* hint = summary.is_mixed_value ? "— (mixed)" : "Set semantic label...";
    const bool submitted = ImGui::InputTextWithHint(
            "##SemanticLabelInput",
            hint,
            &semantic_input_buffer_,
            ImGuiInputTextFlags_EnterReturnsTrue);
    const bool deactivated = ImGui::IsItemDeactivatedAfterEdit();
    if (summary.read_only) {
        ImGui::EndDisabled();
    }
    if (!summary.read_only && (submitted || deactivated)) {
        if (!summary.is_mixed_value || !semantic_input_buffer_.empty()) {
            if (SetSemanticLabelOnTargets(semantic_input_buffer_)) {
                semantic_synced_value_ = semantic_input_buffer_;
            }
        }
    }

    if (!summary.read_only && !summary.autocomplete_suggestions.empty()) {
        std::vector<std::string> filtered;
        for (const std::string& s : summary.autocomplete_suggestions) {
            if (semantic_input_buffer_.empty() ||
                ContainsPropertyFilterCaseInsensitive(s, semantic_input_buffer_)) {
                filtered.push_back(s);
                if (filtered.size() >= 6) {
                    break;
                }
            }
        }
        if (!filtered.empty()) {
            std::string pending_pick;
            const float wrap_x = ImGui::GetWindowPos().x + ImGui::GetWindowContentRegionMax().x;
            const ImGuiStyle& style = ImGui::GetStyle();
            ImGui::TextDisabled("Existing:");
            ImGui::PushID("SemanticSuggestions");
            for (const std::string& suggestion : filtered) {
                const float w =
                        ImGui::CalcTextSize(suggestion.data(), suggestion.data() + suggestion.size(), false).x +
                        style.FramePadding.x * 2.0f;
                if (ImGui::GetItemRectMax().x + style.ItemSpacing.x + w < wrap_x) {
                    ImGui::SameLine(0.0f, style.ItemSpacing.x);
                }
                PushRawStringID(suggestion);
                if (SmallLiteralTextButton("SemanticSuggestion", suggestion)) {
                    pending_pick = suggestion;
                }
                ImGui::PopID();
            }
            ImGui::PopID();
            if (!pending_pick.empty() && SetSemanticLabelOnTargets(pending_pick)) {
                semantic_input_buffer_ = pending_pick;
                semantic_synced_value_ = pending_pick;
            }
        }
    }

    if (!semantic_label_error_notice_.empty()) {
        ImGui::TextColored(ImVec4(0.95f, 0.35f, 0.35f, 1.0f), "%s", semantic_label_error_notice_.c_str());
    }

    ImGui::Dummy(ImVec2(0.0f, ImGui::GetStyle().ItemSpacing.y * 0.5f));
    ImGui::Separator();
    ImGui::PopID();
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
