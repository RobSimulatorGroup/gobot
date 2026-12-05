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
#include "gobot/editor/imgui/type_icons.hpp"
#include "gobot/core/io/python_script.hpp"
#include "gobot/scene/node.hpp"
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

EditorInspectorSection::EditorInspectorSection(Type type)
    : type_(type) {
}

bool EditorInspectorSection::Begin() {
    if (!filtered_visible_) {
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
    // check variant has name
    auto name_property = cache_.type.get_property("name");
    if (name_property.is_valid()) {
        property_name_ = new PropertyDataModel(cache_, name_property);
    }


    // collect all properties
    for (const auto& base: cache_.type.get_base_classes()) {
        inheritance_chain_.emplace_back(base);
    }
    inheritance_chain_.emplace_back(cache_.type);
    std::reverse(inheritance_chain_.begin(), inheritance_chain_.end());

    for (const auto& type :  inheritance_chain_) {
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
            if (property == name_property) {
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

        for (const auto& prop : properties_map_.at(type)) {
            for (Ref<EditorInspectorPlugin> &valid_plugin : valid_plugins) {
                bool exclusive = valid_plugin->ParseProperty(std::make_unique<PropertyDataModel>(cache_, prop));
                for (const auto& editor : valid_plugin->GetAddEditors()) {
                    section->AddChild(editor);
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
    for (std::size_t i = 0; i < GetChildCount(); ++i) {
        auto* section = Object::PointerCastTo<EditorInspectorSection>(GetChild(static_cast<int>(i)));
        if (section == nullptr) {
            continue;
        }
        bool any_visible = false;
        for (std::size_t j = 0; j < section->GetChildCount(); ++j) {
            Node* child = section->GetChild(static_cast<int>(j));
            auto* property_editor = dynamic_cast<EditorProperty*>(child);
            if (property_editor == nullptr) {
                any_visible = true;
                continue;
            }
            const bool matches = ContainsPropertyFilterCaseInsensitive(
                    property_editor->GetPropertyName(), property_filter_);
            property_editor->SetFilteredVisible(matches);
            if (matches) {
                any_visible = true;
            }
        }
        section->SetFilteredVisible(any_visible);
    }
}

std::vector<std::string> EditorInspector::GetVisiblePropertyNames() const {
    std::vector<std::string> names;
    for (std::size_t i = 0; i < GetChildCount(); ++i) {
        auto* section = Object::PointerCastTo<EditorInspectorSection>(GetChild(static_cast<int>(i)));
        if (section == nullptr || !section->IsFilteredVisible()) {
            continue;
        }
        for (std::size_t j = 0; j < section->GetChildCount(); ++j) {
            const auto* property_editor = dynamic_cast<const EditorProperty*>(section->GetChild(static_cast<int>(j)));
            if (property_editor != nullptr && property_editor->IsFilteredVisible()) {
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
        if (section != nullptr && section->IsFilteredVisible()) {
            const auto name_view = section->GetSectionType().get_name();
            names.emplace_back(name_view.data(), name_view.size());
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
            break;
        case TypeCategory::Dictionary:
            break;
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
