/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "gobot/editor/property_inspector/editor_property_container.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include <fmt/format.h>

#include "gobot/core/color.hpp"
#include "gobot/core/io/resource.hpp"
#include "gobot/scene/resources/resource_creation_registry.hpp"
#include "gobot/core/math/geometry.hpp"
#include "gobot/editor/editor.hpp"
#include "gobot/scene/node_path.hpp"
#include "gobot/type_categroy.hpp"
#include "imgui.h"
#include "imgui_extension/icon_fonts/icons_material_design_icons.h"
#include "imgui_stdlib.h"

namespace gobot {
namespace {

bool InputScalarCommit(const char* id,
                       ImGuiDataType data_type,
                       void* value,
                       const char* format = nullptr) {
    const bool enter_pressed = ImGui::InputScalar(
            id, data_type, value, nullptr, nullptr, format, ImGuiInputTextFlags_EnterReturnsTrue);
    return (enter_pressed || ImGui::IsItemDeactivatedAfterEdit()) && ImGui::IsItemEdited();
}

bool IsUnsignedIntegerCategory(TypeCategory category) {
    return category == TypeCategory::UInt8 ||
           category == TypeCategory::UInt16 ||
           category == TypeCategory::UInt32 ||
           category == TypeCategory::UInt64;
}

template <typename IntT>
bool TryParseStrictInt(std::string_view text, Variant* out_value) {
    auto is_ascii_space = [](unsigned char ch) {
        return ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n';
    };
    while (!text.empty() && is_ascii_space(static_cast<unsigned char>(text.front()))) {
        text.remove_prefix(1);
    }
    while (!text.empty() && is_ascii_space(static_cast<unsigned char>(text.back()))) {
        text.remove_suffix(1);
    }
    if (text.empty()) {
        return false;
    }
    if (text.front() == '+') {
        if (text.size() < 2 || text[1] < '0' || text[1] > '9') {
            return false;
        }
        text.remove_prefix(1);
    }
    IntT parsed{};
    const char* begin = text.data();
    const char* end = text.data() + text.size();
    const auto [ptr, ec] = std::from_chars(begin, end, parsed, 10);
    if (ec != std::errc{} || ptr != end) {
        return false;
    }
    if (out_value != nullptr) {
        *out_value = Variant(parsed);
    }
    return true;
}

bool TryParseStrictIntegerVariant(std::string_view text, const Type& int_type, Variant* out_value) {
    switch (GetTypeCategory(int_type)) {
        case TypeCategory::Int8:
            return TryParseStrictInt<std::int8_t>(text, out_value);
        case TypeCategory::Int16:
            return TryParseStrictInt<std::int16_t>(text, out_value);
        case TypeCategory::Int32:
            return TryParseStrictInt<std::int32_t>(text, out_value);
        case TypeCategory::Int64:
            return TryParseStrictInt<std::int64_t>(text, out_value);
        case TypeCategory::UInt8:
            return TryParseStrictInt<std::uint8_t>(text, out_value);
        case TypeCategory::UInt16:
            return TryParseStrictInt<std::uint16_t>(text, out_value);
        case TypeCategory::UInt32:
            return TryParseStrictInt<std::uint32_t>(text, out_value);
        case TypeCategory::UInt64:
            return TryParseStrictInt<std::uint64_t>(text, out_value);
        default:
            return false;
    }
}

std::string FormatIntegerVariant(const Variant& value, const Type& int_type) {
    switch (GetTypeCategory(int_type)) {
        case TypeCategory::Int8:
            return std::to_string(static_cast<int>(value.to_int8()));
        case TypeCategory::Int16:
            return std::to_string(value.to_int16());
        case TypeCategory::Int32:
            return std::to_string(value.to_int32());
        case TypeCategory::Int64:
            return std::to_string(value.to_int64());
        case TypeCategory::UInt8:
            return std::to_string(static_cast<unsigned int>(value.to_uint8()));
        case TypeCategory::UInt16:
            return std::to_string(value.to_uint16());
        case TypeCategory::UInt32:
            return std::to_string(value.to_uint32());
        case TypeCategory::UInt64:
            return std::to_string(value.to_uint64());
        default:
            return value.to_string();
    }
}

bool DrawStrictIntegerInputCommit(const char* id,
                                  const Type& int_type,
                                  const Variant& current_value,
                                  Variant* out_new_value,
                                  bool* out_invalid_input = nullptr) {
    std::string text = FormatIntegerVariant(current_value, int_type);
    const bool enter = ImGui::InputText(
            id,
            &text,
            ImGuiInputTextFlags_EnterReturnsTrue | ImGuiInputTextFlags_AutoSelectAll);
    if (enter || ImGui::IsItemDeactivatedAfterEdit()) {
        Variant parsed;
        if (TryParseStrictIntegerVariant(text, int_type, &parsed)) {
            if (out_new_value != nullptr) {
                *out_new_value = std::move(parsed);
            }
            return true;
        }
        if (out_invalid_input != nullptr) {
            *out_invalid_input = true;
        }
    }
    return false;
}

Ref<Resource> ExtractResourceRef(const Variant& value) {
    if (!value.is_valid()) {
        return Ref<Resource>();
    }
    bool ok = false;
    Ref<Resource> ref = value.convert<Ref<Resource>>(&ok);
    return ok ? ref : Ref<Resource>();
}

bool DrawInlineResourceValueEditor(const char* id_suffix,
                                   const Type& value_type,
                                   const Variant& current_value,
                                   bool runtime_target,
                                   Variant* out_new_value,
                                   Ref<Resource>* out_newly_created) {
    const Ref<Resource> current = ExtractResourceRef(current_value);
    std::string label = "<empty>";
    if (current.IsValid()) {
        label = current->GetType().get_name().to_string();
        if (!current->GetPath().empty()) {
            label += " (" + current->GetPath() + ")";
        }
    }

    const float menu_btn_w = ImGui::GetFrameHeight();
    const float spacing = ImGui::GetStyle().ItemInnerSpacing.x;
    const float slot_w = std::max(40.0f, ImGui::GetContentRegionAvail().x - menu_btn_w - spacing);

    ImGui::SetNextItemWidth(slot_w);
    ImGui::BeginDisabled();
    ImGui::InputText(fmt::format("##ResSlot{}", id_suffix).c_str(),
                     &label,
                     ImGuiInputTextFlags_ReadOnly);
    ImGui::EndDisabled();
    ImGui::SameLine(0.0f, spacing);

    const std::string popup_id = fmt::format("ContainerResMenu{}", id_suffix);
    if (ImGui::Button(fmt::format("{}##Btn{}", ICON_MDI_MENU_DOWN, id_suffix).c_str(),
                      {menu_btn_w, ImGui::GetFrameHeight()})) {
        ImGui::OpenPopup(popup_id.c_str());
    }

    bool changed = false;
    if (ImGui::BeginPopup(popup_id.c_str())) {
        if (current.IsValid()) {
            if (ImGui::MenuItem(ICON_MDI_CLOSE " Clear")) {
                Variant empty_ref(Ref<Resource>{});
                if (empty_ref.get_type() == value_type || empty_ref.convert(value_type)) {
                    *out_new_value = std::move(empty_ref);
                    changed = true;
                }
            }
            ImGui::Separator();
        }

        const auto creatable = ResourceCreationRegistry::GetCreatableTypesForProperty(value_type);
        if (creatable.empty()) {
            ImGui::TextDisabled("No compatible resource types.");
        } else {
            for (const auto* entry : creatable) {
                if (ImGui::MenuItem(entry->display_name.c_str())) {
                    Variant created = ResourceCreationRegistry::CreateResourceVariant(entry->id, value_type);
                    if (created.is_valid()) {
                        if (runtime_target && out_newly_created != nullptr) {
                            *out_newly_created = ExtractResourceRef(created);
                        }
                        *out_new_value = std::move(created);
                        changed = true;
                    }
                }
            }
        }
        ImGui::EndPopup();
    }
    return changed;
}

template <typename Scalar>
bool DrawInlineDragScalarN(const char* label,
                           ImGuiDataType data_type,
                           Scalar* values,
                           int components,
                           float speed,
                           const char* format,
                           std::uint32_t* out_changed_mask,
                           bool* out_any_activated,
                           bool* out_any_active) {
    ImGui::BeginGroup();
    ImGui::PushID(label);
    const float spacing = ImGui::GetStyle().ItemInnerSpacing.x;
    const float full_w = std::max(1.0f, ImGui::CalcItemWidth());
    const float item_w = std::max(
            1.0f,
            (full_w - spacing * static_cast<float>(components - 1)) / static_cast<float>(components));

    bool any_changed = false;
    std::uint32_t changed_mask = 0;
    bool any_activated = false;
    bool any_active = false;
    for (int c = 0; c < components; ++c) {
        ImGui::PushID(c);
        if (c > 0) {
            ImGui::SameLine(0.0f, spacing);
        }
        ImGui::SetNextItemWidth(item_w);
        const ImGuiSliderFlags drag_flags = std::is_floating_point_v<Scalar>
                ? ImGuiSliderFlags_NoRoundToFormat
                : ImGuiSliderFlags_None;
        if (ImGui::DragScalar("", data_type, &values[c], speed, nullptr, nullptr, format, drag_flags)) {
            if constexpr (std::is_floating_point_v<Scalar>) {
                if (std::isfinite(values[c])) {
                    any_changed = true;
                    changed_mask |= (1u << static_cast<std::uint32_t>(c));
                }
            } else {
                any_changed = true;
                changed_mask |= (1u << static_cast<std::uint32_t>(c));
            }
        }
        if (ImGui::IsItemActivated()) {
            any_activated = true;
        }
        if (ImGui::IsItemActive()) {
            any_active = true;
        }
        ImGui::PopID();
    }
    ImGui::PopID();
    ImGui::EndGroup();

    if (out_changed_mask != nullptr) {
        *out_changed_mask = changed_mask;
    }
    if (out_any_activated != nullptr) {
        *out_any_activated = any_activated;
    }
    if (out_any_active != nullptr) {
        *out_any_active = any_active;
    }
    return any_changed;
}

bool DrawInlineVariantEditor(const char* id_suffix,
                             const Type& value_type,
                             const Variant& current_value,
                             bool runtime_target,
                             Variant* out_new_value,
                             bool* out_allow_merge,
                             std::uint32_t* out_changed_mask = nullptr,
                             bool* out_any_activated = nullptr,
                             bool* out_any_active = nullptr,
                             Ref<Resource>* out_newly_created = nullptr,
                             bool* out_invalid_input = nullptr) {
    if (out_allow_merge != nullptr) {
        *out_allow_merge = false;
    }
    if (out_changed_mask != nullptr) {
        *out_changed_mask = 0;
    }
    if (out_any_activated != nullptr) {
        *out_any_activated = false;
    }
    if (out_any_active != nullptr) {
        *out_any_active = false;
    }
    if (out_invalid_input != nullptr) {
        *out_invalid_input = false;
    }
    const TypeCategory category = GetTypeCategory(value_type);
    const std::string id = fmt::format("##Elem{}", id_suffix);

    auto capture_last_item_state = [&]() {
        if (out_any_activated != nullptr) {
            *out_any_activated = ImGui::IsItemActivated();
        }
        if (out_any_active != nullptr) {
            *out_any_active = ImGui::IsItemActive();
        }
    };

    switch (category) {
        case TypeCategory::Bool: {
            bool v = current_value.to_bool();
            if (ImGui::Checkbox(id.c_str(), &v)) {
                *out_new_value = Variant(v);
                return true;
            }
            return false;
        }
        case TypeCategory::Int8:
        case TypeCategory::Int16:
        case TypeCategory::Int32:
        case TypeCategory::Int64:
        case TypeCategory::UInt8:
        case TypeCategory::UInt16:
        case TypeCategory::UInt32:
        case TypeCategory::UInt64:
            return DrawStrictIntegerInputCommit(
                    id.c_str(), value_type, current_value, out_new_value, out_invalid_input);
        case TypeCategory::Float: {
            float v = current_value.to_float();
            if (InputScalarCommit(id.c_str(), ImGuiDataType_Float, &v, "%.6g") && std::isfinite(v)) {
                *out_new_value = Variant(v);
                return true;
            }
            return false;
        }
        case TypeCategory::Double: {
            double v = current_value.to_double();
            if (InputScalarCommit(id.c_str(), ImGuiDataType_Double, &v, "%.12g") && std::isfinite(v)) {
                *out_new_value = Variant(v);
                return true;
            }
            return false;
        }
        case TypeCategory::String: {
            std::string v = current_value.to_string();
            const bool enter = ImGui::InputText(id.c_str(), &v, ImGuiInputTextFlags_EnterReturnsTrue);
            if (enter || ImGui::IsItemDeactivatedAfterEdit()) {
                *out_new_value = Variant(std::move(v));
                return true;
            }
            return false;
        }
        case TypeCategory::NodePath: {
            std::string v = current_value.is_valid()
                    ? static_cast<std::string>(current_value.convert<NodePath>())
                    : std::string();
            const bool enter = ImGui::InputText(id.c_str(), &v, ImGuiInputTextFlags_EnterReturnsTrue);
            if (enter || ImGui::IsItemDeactivatedAfterEdit()) {
                *out_new_value = Variant(NodePath(v));
                return true;
            }
            return false;
        }
        case TypeCategory::Enum: {
            const auto enumeration = value_type.get_enumeration();
            std::vector<const char*> names;
            int current_idx = 0;
            const std::string cur_str = current_value.to_string();
            int idx = 0;
            for (const auto& name : enumeration.get_names()) {
                names.push_back(name.data());
                if (cur_str == name.data()) {
                    current_idx = idx;
                }
                ++idx;
            }
            if (!names.empty() && ImGui::Combo(id.c_str(), &current_idx, names.data(), static_cast<int>(names.size()))) {
                Variant enum_val(std::string(names[static_cast<std::size_t>(current_idx)]));
                if (enum_val.convert(value_type)) {
                    *out_new_value = std::move(enum_val);
                    return true;
                }
            }
            return false;
        }
        case TypeCategory::Color: {
            Color c = current_value.convert<Color>();
            const float orig_rgba[4] = {c.red(), c.green(), c.blue(), c.alpha()};
            float rgba[4] = {c.red(), c.green(), c.blue(), c.alpha()};
            const bool changed = ImGui::ColorEdit4(id.c_str(), rgba, ImGuiColorEditFlags_Float);
            capture_last_item_state();
            if (changed &&
                std::isfinite(rgba[0]) && std::isfinite(rgba[1]) &&
                std::isfinite(rgba[2]) && std::isfinite(rgba[3])) {
                std::uint32_t mask = 0;
                for (int ch = 0; ch < 4; ++ch) {
                    if (rgba[ch] != orig_rgba[ch]) {
                        mask |= (1u << static_cast<std::uint32_t>(ch));
                    }
                }
                if (mask == 0) {
                    mask = 0xFu;
                }
                *out_new_value = Variant(Color(rgba[0], rgba[1], rgba[2], rgba[3]));
                if (out_allow_merge != nullptr) {
                    *out_allow_merge = true;
                }
                if (out_changed_mask != nullptr) {
                    *out_changed_mask = mask;
                }
                return true;
            }
            return false;
        }
        case TypeCategory::Vector2i: {
            Vector2i v = current_value.convert<Vector2i>();
            int arr[2] = {v.x(), v.y()};
            if (DrawInlineDragScalarN(id.c_str(), ImGuiDataType_S32, arr, 2, 0.25f, "%d",
                                      out_changed_mask, out_any_activated, out_any_active)) {
                *out_new_value = Variant(Vector2i(arr[0], arr[1]));
                if (out_allow_merge != nullptr) {
                    *out_allow_merge = true;
                }
                return true;
            }
            return false;
        }
        case TypeCategory::Vector2f: {
            Vector2f v = current_value.convert<Vector2f>();
            float arr[2] = {v.x(), v.y()};
            if (DrawInlineDragScalarN(id.c_str(), ImGuiDataType_Float, arr, 2, 0.05f, "%.3f",
                                      out_changed_mask, out_any_activated, out_any_active)) {
                *out_new_value = Variant(Vector2f(arr[0], arr[1]));
                if (out_allow_merge != nullptr) {
                    *out_allow_merge = true;
                }
                return true;
            }
            return false;
        }
        case TypeCategory::Vector2d: {
            Vector2d v = current_value.convert<Vector2d>();
            double arr[2] = {v.x(), v.y()};
            if (DrawInlineDragScalarN(id.c_str(), ImGuiDataType_Double, arr, 2, 0.05f, "%.3f",
                                      out_changed_mask, out_any_activated, out_any_active)) {
                *out_new_value = Variant(Vector2d(arr[0], arr[1]));
                if (out_allow_merge != nullptr) {
                    *out_allow_merge = true;
                }
                return true;
            }
            return false;
        }
        case TypeCategory::Vector3i: {
            Vector3i v = current_value.convert<Vector3i>();
            int arr[3] = {v.x(), v.y(), v.z()};
            if (DrawInlineDragScalarN(id.c_str(), ImGuiDataType_S32, arr, 3, 0.25f, "%d",
                                      out_changed_mask, out_any_activated, out_any_active)) {
                *out_new_value = Variant(Vector3i(arr[0], arr[1], arr[2]));
                if (out_allow_merge != nullptr) {
                    *out_allow_merge = true;
                }
                return true;
            }
            return false;
        }
        case TypeCategory::Vector3f: {
            Vector3f v = current_value.convert<Vector3f>();
            float arr[3] = {v.x(), v.y(), v.z()};
            if (DrawInlineDragScalarN(id.c_str(), ImGuiDataType_Float, arr, 3, 0.05f, "%.3f",
                                      out_changed_mask, out_any_activated, out_any_active)) {
                *out_new_value = Variant(Vector3f(arr[0], arr[1], arr[2]));
                if (out_allow_merge != nullptr) {
                    *out_allow_merge = true;
                }
                return true;
            }
            return false;
        }
        case TypeCategory::Vector3d: {
            Vector3d v = current_value.convert<Vector3d>();
            double arr[3] = {v.x(), v.y(), v.z()};
            if (DrawInlineDragScalarN(id.c_str(), ImGuiDataType_Double, arr, 3, 0.05f, "%.3f",
                                      out_changed_mask, out_any_activated, out_any_active)) {
                *out_new_value = Variant(Vector3d(arr[0], arr[1], arr[2]));
                if (out_allow_merge != nullptr) {
                    *out_allow_merge = true;
                }
                return true;
            }
            return false;
        }
        case TypeCategory::Vector4i: {
            Vector4i v = current_value.convert<Vector4i>();
            int arr[4] = {v.x(), v.y(), v.z(), v.w()};
            if (DrawInlineDragScalarN(id.c_str(), ImGuiDataType_S32, arr, 4, 0.25f, "%d",
                                      out_changed_mask, out_any_activated, out_any_active)) {
                *out_new_value = Variant(Vector4i(arr[0], arr[1], arr[2], arr[3]));
                if (out_allow_merge != nullptr) {
                    *out_allow_merge = true;
                }
                return true;
            }
            return false;
        }
        case TypeCategory::Vector4f: {
            Vector4f v = current_value.convert<Vector4f>();
            float arr[4] = {v.x(), v.y(), v.z(), v.w()};
            if (DrawInlineDragScalarN(id.c_str(), ImGuiDataType_Float, arr, 4, 0.05f, "%.3f",
                                      out_changed_mask, out_any_activated, out_any_active)) {
                *out_new_value = Variant(Vector4f(arr[0], arr[1], arr[2], arr[3]));
                if (out_allow_merge != nullptr) {
                    *out_allow_merge = true;
                }
                return true;
            }
            return false;
        }
        case TypeCategory::Vector4d: {
            Vector4d v = current_value.convert<Vector4d>();
            double arr[4] = {v.x(), v.y(), v.z(), v.w()};
            if (DrawInlineDragScalarN(id.c_str(), ImGuiDataType_Double, arr, 4, 0.05f, "%.3f",
                                      out_changed_mask, out_any_activated, out_any_active)) {
                *out_new_value = Variant(Vector4d(arr[0], arr[1], arr[2], arr[3]));
                if (out_allow_merge != nullptr) {
                    *out_allow_merge = true;
                }
                return true;
            }
            return false;
        }
        case TypeCategory::Ref:
            return DrawInlineResourceValueEditor(
                    id_suffix, value_type, current_value, runtime_target, out_new_value, out_newly_created);
        default: {
            const std::string preview = PropertyDataModel::FormatVariantPreview(current_value, 64);
            ImGui::TextDisabled("%s", preview.c_str());
            return false;
        }
    }
}

void ClampPageIndex(std::size_t total_count,
                    std::size_t page_size,
                    std::size_t* page_index) {
    if (page_index == nullptr || page_size == 0) {
        return;
    }
    if (total_count == 0) {
        *page_index = 0;
        return;
    }
    const std::size_t page_count = (total_count + page_size - 1) / page_size;
    if (*page_index >= page_count) {
        *page_index = page_count - 1;
    }
}

void DrawPaginationControls(const char* id_prefix,
                            std::size_t total_count,
                            std::size_t page_size,
                            std::size_t* page_index) {
    ClampPageIndex(total_count, page_size, page_index);
    if (total_count <= page_size || page_index == nullptr || page_size == 0) {
        return;
    }
    const std::size_t page_count = (total_count + page_size - 1) / page_size;

    const std::size_t start = (*page_index) * page_size;
    const std::size_t end = std::min(total_count, start + page_size);

    ImGui::PushID(id_prefix);
    const bool at_first = (*page_index == 0);
    if (at_first) {
        ImGui::BeginDisabled();
    }
    if (ImGui::SmallButton("<")) {
        --(*page_index);
    }
    if (at_first) {
        ImGui::EndDisabled();
    }
    ImGui::SameLine();
    ImGui::TextDisabled("%zu-%zu / %zu (p.%zu/%zu)",
                        start,
                        end > 0 ? end - 1 : 0,
                        total_count,
                        *page_index + 1,
                        page_count);
    ImGui::SameLine();
    const bool at_last = (*page_index + 1 >= page_count);
    if (at_last) {
        ImGui::BeginDisabled();
    }
    if (ImGui::SmallButton(">")) {
        ++(*page_index);
    }
    if (at_last) {
        ImGui::EndDisabled();
    }
    ImGui::PopID();
}

bool IsEditableKeyType(const Type& key_type) {
    const TypeCategory cat = GetTypeCategory(key_type);
    return cat == TypeCategory::String ||
           cat == TypeCategory::Enum ||
           cat == TypeCategory::Int8 ||
           cat == TypeCategory::Int16 ||
           cat == TypeCategory::Int32 ||
           cat == TypeCategory::Int64 ||
           cat == TypeCategory::UInt8 ||
           cat == TypeCategory::UInt16 ||
           cat == TypeCategory::UInt32 ||
           cat == TypeCategory::UInt64;
}

bool AssociativeKeysExactEqual(const Variant& left, const Variant& right) {
    if (!left.is_valid() || !right.is_valid()) {
        return false;
    }
    const Type type = left.get_type();
    if (type != right.get_type()) {
        return false;
    }
    if (left == right) {
        return true;
    }
    if (type.is_arithmetic() || type == Type::get<std::string>() || type.is_enumeration()) {
        return false;
    }
    return (left >= right) && (right >= left);
}

} // namespace

EditorPropertySequenceContainer::EditorPropertySequenceContainer(
        TypeCategory type_category,
        std::unique_ptr<VariantDataModel> variant_data_model)
    : EditorBuiltInProperty(type_category, std::move(variant_data_model)),
      container_model_(property_data_model_) {
}

void EditorPropertySequenceContainer::OnImGuiContent() {
    SequenceContainerDataModel::ScopedReadSnapshot read_snapshot(&container_model_);
    const std::size_t count = container_model_.GetSize();
    const bool can_add = container_model_.CanAddElement();
    const bool can_clear = container_model_.CanClear();
    const bool can_remove = container_model_.CanRemoveElement();
    const bool can_reorder = container_model_.CanReorderElements();
    const bool is_fixed = !container_model_.IsDynamic() ||
                          property_data_model_->GetPropertyInfo().container_info.fixed_size.has_value() ||
                          !property_data_model_->GetPropertyInfo().container_info.resizable;

    const bool mixed_sizes = container_model_.HasMixedSizes();
    const std::string tree_id = GetImGuiID("_seq");
    const std::string display_label = mixed_sizes
            ? "Array [mixed]"
            : (is_fixed
                    ? fmt::format("Array [{} fixed]", count)
                    : fmt::format("Array [{}]", count));

    const bool open = ImGui::TreeNodeEx(
            tree_id.c_str(),
            ImGuiTreeNodeFlags_SpanLabelWidth |
                    ImGuiTreeNodeFlags_FramePadding |
                    ImGuiTreeNodeFlags_NoTreePushOnOpen,
            "%s",
            display_label.c_str());

    const float header_btn_spacing =
            ImGui::GetStyle().FramePadding.x + ImGui::GetStyle().ItemSpacing.x;
    if (can_add) {
        ImGui::SameLine(0.0f, header_btn_spacing);
        if (ImGui::SmallButton(fmt::format("{}{}", ICON_MDI_PLUS, GetImGuiID("_add")).c_str())) {
            if (container_model_.AppendDefaultElement()) {
                status_error_.clear();
                const std::size_t new_count = container_model_.GetSize();
                if (new_count > 0) {
                    page_index_ = (new_count - 1) / kPageSize;
                }
            } else {
                status_error_ = "Rejected adding element.";
            }
        }
    }
    if (can_clear) {
        ImGui::SameLine(0.0f, can_add ? ImGui::GetStyle().ItemInnerSpacing.x : header_btn_spacing);
        if (ImGui::SmallButton(fmt::format("{}{}", ICON_MDI_DELETE_SWEEP, GetImGuiID("_clr")).c_str())) {
            if (container_model_.Clear()) {
                status_error_.clear();
                page_index_ = 0;
            } else {
                status_error_ = "Rejected clearing array.";
            }
        }
    }

    const std::size_t current_count = container_model_.GetSize();
    ClampPageIndex(current_count, kPageSize, &page_index_);

    if (open) {
        ImGui::TreePush(tree_id.c_str());
        if (current_count == 0) {
            ImGui::TextDisabled("Empty");
        } else {
            DrawPaginationControls("SeqPage", current_count, kPageSize, &page_index_);
            const std::size_t start = page_index_ * kPageSize;
            const std::size_t end = std::min(current_count, start + kPageSize);
            const Type elem_type = container_model_.GetValueType();
            const bool runtime_target = property_data_model_->IsRuntimeTarget();

            for (std::size_t i = start; i < end; ++i) {
                ImGui::PushID(static_cast<int>(i));
                const bool elem_editable = container_model_.CanSetElement(i);
                const bool elem_mixed = container_model_.HasMixedElement(i);
                const std::string label = elem_mixed
                        ? (container_model_.GetElementLabel(i) + " *")
                        : container_model_.GetElementLabel(i);
                ImGui::AlignTextToFramePadding();
                ImGui::TextDisabled("%s", label.c_str());
                ImGui::SameLine();

                const float btn_w = ImGui::GetFrameHeight();
                const float spacing = ImGui::GetStyle().ItemInnerSpacing.x;
                int button_count = 0;
                if (can_reorder) {
                    button_count += 2;
                }
                if (can_remove) {
                    button_count += 1;
                }
                const float buttons_total_w = button_count > 0
                        ? static_cast<float>(button_count) * (btn_w + spacing)
                        : 0.0f;
                ImGui::SetNextItemWidth(std::max(40.0f, ImGui::GetContentRegionAvail().x - buttons_total_w));

                Variant current_val = container_model_.GetValue(i);
                Variant next_val;
                bool allow_merge = false;
                std::uint32_t changed_mask = 0;
                bool any_activated = false;
                bool any_active = false;
                Ref<Resource> created_res;
                bool invalid_input = false;
                if (!elem_editable) {
                    ImGui::BeginDisabled();
                }
                if (DrawInlineVariantEditor(
                            fmt::format("_seq_{}", i).c_str(),
                            elem_type,
                            current_val,
                            runtime_target,
                            &next_val,
                            &allow_merge,
                            &changed_mask,
                            &any_activated,
                            &any_active,
                            &created_res,
                            &invalid_input)) {
                    std::uint64_t gesture_id = 0;
                    if (allow_merge) {
                        if (any_activated ||
                            active_gesture_index_ != i ||
                            active_gesture_component_mask_ != changed_mask ||
                            active_gesture_id_ == 0) {
                            active_gesture_id_ = PropertyDataModel::AllocateEditGestureId();
                            active_gesture_index_ = i;
                            active_gesture_component_mask_ = changed_mask;
                        }
                        gesture_id = active_gesture_id_;
                        if (!any_active) {
                            active_gesture_id_ = 0;
                            active_gesture_index_ = static_cast<std::size_t>(-1);
                            active_gesture_component_mask_ = 0;
                        }
                    }
                    const bool applied = changed_mask != 0
                            ? container_model_.SetElementComponents(
                                      i, std::move(next_val), changed_mask, allow_merge, gesture_id)
                            : container_model_.SetElementValue(
                                      i, std::move(next_val), allow_merge, gesture_id);
                    if (applied) {
                        status_error_.clear();
                        if (runtime_target && created_res.IsValid()) {
                            if (Editor* editor = Editor::GetInstanceOrNull(); editor != nullptr) {
                                editor->RegisterRuntimeResource(created_res.Get());
                            }
                        }
                    } else {
                        status_error_ = fmt::format("Element {} value was rejected.", label);
                    }
                } else if (invalid_input) {
                    status_error_ = fmt::format("Element {} value is invalid or out of range.", label);
                } else if (active_gesture_index_ == i && !any_active) {
                    active_gesture_id_ = 0;
                    active_gesture_index_ = static_cast<std::size_t>(-1);
                    active_gesture_component_mask_ = 0;
                }
                if (!elem_editable) {
                    ImGui::EndDisabled();
                    if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled |
                                             ImGuiHoveredFlags_DelayNormal |
                                             ImGuiHoveredFlags_NoSharedDelay)) {
                        ImGui::SetTooltip("Incompatible array lengths across selected nodes.");
                    }
                }

                if (can_reorder) {
                    const bool can_move_up = (i > 0) && container_model_.CanMoveElement(i, i - 1);
                    ImGui::SameLine(0.0f, spacing);
                    if (!can_move_up) {
                        ImGui::BeginDisabled();
                    }
                    if (ImGui::SmallButton(ICON_MDI_ARROW_UP)) {
                        if (container_model_.MoveElement(i, i - 1)) {
                            status_error_.clear();
                        }
                    }
                    if (!can_move_up) {
                        ImGui::EndDisabled();
                    }
                    const bool can_move_down = (i + 1 < current_count) && container_model_.CanMoveElement(i, i + 1);
                    ImGui::SameLine(0.0f, spacing);
                    if (!can_move_down) {
                        ImGui::BeginDisabled();
                    }
                    if (ImGui::SmallButton(ICON_MDI_ARROW_DOWN)) {
                        if (container_model_.MoveElement(i, i + 1)) {
                            status_error_.clear();
                        }
                    }
                    if (!can_move_down) {
                        ImGui::EndDisabled();
                    }
                }
                if (can_remove) {
                    const bool can_remove_row = container_model_.CanRemoveElementAt(i);
                    ImGui::SameLine(0.0f, spacing);
                    if (!can_remove_row) {
                        ImGui::BeginDisabled();
                    }
                    if (ImGui::SmallButton(ICON_MDI_MINUS)) {
                        if (container_model_.RemoveElement(i)) {
                            status_error_.clear();
                            ClampPageIndex(container_model_.GetSize(), kPageSize, &page_index_);
                            if (!can_remove_row) {
                                ImGui::EndDisabled();
                            }
                            ImGui::PopID();
                            break;
                        }
                        status_error_ = "Rejected removing element.";
                    }
                    if (!can_remove_row) {
                        ImGui::EndDisabled();
                    }
                }
                ImGui::PopID();
            }
        }
        if (!status_error_.empty()) {
            ImGui::PushStyleColor(ImGuiCol_Text, ImVec4(1.0f, 0.45f, 0.40f, 1.0f));
            ImGui::TextWrapped("%s", status_error_.c_str());
            ImGui::PopStyleColor();
        }
        ImGui::TreePop();
    }
}

EditorPropertyAssociativeContainer::EditorPropertyAssociativeContainer(
        TypeCategory type_category,
        std::unique_ptr<VariantDataModel> variant_data_model)
    : EditorBuiltInProperty(type_category, std::move(variant_data_model)),
      container_model_(property_data_model_) {
}

void EditorPropertyAssociativeContainer::OnImGuiContent() {
    AssociativeContainerDataModel::ScopedReadSnapshot read_snapshot(&container_model_);
    const bool is_set = container_model_.IsKeyOnlyType();
    const std::size_t count = container_model_.GetSize();
    const Type key_type = container_model_.GetKeyType();
    const Type value_type = container_model_.GetValueType();
    const bool can_add = container_model_.CanAddEntry() && IsEditableKeyType(key_type);
    const bool can_remove = container_model_.CanRemoveEntry();
    const bool can_clear = container_model_.CanClear();

    const std::string tree_id = GetImGuiID("_assoc");
    const std::string display_label = fmt::format("{} [{}]", is_set ? "Set" : "Map", count);
    const bool open = ImGui::TreeNodeEx(
            tree_id.c_str(),
            ImGuiTreeNodeFlags_SpanLabelWidth |
                    ImGuiTreeNodeFlags_FramePadding |
                    ImGuiTreeNodeFlags_NoTreePushOnOpen,
            "%s",
            display_label.c_str());

    auto reset_active_gesture = [&]() {
        active_gesture_id_ = 0;
        active_gesture_key_ = Variant();
        active_gesture_component_mask_ = 0;
    };

    const float header_btn_spacing =
            ImGui::GetStyle().FramePadding.x + ImGui::GetStyle().ItemSpacing.x;
    if (can_clear) {
        ImGui::SameLine(0.0f, header_btn_spacing);
        if (ImGui::SmallButton(fmt::format("{}{}", ICON_MDI_DELETE_SWEEP, GetImGuiID("_aclr")).c_str())) {
            if (container_model_.Clear()) {
                status_error_.clear();
                page_index_ = 0;
                reset_active_gesture();
            } else {
                status_error_ = "Rejected clearing container.";
            }
        }
    }

    if (!open) {
        reset_active_gesture();
    }

    if (open) {
        ImGui::TreePush(tree_id.c_str());
        if (can_add) {
            const float add_btn_w = ImGui::CalcTextSize("Add").x + ImGui::GetStyle().FramePadding.x * 2.0f + 4.0f;
            const float spacing = ImGui::GetStyle().ItemInnerSpacing.x;
            ImGui::SetNextItemWidth(std::max(40.0f, ImGui::GetContentRegionAvail().x - add_btn_w - spacing));

            const TypeCategory key_cat = GetTypeCategory(key_type);
            Variant new_key;
            bool submit_add = false;
            if (key_cat == TypeCategory::String) {
                submit_add = ImGui::InputTextWithHint(
                        GetImGuiID("_newkey").c_str(),
                        "New key...",
                        &pending_key_text_,
                        ImGuiInputTextFlags_EnterReturnsTrue);
                new_key = Variant(pending_key_text_);
            } else if (key_cat == TypeCategory::Enum) {
                const auto enumeration = key_type.get_enumeration();
                std::vector<const char*> names;
                for (const auto& name : enumeration.get_names()) {
                    names.push_back(name.data());
                }
                if (!names.empty()) {
                    pending_key_enum_ = std::clamp(pending_key_enum_, 0, static_cast<int>(names.size()) - 1);
                    ImGui::Combo(GetImGuiID("_newkey_enum").c_str(),
                                 &pending_key_enum_,
                                 names.data(),
                                 static_cast<int>(names.size()));
                    Variant ev(std::string(names[static_cast<std::size_t>(pending_key_enum_)]));
                    if (ev.convert(key_type)) {
                        new_key = std::move(ev);
                    }
                }
            } else {
                const bool is_unsigned_key = IsUnsignedIntegerCategory(key_cat);
                submit_add = ImGui::InputTextWithHint(
                        GetImGuiID(is_unsigned_key ? "_newkey_uint" : "_newkey_int").c_str(),
                        is_unsigned_key ? "Unsigned integer..." : "Integer...",
                        &pending_key_int_text_,
                        ImGuiInputTextFlags_EnterReturnsTrue | ImGuiInputTextFlags_AutoSelectAll);
                TryParseStrictIntegerVariant(pending_key_int_text_, key_type, &new_key);
            }

            ImGui::SameLine(0.0f, spacing);
            if (ImGui::SmallButton(fmt::format("Add{}", GetImGuiID("_addbtn")).c_str()) || submit_add) {
                if (!new_key.is_valid()) {
                    status_error_ = "Invalid or out-of-range key.";
                } else if (container_model_.ContainsKey(new_key)) {
                    status_error_ = "Duplicate key rejected.";
                } else if (container_model_.InsertDefaultEntry(std::move(new_key))) {
                    status_error_.clear();
                    pending_key_text_.clear();
                } else {
                    status_error_ = "Failed to insert entry.";
                }
            }
        }

        const std::size_t total_entries = container_model_.GetSize();
        ClampPageIndex(total_entries, kPageSize, &page_index_);
        if (total_entries == 0) {
            reset_active_gesture();
            ImGui::TextDisabled("Empty");
        } else {
            DrawPaginationControls("AssocPage", total_entries, kPageSize, &page_index_);
            ClampPageIndex(total_entries, kPageSize, &page_index_);
            const std::size_t start = page_index_ * kPageSize;
            const auto entries = container_model_.GetSortedEntriesPage(start, kPageSize);
            const bool runtime_target = property_data_model_->IsRuntimeTarget();
            bool active_gesture_still_live = false;

            for (std::size_t row = 0; row < entries.size(); ++row) {
                const std::size_t i = start + row;
                const auto& entry = entries[row];
                ImGui::PushID(static_cast<int>(i));

                const float btn_w = can_remove ? (ImGui::GetFrameHeight() + ImGui::GetStyle().ItemInnerSpacing.x) : 0.0f;
                const float avail = std::max(40.0f, ImGui::GetContentRegionAvail().x - btn_w);

                const bool duplicate_key = container_model_.HasDuplicateKey(entry.key);
                const bool can_rename_row = container_model_.CanRenameKey(entry.key);
                auto show_duplicate_key_tooltip = [&]() {
                    if (duplicate_key &&
                        ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled |
                                             ImGuiHoveredFlags_DelayNormal |
                                             ImGuiHoveredFlags_NoSharedDelay)) {
                        ImGui::SetTooltip("Duplicate keys cannot be edited or removed individually.");
                    }
                };
                if (is_set) {
                    ImGui::SetNextItemWidth(avail);
                    Variant renamed_key;
                    bool ignored_merge = false;
                    bool invalid_key_input = false;
                    if (!can_rename_row) {
                        ImGui::BeginDisabled();
                    }
                    if (DrawInlineVariantEditor(
                                fmt::format("_setk_{}", i).c_str(),
                                key_type,
                                entry.key,
                                runtime_target,
                                &renamed_key,
                                &ignored_merge,
                                nullptr,
                                nullptr,
                                nullptr,
                                nullptr,
                                &invalid_key_input)) {
                        if (!AssociativeKeysExactEqual(entry.key, renamed_key)) {
                            if (container_model_.RenameKey(entry.key, std::move(renamed_key))) {
                                status_error_.clear();
                                reset_active_gesture();
                            } else {
                                status_error_ = "Duplicate or invalid key rejected.";
                            }
                        }
                    } else if (invalid_key_input) {
                        status_error_ = "Invalid or out-of-range key.";
                    }
                    if (!can_rename_row) {
                        ImGui::EndDisabled();
                        show_duplicate_key_tooltip();
                    }
                } else {
                    const float key_w = std::max(40.0f, avail * 0.38f);
                    const float val_w = std::max(40.0f, avail - key_w - ImGui::GetStyle().ItemInnerSpacing.x);
                    ImGui::SetNextItemWidth(key_w);
                    Variant renamed_key;
                    bool ignored_merge = false;
                    bool invalid_key_input = false;
                    if (IsEditableKeyType(key_type)) {
                        if (!can_rename_row) {
                            ImGui::BeginDisabled();
                        }
                        if (DrawInlineVariantEditor(
                                    fmt::format("_mapk_{}", i).c_str(),
                                    key_type,
                                    entry.key,
                                    runtime_target,
                                    &renamed_key,
                                    &ignored_merge,
                                    nullptr,
                                    nullptr,
                                    nullptr,
                                    nullptr,
                                    &invalid_key_input)) {
                            if (!AssociativeKeysExactEqual(entry.key, renamed_key)) {
                                if (container_model_.RenameKey(entry.key, std::move(renamed_key))) {
                                    status_error_.clear();
                                    reset_active_gesture();
                                } else {
                                    status_error_ = "Duplicate or invalid key rejected.";
                                }
                            }
                        } else if (invalid_key_input) {
                            status_error_ = "Invalid or out-of-range key.";
                        }
                        if (!can_rename_row) {
                            ImGui::EndDisabled();
                            show_duplicate_key_tooltip();
                        }
                    } else {
                        ImGui::TextDisabled("%s", entry.sort_key.c_str());
                    }

                    ImGui::SameLine(0.0f, ImGui::GetStyle().ItemInnerSpacing.x);
                    ImGui::SetNextItemWidth(val_w);
                    const bool can_edit_val = container_model_.CanSetEntryValue(entry.key);
                    Variant next_val;
                    bool allow_merge = false;
                    std::uint32_t changed_mask = 0;
                    bool any_activated = false;
                    bool any_active = false;
                    Ref<Resource> created_res;
                    bool invalid_val_input = false;
                    if (!can_edit_val) {
                        ImGui::BeginDisabled();
                    }
                    if (DrawInlineVariantEditor(
                                fmt::format("_mapv_{}", i).c_str(),
                                value_type,
                                entry.value,
                                runtime_target,
                                &next_val,
                                &allow_merge,
                                &changed_mask,
                                &any_activated,
                                &any_active,
                                &created_res,
                                &invalid_val_input)) {
                        std::uint64_t gesture_id = 0;
                        if (allow_merge) {
                            if (any_activated ||
                                !AssociativeKeysExactEqual(active_gesture_key_, entry.key) ||
                                active_gesture_component_mask_ != changed_mask ||
                                active_gesture_id_ == 0) {
                                active_gesture_id_ = PropertyDataModel::AllocateEditGestureId();
                                active_gesture_key_ = entry.key;
                                active_gesture_component_mask_ = changed_mask;
                            }
                            gesture_id = active_gesture_id_;
                            if (any_active) {
                                active_gesture_still_live = true;
                            } else {
                                reset_active_gesture();
                            }
                        } else if (AssociativeKeysExactEqual(active_gesture_key_, entry.key)) {
                            reset_active_gesture();
                        }
                        const bool applied = changed_mask != 0
                                ? container_model_.SetEntryValueComponents(
                                          entry.key, std::move(next_val), changed_mask, allow_merge, gesture_id)
                                : container_model_.SetEntryValue(
                                          entry.key, std::move(next_val), allow_merge, gesture_id);
                        if (applied) {
                            status_error_.clear();
                            if (runtime_target && created_res.IsValid()) {
                                if (Editor* editor = Editor::GetInstanceOrNull(); editor != nullptr) {
                                    editor->RegisterRuntimeResource(created_res.Get());
                                }
                            }
                        } else {
                            status_error_ = "Entry value was rejected.";
                        }
                    } else if (invalid_val_input) {
                        status_error_ = "Invalid or out-of-range value.";
                    } else if (active_gesture_id_ != 0 &&
                               any_active &&
                               AssociativeKeysExactEqual(active_gesture_key_, entry.key)) {
                        active_gesture_still_live = true;
                    }
                    if (!can_edit_val) {
                        ImGui::EndDisabled();
                        show_duplicate_key_tooltip();
                    }
                }

                if (can_remove) {
                    const bool can_remove_row = container_model_.CanRemoveKey(entry.key);
                    ImGui::SameLine(0.0f, ImGui::GetStyle().ItemInnerSpacing.x);
                    if (!can_remove_row) {
                        ImGui::BeginDisabled();
                    }
                    if (ImGui::SmallButton(ICON_MDI_MINUS)) {
                        if (container_model_.RemoveKey(entry.key)) {
                            status_error_.clear();
                            reset_active_gesture();
                            ClampPageIndex(container_model_.GetSize(), kPageSize, &page_index_);
                            if (!can_remove_row) {
                                ImGui::EndDisabled();
                            }
                            ImGui::PopID();
                            break;
                        }
                        status_error_ = "Rejected removing entry.";
                    }
                    if (!can_remove_row) {
                        ImGui::EndDisabled();
                        show_duplicate_key_tooltip();
                    }
                }

                ImGui::PopID();
            }
            if (active_gesture_id_ != 0 && !active_gesture_still_live) {
                reset_active_gesture();
            }
        }

        if (!status_error_.empty()) {
            ImGui::PushStyleColor(ImGuiCol_Text, ImVec4(1.0f, 0.45f, 0.40f, 1.0f));
            ImGui::TextWrapped("%s", status_error_.c_str());
            ImGui::PopStyleColor();
        }
        ImGui::TreePop();
    }
}

} // namespace gobot
