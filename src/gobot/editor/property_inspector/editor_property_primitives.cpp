/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * This file is created by Qiqi Wu, 23-3-28
 * SPDX-License-Identifier: Apache-2.0
 */

#include "gobot/editor/property_inspector/editor_property_primitives.hpp"
#include "gobot/editor/editor.hpp"
#include "imgui_stdlib.h"
#include "imgui.h"
#include "imgui_internal.h"
#include "gobot/log.hpp"
#include "imgui_extension/file_browser/ImFileBrowser.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <type_traits>

namespace gobot {
namespace {

bool InputScalarCommit(const char* id,
                       ImGuiDataType data_type,
                       void* value,
                       const char* format = nullptr,
                       ImGuiInputTextFlags flags = ImGuiInputTextFlags_EnterReturnsTrue) {
    const bool enter_pressed = ImGui::InputScalar(id, data_type, value, nullptr, nullptr, format, flags);
    return (enter_pressed || ImGui::IsItemDeactivatedAfterEdit()) && ImGui::IsItemEdited();
}

void DrawUnitSuffix(const std::string& unit) {
    if (unit.empty()) {
        return;
    }
    const float spacing = ImGui::GetStyle().ItemInnerSpacing.x;
    ImGui::SameLine(0.0f, spacing);
    ImGui::TextDisabled("%s", unit.c_str());
}

float ComputeScalarInputWidth(const std::string& unit) {
    const float spacing = ImGui::GetStyle().ItemInnerSpacing.x;
    const float unit_width = unit.empty() ? 0.0f : (ImGui::CalcTextSize(unit.c_str()).x + spacing);
    return std::max(1.0f, ImGui::GetContentRegionAvail().x - unit_width);
}

template <typename T>
T ClampDoubleToType(double v) {
    const double lo = static_cast<double>(std::numeric_limits<T>::lowest());
    const double hi = static_cast<double>(std::numeric_limits<T>::max());
    return static_cast<T>(std::clamp(v, lo, hi));
}

bool ParseStrictDouble(const std::string& text, double* out_value) {
    const char* begin = text.c_str();
    while (*begin == ' ' || *begin == '\t') {
        ++begin;
    }
    if (*begin == '\0') {
        return false;
    }
    char* end = nullptr;
    const double parsed = std::strtod(begin, &end);
    if (end == begin || !std::isfinite(parsed)) {
        return false;
    }
    while (*end == ' ' || *end == '\t') {
        ++end;
    }
    if (*end != '\0') {
        return false;
    }
    if (out_value != nullptr) {
        *out_value = parsed;
    }
    return true;
}

template <typename T>
void DrawIntegerScalarEditor(PropertyDataModel* model,
                             const std::string& widget_id,
                             ImGuiDataType data_type,
                             T value,
                             std::uint64_t* active_gesture_id,
                             std::string* mixed_input_buf) {
    const PropertyInfo& info = model->GetPropertyInfo();
    const PropertyDisplayUnit display_unit = model->GetDisplayUnit();
    if (display_unit.has_conflict) {
        ImGui::BeginDisabled();
        char buf[] = "<mixed units>";
        ImGui::InputText(widget_id.c_str(), buf, sizeof(buf), ImGuiInputTextFlags_ReadOnly);
        ImGui::EndDisabled();
        return;
    }

    ImGui::SetNextItemWidth(ComputeScalarInputWidth(display_unit.unit));
    const bool gesture_active = active_gesture_id != nullptr && *active_gesture_id != 0;
    if (model->HasMixedValues() && mixed_input_buf != nullptr && !gesture_active) {
        const bool enter = ImGui::InputTextWithHint(
                (widget_id + "_mixed").c_str(),
                "— (mixed)",
                mixed_input_buf,
                ImGuiInputTextFlags_EnterReturnsTrue);
        const bool deactivated = ImGui::IsItemDeactivatedAfterEdit();
        DrawUnitSuffix(display_unit.unit);
        if ((enter || deactivated) && !mixed_input_buf->empty()) {
            double parsed = 0.0;
            if (ParseStrictDouble(*mixed_input_buf, &parsed)) {
                T next_val = ClampDoubleToType<T>(std::llround(parsed));
                if (info.range.has_value() && info.range->clamp_input) {
                    if (info.range->min.has_value() && std::isfinite(*info.range->min)) {
                        next_val = std::max(next_val, ClampDoubleToType<T>(*info.range->min));
                    }
                    if (info.range->max.has_value() && std::isfinite(*info.range->max)) {
                        next_val = std::min(next_val, ClampDoubleToType<T>(*info.range->max));
                    }
                }
                model->SetValue(next_val, false, 0);
            }
            mixed_input_buf->clear();
        }
        if (!ImGui::IsItemActive()) {
            mixed_input_buf->clear();
        }
        return;
    }

    bool committed = false;
    bool continuous_edit = false;
    if (info.range.has_value()) {
        const PropertyRange& range = *info.range;
        const bool has_min = range.min.has_value() && std::isfinite(*range.min);
        const bool has_max = range.max.has_value() && std::isfinite(*range.max);
        T min_v = has_min ? ClampDoubleToType<T>(*range.min) : std::numeric_limits<T>::lowest();
        T max_v = has_max ? ClampDoubleToType<T>(*range.max) : std::numeric_limits<T>::max();
        const ImGuiSliderFlags slider_flags = range.clamp_input ? ImGuiSliderFlags_AlwaysClamp : ImGuiSliderFlags_None;

        if (range.use_slider && has_min && has_max) {
            committed = ImGui::SliderScalar(widget_id.c_str(), data_type, &value, &min_v, &max_v, nullptr, slider_flags);
            continuous_edit = true;
        } else if (range.step > 0.0) {
            const float speed = static_cast<float>(std::max(0.01, range.step));
            const void* p_min = has_min ? static_cast<const void*>(&min_v) : nullptr;
            const void* p_max = has_max ? static_cast<const void*>(&max_v) : nullptr;
            committed = ImGui::DragScalar(widget_id.c_str(), data_type, &value, speed, p_min, p_max, nullptr, slider_flags);
            continuous_edit = true;
        } else {
            committed = InputScalarCommit(widget_id.c_str(), data_type, &value);
            if (committed && range.clamp_input) {
                if (has_min && value < min_v) {
                    value = min_v;
                }
                if (has_max && value > max_v) {
                    value = max_v;
                }
            }
        }
    } else {
        committed = InputScalarCommit(widget_id.c_str(), data_type, &value);
    }

    std::uint64_t gesture_id = 0;
    if (continuous_edit && active_gesture_id != nullptr) {
        if (ImGui::IsItemActivated() || (committed && *active_gesture_id == 0)) {
            *active_gesture_id = PropertyDataModel::AllocateEditGestureId();
        }
        gesture_id = *active_gesture_id;
        if (!ImGui::IsItemActive()) {
            *active_gesture_id = 0;
        }
    }

    DrawUnitSuffix(display_unit.unit);
    if (committed) {
        model->SetValue(value, continuous_edit, gesture_id);
    }
}

template <typename T>
void DrawFloatingScalarEditor(PropertyDataModel* model,
                              const std::string& widget_id,
                              ImGuiDataType data_type,
                              T stored_value,
                              std::uint64_t* active_gesture_id,
                              std::string* mixed_input_buf) {
    const PropertyInfo& info = model->GetPropertyInfo();
    const PropertyDisplayUnit display_unit = model->GetDisplayUnit();
    if (display_unit.has_conflict) {
        ImGui::BeginDisabled();
        char buf[] = "<mixed units>";
        ImGui::InputText(widget_id.c_str(), buf, sizeof(buf), ImGuiInputTextFlags_ReadOnly);
        ImGui::EndDisabled();
        return;
    }

    ImGui::SetNextItemWidth(ComputeScalarInputWidth(display_unit.unit));
    const bool gesture_active = active_gesture_id != nullptr && *active_gesture_id != 0;
    if (model->HasMixedValues() && mixed_input_buf != nullptr && !gesture_active) {
        const bool enter = ImGui::InputTextWithHint(
                (widget_id + "_mixed").c_str(),
                "— (mixed)",
                mixed_input_buf,
                ImGuiInputTextFlags_EnterReturnsTrue);
        const bool deactivated = ImGui::IsItemDeactivatedAfterEdit();
        DrawUnitSuffix(display_unit.unit);
        if ((enter || deactivated) && !mixed_input_buf->empty()) {
            double parsed_display = 0.0;
            double next_stored = 0.0;
            if (ParseStrictDouble(*mixed_input_buf, &parsed_display) &&
                model->FromDisplayScalar(parsed_display, &next_stored)) {
                if (info.range.has_value() && info.range->clamp_input) {
                    if (info.range->min.has_value() && std::isfinite(*info.range->min)) {
                        next_stored = std::max(next_stored, *info.range->min);
                    }
                    if (info.range->max.has_value() && std::isfinite(*info.range->max)) {
                        next_stored = std::min(next_stored, *info.range->max);
                    }
                }
                const T typed_stored = static_cast<T>(next_stored);
                if (std::isfinite(typed_stored)) {
                    model->SetValue(typed_stored, false, 0);
                }
            }
            mixed_input_buf->clear();
        }
        if (!ImGui::IsItemActive()) {
            mixed_input_buf->clear();
        }
        return;
    }

    T display_value = static_cast<T>(model->ToDisplayScalar(static_cast<double>(stored_value)));

    constexpr const char* kFormat = std::is_same_v<T, double> ? "%.12g" : "%.6g";

    bool committed = false;
    bool continuous_edit = false;
    if (info.range.has_value()) {
        const PropertyRange& range = *info.range;
        const bool has_min = range.min.has_value() && std::isfinite(*range.min);
        const bool has_max = range.max.has_value() && std::isfinite(*range.max);
        T min_v = has_min ? static_cast<T>(model->ToDisplayScalar(*range.min)) : std::numeric_limits<T>::lowest();
        T max_v = has_max ? static_cast<T>(model->ToDisplayScalar(*range.max)) : std::numeric_limits<T>::max();
        const ImGuiSliderFlags slider_flags =
                (range.clamp_input ? ImGuiSliderFlags_AlwaysClamp : ImGuiSliderFlags_None) |
                ImGuiSliderFlags_NoRoundToFormat;

        if (range.use_slider && has_min && has_max) {
            committed = ImGui::SliderScalar(
                    widget_id.c_str(), data_type, &display_value, &min_v, &max_v, kFormat, slider_flags);
            continuous_edit = true;
        } else if (range.step > 0.0) {
            const double display_step = display_unit.radians_as_degrees
                    ? range.step * (180.0 / 3.14159265358979323846)
                    : range.step;
            const float speed = static_cast<float>(std::max(1.0e-5, display_step));
            const void* p_min = has_min ? static_cast<const void*>(&min_v) : nullptr;
            const void* p_max = has_max ? static_cast<const void*>(&max_v) : nullptr;
            committed = ImGui::DragScalar(
                    widget_id.c_str(), data_type, &display_value, speed, p_min, p_max, kFormat, slider_flags);
            continuous_edit = true;
        } else {
            committed = InputScalarCommit(widget_id.c_str(), data_type, &display_value, kFormat);
            if (committed && range.clamp_input) {
                if (has_min && display_value < min_v) {
                    display_value = min_v;
                }
                if (has_max && display_value > max_v) {
                    display_value = max_v;
                }
            }
        }
    } else {
        committed = InputScalarCommit(widget_id.c_str(), data_type, &display_value, kFormat);
    }

    std::uint64_t gesture_id = 0;
    if (continuous_edit && active_gesture_id != nullptr) {
        if (ImGui::IsItemActivated() || (committed && *active_gesture_id == 0)) {
            *active_gesture_id = PropertyDataModel::AllocateEditGestureId();
        }
        gesture_id = *active_gesture_id;
        if (!ImGui::IsItemActive()) {
            *active_gesture_id = 0;
        }
    }

    DrawUnitSuffix(display_unit.unit);
    if (committed) {
        double next_stored = 0.0;
        if (model->FromDisplayScalar(static_cast<double>(display_value), &next_stored)) {
            if (info.range.has_value() && info.range->clamp_input) {
                if (info.range->min.has_value() && std::isfinite(*info.range->min)) {
                    next_stored = std::max(next_stored, *info.range->min);
                }
                if (info.range->max.has_value() && std::isfinite(*info.range->max)) {
                    next_stored = std::min(next_stored, *info.range->max);
                }
            }
            const T typed_stored = static_cast<T>(next_stored);
            if (std::isfinite(typed_stored)) {
                model->SetValue(typed_stored, continuous_edit, gesture_id);
            }
        }
    }
}

} // namespace

void EditorPropertyBool::OnImGuiContent() {
    const bool mixed = property_data_model_->HasMixedValues();
    bool value = mixed ? false : property_data_model_->GetValue().to_bool();
    if (mixed) {
        ImGui::PushItemFlag(ImGuiItemFlags_MixedValue, true);
    }
    const bool clicked = ImGui::Checkbox(GetImGuiID().c_str(), &value);
    if (mixed) {
        ImGui::PopItemFlag();
    }
    if (clicked) {
        property_data_model_->SetValue(mixed ? true : value, false, 0);
    }
}

/////////////////////////////////////////////////////////////


void EditorPropertyInteger::OnImGuiContent() {
    const std::string widget_id = GetImGuiID();
    const Variant baseline = property_data_model_->GetEditableBaselineValue();
    if (type_category_ == TypeCategory::UInt8) {
        DrawIntegerScalarEditor<std::uint8_t>(
                property_data_model_, widget_id, ImGuiDataType_U8, baseline.to_uint8(),
                &active_gesture_id_, &mixed_input_buf_);
    } else if (type_category_ == TypeCategory::UInt16) {
        DrawIntegerScalarEditor<std::uint16_t>(
                property_data_model_, widget_id, ImGuiDataType_U16, baseline.to_uint16(),
                &active_gesture_id_, &mixed_input_buf_);
    } else if (type_category_ == TypeCategory::UInt32) {
        DrawIntegerScalarEditor<std::uint32_t>(
                property_data_model_, widget_id, ImGuiDataType_U32, baseline.to_uint32(),
                &active_gesture_id_, &mixed_input_buf_);
    } else if (type_category_ == TypeCategory::UInt64) {
        DrawIntegerScalarEditor<std::uint64_t>(
                property_data_model_, widget_id, ImGuiDataType_U64, baseline.to_uint64(),
                &active_gesture_id_, &mixed_input_buf_);
    } else if (type_category_ == TypeCategory::Int8) {
        DrawIntegerScalarEditor<std::int8_t>(
                property_data_model_, widget_id, ImGuiDataType_S8, baseline.to_int8(),
                &active_gesture_id_, &mixed_input_buf_);
    } else if (type_category_ == TypeCategory::Int16) {
        DrawIntegerScalarEditor<std::int16_t>(
                property_data_model_, widget_id, ImGuiDataType_S16, baseline.to_int16(),
                &active_gesture_id_, &mixed_input_buf_);
    } else if (type_category_ == TypeCategory::Int32) {
        DrawIntegerScalarEditor<std::int32_t>(
                property_data_model_, widget_id, ImGuiDataType_S32, baseline.to_int32(),
                &active_gesture_id_, &mixed_input_buf_);
    } else if (type_category_ == TypeCategory::Int64) {
        DrawIntegerScalarEditor<std::int64_t>(
                property_data_model_, widget_id, ImGuiDataType_S64, baseline.to_int64(),
                &active_gesture_id_, &mixed_input_buf_);
    }
}

//////////////////////////////////////////////////////////////////////////////////////////////

void EditorPropertyFloat::OnImGuiContent() {
    const std::string widget_id = GetImGuiID();
    const Variant baseline = property_data_model_->GetEditableBaselineValue();
    if (type_category_ == TypeCategory::Float) {
        DrawFloatingScalarEditor<float>(
                property_data_model_, widget_id, ImGuiDataType_Float, baseline.to_float(),
                &active_gesture_id_, &mixed_input_buf_);
    } else if (type_category_ == TypeCategory::Double) {
        DrawFloatingScalarEditor<double>(
                property_data_model_, widget_id, ImGuiDataType_Double, baseline.to_double(),
                &active_gesture_id_, &mixed_input_buf_);
    }
}

/////////////////////////////////////////////

// https://stackoverflow.com/questions/108318/how-can-i-test-whether-a-number-is-a-power-of-2
inline bool IsPowerOf2(int x) {
    return x > 0 && !(x & (x - 1));
}

EditorPropertyFlags::EditorPropertyFlags(TypeCategory type_category,
                                         std::unique_ptr<VariantDataModel> variant_data_model)
    : EditorBuiltInProperty(type_category, std::move(variant_data_model)),
      enumeration_(data_model_->GetValueType().get_enumeration())
{
    auto type = enumeration_.get_underlying_type();
    if (type == Type::get<std::uint8_t>()) {
        underlying_type_ = UInt8;
    } else if (type == Type::get<std::uint16_t>()) {
        underlying_type_ = UInt16;
    } else if (type == Type::get<std::uint32_t>()) {
        underlying_type_ = UInt32;
    } else if (type == Type::get<std::int8_t>()) {
        underlying_type_ = Int8;
    } else if (type == Type::get<std::int16_t>()) {
        underlying_type_ = Int16;
    } else if (type == Type::get<std::int32_t>()) {
        underlying_type_ = Int32;
    }

    for (const auto& name: enumeration_.get_names()) {
        auto value = enumeration_.name_to_value(name);
        // remove the data that are not inside {0, 2^n}
        switch (underlying_type_) {
            case UInt8: {
                if (IsPowerOf2(value.to_uint8())) {
                    names_.emplace_back(name.data(), value);
                }
            } break;
            case UInt16: {
                if (IsPowerOf2(value.to_uint16())) {
                    names_.emplace_back(name.data(), value);
                }
            } break;
            case UInt32: {
                if (IsPowerOf2(value.to_uint32())) {
                    names_.emplace_back(name.data(), value);
                }
            } break;
            case Int8: {
                if (IsPowerOf2(value.to_int8())) {
                    names_.emplace_back(name.data(), value);
                }
            } break;
            case Int16: {
                if (IsPowerOf2(value.to_int16())) {
                    names_.emplace_back(name.data(), value);
                }
            } break;
            case Int32: {
                if (IsPowerOf2(value.to_int32())) {
                    names_.emplace_back(name.data(), value);
                }
            } break;
        }
    }
}

void EditorPropertyFlags::OnImGuiContent() {
    switch (underlying_type_) {
        case UInt8: {
            uint_data_ = property_data_model_->GetValue().to_uint8();
            for (const auto& [name, value] : names_) {
                if (ImGui::CheckboxFlags(name.data(), &uint_data_, value.to_uint8())) {
                    auto new_flags = enumeration_.value_to_enum(static_cast<uint8_t>(uint_data_));
                    if (!(property_data_model_->SetValue(new_flags))) {
                        LOG_ERROR("Set flags: {:b} to {} failed", uint_data_, property_data_model_->GetPropertyName());
                    }
                }
            }
        } break;
        case UInt16: {
            uint_data_ = property_data_model_->GetValue().to_uint16();
            for (const auto &[name, value]: names_) {
                if (ImGui::CheckboxFlags(name.data(), &uint_data_, value.to_uint16())) {
                    auto new_flags = enumeration_.value_to_enum(static_cast<uint16_t>(uint_data_));
                    if (!(property_data_model_->SetValue(new_flags))) {
                        LOG_ERROR("Set flags: {:b} to {} failed", uint_data_, property_data_model_->GetPropertyName());
                    }
                }
            }
            break;
        }
        case UInt32: {
            uint_data_ = property_data_model_->GetValue().to_uint32();
            for (const auto& [name, value] : names_) {
                if (ImGui::CheckboxFlags(name.data(), &uint_data_, value.to_uint32())) {
                    auto new_flags = enumeration_.value_to_enum(static_cast<uint32_t>(uint_data_));
                    if (!(property_data_model_->SetValue(new_flags))) {
                        LOG_ERROR("Set flags: {:b} to {} failed", uint_data_, property_data_model_->GetPropertyName());
                    }
                }
            }
        } break;
        case Int8: {
            int_data_ = property_data_model_->GetValue().to_int8();
            for (const auto& [name, value] : names_) {
                if (ImGui::CheckboxFlags(name.data(), &int_data_, value.to_int8())) {
                    auto new_flags = enumeration_.value_to_enum(static_cast<int8_t>(int_data_));
                    if (!(property_data_model_->SetValue(new_flags))) {
                        LOG_ERROR("Set flags: {:b} to {} failed", int_data_, property_data_model_->GetPropertyName());
                    }
                }
            }
        } break;
        case Int16: {
            int_data_ = property_data_model_->GetValue().to_int16();
            for (const auto& [name, value] : names_) {
                if (ImGui::CheckboxFlags(name.data(), &int_data_, value.to_int16())) {
                    auto new_flags = enumeration_.value_to_enum(static_cast<int16_t>(int_data_));
                    if (!(property_data_model_->SetValue(new_flags))) {
                        LOG_ERROR("Set flags: {:b} to {} failed", int_data_, property_data_model_->GetPropertyName());
                    }
                }
            }
        } break;
        case Int32: {
            int_data_ = property_data_model_->GetValue().to_int32();
            for (const auto& [name, value] : names_) {
                if (ImGui::CheckboxFlags(name.data(), &int_data_, value.to_int32())) {
                    auto new_flags = enumeration_.value_to_enum(static_cast<int32_t>(int_data_));
                    if (!(property_data_model_->SetValue(new_flags))) {
                        LOG_ERROR("Set flags: {:b} to {} failed", int_data_, property_data_model_->GetPropertyName());
                    }
                }
            }
        } break;
    }
}

/////////////////////////////////////////////

EditorPropertyEnum::EditorPropertyEnum(TypeCategory type_category,
                                       std::unique_ptr<VariantDataModel> variant_data_model)
    : EditorBuiltInProperty(type_category, std::move(variant_data_model)),
      enumeration_(data_model_->GetValueType().get_enumeration())
{
    int i = 0;
    for (const auto& name: enumeration_.get_names()) {
        names_.emplace_back(name.data());
        names_map_.emplace(name.data(), i++);
    }
}

void EditorPropertyEnum::OnImGuiContent() {
    if (property_data_model_->HasMixedValues()) {
        if (ImGui::BeginCombo(GetImGuiID().c_str(), "— (mixed)")) {
            for (const char* name : names_) {
                if (ImGui::Selectable(name, false)) {
                    Variant data{std::string(name)};
                    if (!(data.convert(data_model_->GetValueType()) &&
                          property_data_model_->SetValue(data, false, 0))) {
                        LOG_ERROR("Set enum {} to {} failed", name, property_data_model_->GetPropertyName());
                    }
                }
            }
            ImGui::EndCombo();
        }
        return;
    }

    auto index = names_map_.at(property_data_model_->GetValue().to_string());
    if (ImGui::Combo(GetImGuiID().c_str(), &index, &names_[0], static_cast<int>(names_.size()))) {
        std::string changed_name = names_.at(static_cast<std::size_t>(index));
        Variant data(changed_name);
        if (!(data.convert(data_model_->GetValueType()) &&
              property_data_model_->SetValue(data, false, 0))) {
            LOG_ERROR("Set enum {} to {} failed", changed_name, property_data_model_->GetPropertyName());
        }
    }
}

/////////////////////////////////////////////

void EditorPropertyText::OnImGuiContent() {
    if (property_data_model_->HasMixedValues()) {
        const bool enter = ImGui::InputTextWithHint(
                (GetImGuiID() + "_mixed").c_str(),
                "— (mixed)",
                &mixed_input_buf_,
                ImGuiInputTextFlags_EnterReturnsTrue);
        if ((enter || ImGui::IsItemDeactivatedAfterEdit()) && !mixed_input_buf_.empty()) {
            property_data_model_->SetValue(mixed_input_buf_, false, 0);
            mixed_input_buf_.clear();
        }
        if (!ImGui::IsItemActive()) {
            mixed_input_buf_.clear();
        }
        return;
    }
    auto value = property_data_model_->GetValue().to_string();
    if (ImGui::InputText(GetImGuiID().c_str(), &value)) {
        property_data_model_->SetValue(value);
    }
}

//////////////////////////////////////////////////

void EditorPropertyMultilineText::OnImGuiContent() {
    if (property_data_model_->HasMixedValues()) {
        ImGui::InputTextMultiline(
                (GetImGuiID() + "_mixed").c_str(),
                &mixed_input_buf_,
                ImVec2(-FLT_MIN, ImGui::GetTextLineHeight() * 6),
                ImGuiInputTextFlags_AllowTabInput | ImGuiInputTextFlags_CtrlEnterForNewLine);
        if (ImGui::IsItemDeactivatedAfterEdit() && !mixed_input_buf_.empty()) {
            property_data_model_->SetValue(mixed_input_buf_, false, 0);
            mixed_input_buf_.clear();
        }
        if (!ImGui::IsItemActive()) {
            mixed_input_buf_.clear();
        }
        return;
    }
    auto value = property_data_model_->GetValue().to_string();
    if (ImGui::InputTextMultiline(GetImGuiID().c_str(), &value, ImVec2(-FLT_MIN, ImGui::GetTextLineHeight() * 6),
                                  ImGuiInputTextFlags_AllowTabInput | ImGuiInputTextFlags_CtrlEnterForNewLine)) {
        property_data_model_->SetValue(value);
    }
}


//////////////////////////////////////////////////////

void EditorPropertyPath::OnImGuiContent() {
    auto file_browser = Editor::GetInstance()->GetFileBrowser();
    auto path = property_data_model_->GetValue().to_string();
    if (ImGui::Button(path.c_str())) {
        file_browser->Open();
    }
    if (file_browser->HasSelected()) {
        property_data_model_->SetValue(file_browser->GetPath().string());
        file_browser->ClearSelected();
    }
}

/////////////////////////////////////////////////////


void EditorPropertyNodePath::OnImGuiContent() {
    // TODO
}

////////////////////////////////////////////////////////

void EditorPropertyColor::OnImGuiContent() {
    const bool mixed = property_data_model_->HasMixedValues();
    auto color = property_data_model_->GetEditableBaselineValue().convert<Color>();
    color_[0] = color.red();
    color_[1] = color.green();
    color_[2] = color.blue();
    color_[3] = color.alpha();
    if (mixed) {
        ImGui::TextDisabled("[mixed]");
        ImGui::SameLine();
    }
    const bool changed = ImGui::ColorEdit4(GetImGuiID().c_str(), (float*)&color_, ImGuiColorEditFlags_Float);
    if (ImGui::IsItemActivated() || (changed && active_gesture_id_ == 0)) {
        active_gesture_id_ = PropertyDataModel::AllocateEditGestureId();
    }
    const std::uint64_t gesture_id = active_gesture_id_;
    if (!ImGui::IsItemActive()) {
        active_gesture_id_ = 0;
    }
    if (changed) {
        color.red() = color_[0];
        color.green() = color_[1];
        color.blue() = color_[2];
        color.alpha() = color_[3];
        if (!property_data_model_->SetValue(color, true, gesture_id)) {
            LOG_ERROR("Set color to {} failed", property_data_model_->GetPropertyName());
        } else {
            LOG_TRACE("Inspector set Color property '{}' on '{}' to ({}, {}, {}, {}).",
                      property_data_model_->GetPropertyName(),
                      property_data_model_->GetHolderType().get_name().data(),
                      color.red(),
                      color.green(),
                      color.blue(),
                      color.alpha());
        }
    }
}

////////////////////////////////////////////////////////

void EditorPropertyObjectID::OnImGuiContent() {
    auto object_id = property_data_model_->GetValue().convert<ObjectID>();
    ImGui::TextUnformatted(object_id.IsValid() ?
                                     fmt::format("Object id: {}", object_id.operator int64_t()).c_str() :
                                     "Invalid id");
}

////////////////////////////////////////////////////////

void EditorPropertyRID::OnImGuiContent() {
    auto rid = property_data_model_->GetValue().convert<RID>();
    ImGui::TextUnformatted(rid.IsValid() ?
                           fmt::format("RID: {}", rid.GetID()).c_str() :
                           "Invalid id");
}


}
