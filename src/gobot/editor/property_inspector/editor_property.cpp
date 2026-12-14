/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * This file is created by Qiqi Wu, 23-3-28
 * SPDX-License-Identifier: Apache-2.0
 */

#include "gobot/editor/property_inspector/editor_property.hpp"

#include <fmt/format.h>

#include "gobot/editor/property_inspector/editor_property_builtin.hpp"
#include "imgui_extension/icon_fonts/icons_material_design_icons.h"

namespace gobot {
namespace {

const char* ProvenanceDisplayName(PropertyProvenance provenance) {
    switch (provenance) {
        case PropertyProvenance::ClassDefault:
            return "Class Default";
        case PropertyProvenance::ModifiedFromDefault:
            return "Modified (local)";
        case PropertyProvenance::InheritedValue:
            return "Inherited from Source Scene";
        case PropertyProvenance::AuthoredOverride:
            return "Authored Override";
        case PropertyProvenance::RejectedOverride:
            return "Rejected Override (fallback active)";
    }
    return "Class Default";
}

std::string BuildPropertyTooltip(const PropertyDataModel& model, const PropertyProvenanceInfo& info) {
    std::string tooltip = model.GetPropertyToolTipStr();
    auto append_line = [&](const std::string& line) {
        if (line.empty()) {
            return;
        }
        if (!tooltip.empty()) {
            tooltip += "\n";
        }
        tooltip += line;
    };

    if (!info.is_runtime_node) {
        if (info.is_scene_instance_property || info.provenance != PropertyProvenance::ClassDefault) {
            append_line(std::string("Source: ") + ProvenanceDisplayName(info.provenance));
        }
        if (info.has_inherited_value &&
            (info.provenance == PropertyProvenance::InheritedValue ||
             info.provenance == PropertyProvenance::AuthoredOverride ||
             info.provenance == PropertyProvenance::RejectedOverride)) {
            append_line("Inherited: " + PropertyDataModel::FormatVariantPreview(info.inherited_value));
        }
        if (info.provenance == PropertyProvenance::RejectedOverride) {
            if (!info.rejected_value_preview.empty()) {
                append_line("Rejected value: " + info.rejected_value_preview);
            } else if (info.rejected_value.is_valid()) {
                append_line("Rejected value: " + PropertyDataModel::FormatVariantPreview(info.rejected_value));
            }
        }
        if (info.has_default_value && info.provenance != PropertyProvenance::ClassDefault) {
            append_line("Default: " + PropertyDataModel::FormatVariantPreview(info.default_value));
        }
    }
    const PropertyDisplayUnit display_unit = model.GetDisplayUnit();
    if (info.is_mixed_value) {
        append_line("Value: <mixed across selected nodes>");
    }
    if (!info.multi_edit_summary.empty()) {
        append_line(info.multi_edit_summary);
    }
    if (display_unit.has_conflict && !display_unit.conflict_reason.empty()) {
        append_line("Unit conflict: " + display_unit.conflict_reason);
    } else if (!display_unit.unit.empty()) {
        append_line("Unit: " + display_unit.unit);
    }
    if (!info.disabled_reason.empty()) {
        append_line("Locked: " + info.disabled_reason);
    }
    return tooltip;
}

} // namespace

std::string EditorProperty::GetImGuiID(const char* suffix) const {
    std::string suffix_text = suffix != nullptr ? suffix : "";
    if (const auto* property_data_model = dynamic_cast<const PropertyDataModel*>(data_model_.get())) {
        const auto& cache = property_data_model->GetVariantCache();
        if (cache.object != nullptr) {
            return fmt::format("##{}:{}{}",
                               static_cast<std::uint64_t>(cache.object->GetInstanceId()),
                               property_data_model->GetPropertyName(),
                               suffix_text);
        }

        return fmt::format("##{}:{}{}",
                           fmt::ptr(&cache.variant),
                           property_data_model->GetPropertyName(),
                           suffix_text);
    }

    return fmt::format("##{}{}", fmt::ptr(this), suffix_text);
}

std::string EditorProperty::GetPropertyName() const {
    if (const auto* property_data_model = dynamic_cast<const PropertyDataModel*>(data_model_.get())) {
        return property_data_model->GetPropertyName();
    }
    return {};
}

std::string EditorProperty::GetPropertyDisplayName() const {
    if (const auto* property_data_model = dynamic_cast<const PropertyDataModel*>(data_model_.get())) {
        return property_data_model->GetPropertyNameStr();
    }
    return {};
}

std::string EditorProperty::GetPropertyGroupName() const {
    if (const auto* property_data_model = dynamic_cast<const PropertyDataModel*>(data_model_.get())) {
        return property_data_model->GetPropertyGroup();
    }
    return {};
}

bool EditorProperty::IsConditionallyVisible() const {
    if (const auto* property_data_model = dynamic_cast<const PropertyDataModel*>(data_model_.get())) {
        return property_data_model->IsConditionallyVisible();
    }
    return true;
}

bool EditorProperty::IsEffectivelyVisible() const {
    return filtered_visible_ && IsConditionallyVisible();
}

bool EditorProperty::Begin() {
    if (!IsEffectivelyVisible()) {
        return false;
    }
    return ImGuiNode::Begin();
}

bool EditorBuiltInProperty::Begin() {
    if (!IsEffectivelyVisible()) {
        disabled_open_ = false;
        return false;
    }

    const PropertyProvenanceInfo provenance = property_data_model_->GetProvenanceInfo();
    const std::string tooltip = BuildPropertyTooltip(*property_data_model_, provenance);

    ImGuiUtilities::PropertyGridRowOptions options;
    bool inline_action_clicked = false;
    bool label_right_clicked = false;
    options.out_inline_action_clicked = &inline_action_clicked;
    options.out_label_right_clicked = &label_right_clicked;

    std::string inline_tooltip;
    bool inline_action_is_revert = false;

    if (!provenance.is_runtime_node) {
        switch (provenance.provenance) {
            case PropertyProvenance::AuthoredOverride:
                options.show_accent_bar = true;
                options.accent_color = ImVec4(0.24f, 0.62f, 0.98f, 0.95f);
                options.label_color = ImVec4(0.58f, 0.84f, 1.0f, 1.0f);
                options.inline_action_icon = ICON_MDI_UNDO_VARIANT;
                options.inline_action_enabled = provenance.can_revert_to_source;
                inline_action_is_revert = true;
                inline_tooltip = provenance.can_revert_to_source
                        ? "Revert to Source (" +
                          PropertyDataModel::FormatVariantPreview(provenance.inherited_value) + ")"
                        : (provenance.disabled_reason.empty()
                                   ? "Revert to Source is disabled."
                                   : provenance.disabled_reason);
                options.inline_action_tooltip = inline_tooltip.c_str();
                break;
            case PropertyProvenance::RejectedOverride:
                options.show_accent_bar = true;
                options.accent_color = ImVec4(0.92f, 0.56f, 0.14f, 0.95f);
                options.label_color = ImVec4(1.0f, 0.78f, 0.42f, 1.0f);
                options.inline_action_icon = ICON_MDI_UNDO_VARIANT;
                options.inline_action_enabled = provenance.can_revert_to_source;
                inline_action_is_revert = true;
                inline_tooltip = "Clear Rejected Override and keep inherited value";
                options.inline_action_tooltip = inline_tooltip.c_str();
                break;
            case PropertyProvenance::InheritedValue:
                options.show_accent_bar = true;
                options.accent_color = ImVec4(0.32f, 0.66f, 0.68f, 0.65f);
                options.label_color = ImVec4(0.76f, 0.90f, 0.92f, 1.0f);
                break;
            case PropertyProvenance::ModifiedFromDefault:
                options.show_accent_bar = true;
                options.accent_color = ImVec4(0.56f, 0.68f, 0.84f, 0.55f);
                if (provenance.can_reset_to_default) {
                    options.inline_action_icon = ICON_MDI_RESTORE;
                    options.inline_action_enabled = true;
                    inline_tooltip = "Reset to Default (" +
                                     PropertyDataModel::FormatVariantPreview(provenance.default_value) + ")";
                    options.inline_action_tooltip = inline_tooltip.c_str();
                }
                break;
            case PropertyProvenance::ClassDefault:
                break;
        }
    }

    const bool grid_open = ImGuiUtilities::BeginPropertyGrid(
            property_data_model_->GetPropertyNameStr().c_str(),
            tooltip.c_str(),
            right_align_next_column_,
            options);

    if (grid_open) {
        if (inline_action_clicked) {
            if (inline_action_is_revert) {
                property_data_model_->RevertToSource();
            } else {
                property_data_model_->ResetToDefault();
            }
        }

        if (label_right_clicked && !provenance.is_runtime_node) {
            ImGui::OpenPopup("PropertyProvenanceMenu");
        }
        if (ImGui::BeginPopup("PropertyProvenanceMenu")) {
            ImGui::TextDisabled("%s", ProvenanceDisplayName(provenance.provenance));
            if (provenance.has_inherited_value) {
                ImGui::TextDisabled("Inherited: %s",
                                    PropertyDataModel::FormatVariantPreview(provenance.inherited_value).c_str());
            }
            if (provenance.has_default_value) {
                ImGui::TextDisabled("Default: %s",
                                    PropertyDataModel::FormatVariantPreview(provenance.default_value).c_str());
            }
            ImGui::Separator();

            if (provenance.is_scene_instance_property) {
                if (!provenance.can_revert_to_source) {
                    ImGui::BeginDisabled();
                }
                if (ImGui::MenuItem(ICON_MDI_UNDO_VARIANT " Revert to Source")) {
                    property_data_model_->RevertToSource();
                }
                if (!provenance.can_revert_to_source) {
                    ImGui::EndDisabled();
                }
            }

            if (!provenance.can_reset_to_default) {
                ImGui::BeginDisabled();
            }
            if (ImGui::MenuItem(ICON_MDI_RESTORE " Reset to Default")) {
                property_data_model_->ResetToDefault();
            }
            if (!provenance.can_reset_to_default) {
                ImGui::EndDisabled();
            }

            ImGui::EndPopup();
        }
    }

    disabled_open_ = grid_open && property_data_model_->IsPropertyReadOnly();
    if (disabled_open_) {
        ImGui::BeginDisabled();
    }
    return grid_open;
}

void EditorBuiltInProperty::End() {
    if (disabled_open_) {
        ImGui::EndDisabled();
        disabled_open_ = false;
    }
    ImGuiUtilities::EndPropertyGrid();
}

}
