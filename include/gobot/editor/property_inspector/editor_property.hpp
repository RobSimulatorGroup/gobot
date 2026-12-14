/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * This file is created by Qiqi Wu, 23-3-28
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <string>

#include "gobot/scene/imgui_node.hpp"
#include "gobot/core/types.hpp"
#include "gobot/editor/property_inspector/variant_data_model.hpp"
#include "gobot/type_categroy.hpp"

namespace gobot {

#define GetPtrImGuiID() fmt::format("##{}", fmt::ptr(this)).c_str()


class EditorProperty : public ImGuiNode {
public:
    explicit EditorProperty(TypeCategory type_category,
                            std::unique_ptr<VariantDataModel> variant_data_model,
                            bool right_align_next_column = true)
      : type_category_(type_category),
        data_model_(std::move(variant_data_model)),
        right_align_next_column_(right_align_next_column)
    {
    }

    void SetRightAlignNextColumn(bool right_align_next_column)  {
        right_align_next_column_ = right_align_next_column;
    }

    [[nodiscard]] std::string GetImGuiID(const char* suffix = nullptr) const;

    [[nodiscard]] std::string GetPropertyName() const;

    [[nodiscard]] std::string GetPropertyDisplayName() const;

    [[nodiscard]] std::string GetPropertyGroupName() const;

    [[nodiscard]] bool IsConditionallyVisible() const;

    [[nodiscard]] bool IsEffectivelyVisible() const;

    void SetFilteredVisible(bool visible) { filtered_visible_ = visible; }

    [[nodiscard]] bool IsFilteredVisible() const { return filtered_visible_; }

    bool Begin() override;

protected:
    TypeCategory type_category_;
    std::unique_ptr<VariantDataModel> data_model_{nullptr};
    bool right_align_next_column_;
    bool filtered_visible_{true};
};

}
