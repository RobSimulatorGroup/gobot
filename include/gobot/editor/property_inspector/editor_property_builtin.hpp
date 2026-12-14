/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * This file is created by Qiqi Wu, 23-3-30
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "gobot/editor/property_inspector/editor_property.hpp"
#include "gobot/editor/imgui/imgui_utilities.hpp"
#include "gobot/error_macros.hpp"

namespace gobot {

class EditorBuiltInProperty : public EditorProperty {
    GOBCLASS(EditorBuiltInProperty, EditorProperty)
public:
    explicit EditorBuiltInProperty(TypeCategory type_category,
                                   std::unique_ptr<VariantDataModel> variant_data_model)
        : EditorProperty(type_category, std::move(variant_data_model)),
          property_data_model_(dynamic_cast<PropertyDataModel*>(data_model_.get()))
    {
        CRASH_COND_MSG(property_data_model_ == nullptr, "Input data_model must be PropertyDataModel");
    }


    bool Begin() override;

    void End() override;

    [[nodiscard]] PropertyDataModel* GetPropertyDataModel() const { return property_data_model_; }


protected:
    PropertyDataModel* property_data_model_{nullptr};
    bool disabled_open_{false};
};

}
