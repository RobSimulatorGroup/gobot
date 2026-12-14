/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

#include "gobot/editor/property_inspector/editor_property_builtin.hpp"
#include "gobot/editor/property_inspector/variant_data_model.hpp"

namespace gobot {

class GOBOT_EXPORT EditorPropertySequenceContainer : public EditorBuiltInProperty {
    GOBCLASS(EditorPropertySequenceContainer, EditorBuiltInProperty)
public:
    EditorPropertySequenceContainer(TypeCategory type_category,
                                    std::unique_ptr<VariantDataModel> variant_data_model);

    void OnImGuiContent() override;

    [[nodiscard]] SequenceContainerDataModel& GetContainerModel() { return container_model_; }

    [[nodiscard]] const SequenceContainerDataModel& GetContainerModel() const { return container_model_; }

    [[nodiscard]] std::size_t GetCurrentPageIndex() const { return page_index_; }

    static constexpr std::size_t kPageSize = 32;

private:
    SequenceContainerDataModel container_model_;
    std::size_t page_index_{0};
    std::uint64_t active_gesture_id_{0};
    std::size_t active_gesture_index_{static_cast<std::size_t>(-1)};
    std::uint32_t active_gesture_component_mask_{0};
    std::string status_error_;
};

class GOBOT_EXPORT EditorPropertyAssociativeContainer : public EditorBuiltInProperty {
    GOBCLASS(EditorPropertyAssociativeContainer, EditorBuiltInProperty)
public:
    EditorPropertyAssociativeContainer(TypeCategory type_category,
                                       std::unique_ptr<VariantDataModel> variant_data_model);

    void OnImGuiContent() override;

    [[nodiscard]] AssociativeContainerDataModel& GetContainerModel() { return container_model_; }

    [[nodiscard]] const AssociativeContainerDataModel& GetContainerModel() const { return container_model_; }

    [[nodiscard]] std::size_t GetCurrentPageIndex() const { return page_index_; }

    static constexpr std::size_t kPageSize = 32;

private:
    AssociativeContainerDataModel container_model_;
    std::size_t page_index_{0};
    std::uint64_t active_gesture_id_{0};
    Variant active_gesture_key_;
    std::uint32_t active_gesture_component_mask_{0};
    std::string pending_key_text_;
    std::string pending_key_int_text_{"0"};
    int pending_key_enum_{0};
    std::string status_error_;
};

} // namespace gobot
