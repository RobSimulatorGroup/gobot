/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "gobot/core/types.hpp"

namespace gobot::detail {

Variant UnwrapContainerItem(const Variant& item, const Type& expected_type);

std::vector<VariantMapView::const_iterator> SelectAssociativePageIterators(
        const VariantMapView& view,
        const Type& key_type,
        std::size_t offset,
        std::size_t limit);

bool ConvertVariantForTargetType(const Variant& input, const Type& target_type, Variant* out_value);

bool FloatingPointEquivalent(double lhs, double rhs, double tolerance);

bool VariantValuesEqual(const Variant& left, const Variant& right);

bool PropertyValuesEquivalent(const Variant& left, const Variant& right);

bool ExtractDynamicMathDimensions(const Variant& value, int* out_rows, int* out_cols);

bool ExtractVectorComponentDouble(const Variant& vec_val, int axis, double* out_component);

bool ExtractMatrixCellDouble(const Variant& value,
                             int row,
                             int col,
                             double* out_cell,
                             bool* out_is_int = nullptr,
                             bool* out_is_double = nullptr);

bool MergeVariantComponents(const Variant& target_current,
                            const Variant& edited_value,
                            std::uint32_t component_mask,
                            Variant* out_merged);

} // namespace gobot::detail
