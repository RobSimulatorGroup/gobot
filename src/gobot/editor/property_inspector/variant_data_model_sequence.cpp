/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "gobot/editor/property_inspector/variant_data_model.hpp"
#include "variant_data_model_internal.hpp"

#include <algorithm>
#include <cstdint>
#include <utility>

#include <fmt/format.h>

#include "gobot/log.hpp"

namespace gobot {
namespace {

using detail::ConvertVariantForTargetType;
using detail::MergeVariantComponents;
using detail::PropertyValuesEquivalent;
using detail::UnwrapContainerItem;
using detail::VariantValuesEqual;

} // namespace

///////////////////////////////////////////////////////////////////////////////////

SequenceContainerDataModel::ScopedReadSnapshot::ScopedReadSnapshot(SequenceContainerDataModel* model)
    : model_(model) {
    if (model_ != nullptr) {
        model_->BeginReadSnapshot();
    }
}

SequenceContainerDataModel::ScopedReadSnapshot::~ScopedReadSnapshot() {
    if (model_ != nullptr) {
        model_->EndReadSnapshot();
    }
}

SequenceContainerDataModel::SequenceContainerDataModel(VariantCache& variant)
        : VariantDataModel(variant),
          property_model_(nullptr),
          has_direct_view_(true),
          sc_cache_(variant_cache_.variant.create_sequential_view())
{
    value_type_ = sc_cache_.value_type;
    is_dynamic_ = sc_cache_.variant_list_view.is_valid() && sc_cache_.variant_list_view.is_dynamic();
}

SequenceContainerDataModel::SequenceContainerDataModel(PropertyDataModel* property_model)
        : VariantDataModel(property_model->GetVariantCache()),
          property_model_(property_model),
          has_direct_view_(false),
          sc_cache_(VariantListView())
{
    const Variant snapshot = FetchContainerSnapshot();
    if (snapshot.is_valid() && snapshot.is_sequential_container()) {
        const auto view = snapshot.create_sequential_view();
        if (view.is_valid()) {
            value_type_ = view.get_value_type();
            is_dynamic_ = view.is_dynamic();
        }
    }
}

std::size_t SequenceContainerDataModel::GetBaselineTargetIndex() const {
    if (property_model_ != nullptr && property_model_->IsMultiTarget()) {
        return property_model_->GetEditableBaselineTargetIndex();
    }
    return 0;
}

Variant SequenceContainerDataModel::FetchContainerSnapshot() const {
    const std::size_t baseline = GetBaselineTargetIndex();
    if (read_snapshot_depth_ > 0) {
        EnsureReadSnapshot();
        if (baseline < read_snapshot_targets_.size()) {
            return read_snapshot_targets_[baseline];
        }
    }
    if (property_model_ != nullptr) {
        return property_model_->IsMultiTarget()
                ? property_model_->GetValueForTarget(baseline)
                : property_model_->GetValue();
    }
    return variant_cache_.variant;
}

void SequenceContainerDataModel::BeginReadSnapshot() {
    ++read_snapshot_depth_;
}

void SequenceContainerDataModel::EndReadSnapshot() {
    if (read_snapshot_depth_ == 0) {
        return;
    }
    --read_snapshot_depth_;
    if (read_snapshot_depth_ == 0) {
        InvalidateReadSnapshot();
    }
}

void SequenceContainerDataModel::InvalidateReadSnapshot() {
    read_snapshot_valid_ = false;
    read_snapshot_targets_.clear();
    read_snapshot_sizes_.clear();
}

void SequenceContainerDataModel::EnsureReadSnapshot() const {
    if (read_snapshot_depth_ == 0 || read_snapshot_valid_) {
        return;
    }
    read_snapshot_targets_.clear();
    read_snapshot_sizes_.clear();
    if (property_model_ != nullptr) {
        const std::size_t target_count = std::max<std::size_t>(1, property_model_->GetTargetCount());
        read_snapshot_targets_.reserve(target_count);
        read_snapshot_sizes_.reserve(target_count);
        for (std::size_t t = 0; t < target_count; ++t) {
            Variant snap = property_model_->IsMultiTarget()
                    ? property_model_->GetValueForTarget(t)
                    : property_model_->GetValue();
            std::size_t sz = 0;
            if (snap.is_valid() && snap.is_sequential_container()) {
                const auto view = snap.create_sequential_view();
                if (view.is_valid()) {
                    sz = view.get_size();
                }
            }
            read_snapshot_targets_.push_back(std::move(snap));
            read_snapshot_sizes_.push_back(sz);
        }
    } else {
        Variant snap = variant_cache_.variant;
        std::size_t sz = 0;
        if (snap.is_valid() && snap.is_sequential_container()) {
            const auto view = snap.create_sequential_view();
            if (view.is_valid()) {
                sz = view.get_size();
            }
        }
        read_snapshot_targets_.push_back(std::move(snap));
        read_snapshot_sizes_.push_back(sz);
    }
    read_snapshot_valid_ = true;
}

const Variant* SequenceContainerDataModel::GetReadSnapshotForTarget(std::size_t target_index) const {
    if (read_snapshot_depth_ == 0) {
        return nullptr;
    }
    EnsureReadSnapshot();
    if (target_index >= read_snapshot_targets_.size()) {
        return nullptr;
    }
    return &read_snapshot_targets_[target_index];
}

std::size_t SequenceContainerDataModel::GetReadSnapshotSizeForTarget(std::size_t target_index) const {
    if (read_snapshot_depth_ == 0) {
        return 0;
    }
    EnsureReadSnapshot();
    if (target_index >= read_snapshot_sizes_.size()) {
        return 0;
    }
    return read_snapshot_sizes_[target_index];
}

const Type& SequenceContainerDataModel::GetValueType() const {
    return value_type_;
}

bool SequenceContainerDataModel::IsReadOnly() const {
    if (property_model_ != nullptr) {
        return property_model_->IsPropertyReadOnly();
    }
    return true;
}

bool SequenceContainerDataModel::IsDynamic() const {
    return is_dynamic_;
}

bool SequenceContainerDataModel::CanResize() const {
    if (IsReadOnly() || !is_dynamic_ || property_model_ == nullptr) {
        return false;
    }
    const auto& info = property_model_->GetPropertyInfo().container_info;
    return info.resizable && !info.fixed_size.has_value();
}

bool SequenceContainerDataModel::CanAddElement() const {
    if (!CanResize()) {
        return false;
    }
    const auto& info = property_model_->GetPropertyInfo().container_info;
    if (property_model_->IsMultiTarget()) {
        std::size_t writable = 0;
        for (std::size_t t = 0; t < property_model_->GetTargetCount(); ++t) {
            if (property_model_->IsTargetReadOnly(t)) {
                continue;
            }
            ++writable;
            if (const Variant* cached = GetReadSnapshotForTarget(t); cached != nullptr) {
                if (!cached->is_valid() || !cached->is_sequential_container()) {
                    return false;
                }
                const std::size_t sz = GetReadSnapshotSizeForTarget(t);
                if (info.max_size.has_value() && sz >= *info.max_size) {
                    return false;
                }
                continue;
            }
            const Variant snap = property_model_->GetValueForTarget(t);
            if (!snap.is_valid() || !snap.is_sequential_container()) {
                return false;
            }
            const auto view = snap.create_sequential_view();
            if (!view.is_valid() || (info.max_size.has_value() && view.get_size() >= *info.max_size)) {
                return false;
            }
        }
        return writable > 0;
    }
    if (info.max_size.has_value() && GetSize() >= *info.max_size) {
        return false;
    }
    return true;
}

bool SequenceContainerDataModel::CanRemoveElement() const {
    if (!CanResize()) {
        return false;
    }
    const auto& info = property_model_->GetPropertyInfo().container_info;
    if (property_model_->IsMultiTarget()) {
        std::size_t writable = 0;
        for (std::size_t t = 0; t < property_model_->GetTargetCount(); ++t) {
            if (property_model_->IsTargetReadOnly(t)) {
                continue;
            }
            ++writable;
            if (const Variant* cached = GetReadSnapshotForTarget(t); cached != nullptr) {
                if (!cached->is_valid() || !cached->is_sequential_container()) {
                    return false;
                }
                const std::size_t sz = GetReadSnapshotSizeForTarget(t);
                if (sz == 0 || (info.min_size.has_value() && sz <= *info.min_size)) {
                    return false;
                }
                continue;
            }
            const Variant snap = property_model_->GetValueForTarget(t);
            if (!snap.is_valid() || !snap.is_sequential_container()) {
                return false;
            }
            const auto view = snap.create_sequential_view();
            if (!view.is_valid() || view.get_size() == 0 ||
                (info.min_size.has_value() && view.get_size() <= *info.min_size)) {
                return false;
            }
        }
        return writable > 0;
    }
    const std::size_t size = GetSize();
    if (size == 0) {
        return false;
    }
    if (info.min_size.has_value() && size <= *info.min_size) {
        return false;
    }
    return true;
}

bool SequenceContainerDataModel::CanReorderElements() const {
    if (IsReadOnly() || property_model_ == nullptr) {
        return false;
    }
    const auto& info = property_model_->GetPropertyInfo().container_info;
    if (!info.resizable || info.fixed_size.has_value()) {
        return false;
    }
    if (property_model_->IsMultiTarget()) {
        std::size_t writable = 0;
        for (std::size_t t = 0; t < property_model_->GetTargetCount(); ++t) {
            if (property_model_->IsTargetReadOnly(t)) {
                continue;
            }
            ++writable;
            if (const Variant* cached = GetReadSnapshotForTarget(t); cached != nullptr) {
                if (!cached->is_valid() || !cached->is_sequential_container() ||
                    GetReadSnapshotSizeForTarget(t) <= 1) {
                    return false;
                }
                continue;
            }
            const Variant snap = property_model_->GetValueForTarget(t);
            if (!snap.is_valid() || !snap.is_sequential_container()) {
                return false;
            }
            const auto view = snap.create_sequential_view();
            if (!view.is_valid() || view.get_size() <= 1) {
                return false;
            }
        }
        return writable > 0;
    }
    return GetSize() > 1;
}

bool SequenceContainerDataModel::CanClear() const {
    if (!CanResize()) {
        return false;
    }
    const auto& info = property_model_->GetPropertyInfo().container_info;
    if (info.min_size.has_value() && *info.min_size > 0) {
        return false;
    }
    if (property_model_->IsMultiTarget()) {
        for (std::size_t t = 0; t < property_model_->GetTargetCount(); ++t) {
            if (property_model_->IsTargetReadOnly(t)) {
                continue;
            }
            if (const Variant* cached = GetReadSnapshotForTarget(t); cached != nullptr) {
                if (cached->is_valid() && cached->is_sequential_container() &&
                    GetReadSnapshotSizeForTarget(t) > 0) {
                    return true;
                }
                continue;
            }
            const Variant snap = property_model_->GetValueForTarget(t);
            if (snap.is_valid() && snap.is_sequential_container() &&
                snap.create_sequential_view().get_size() > 0) {
                return true;
            }
        }
        return false;
    }
    return GetSize() > 0;
}

bool SequenceContainerDataModel::CanSetElement(std::size_t index) const {
    if (property_model_ == nullptr || IsReadOnly()) {
        return false;
    }
    if (!property_model_->IsMultiTarget()) {
        return index < GetSize();
    }
    std::size_t writable = 0;
    for (std::size_t t = 0; t < property_model_->GetTargetCount(); ++t) {
        if (property_model_->IsTargetReadOnly(t)) {
            continue;
        }
        ++writable;
        if (const Variant* cached = GetReadSnapshotForTarget(t); cached != nullptr) {
            if (!cached->is_valid() || !cached->is_sequential_container() ||
                index >= GetReadSnapshotSizeForTarget(t)) {
                return false;
            }
            continue;
        }
        const Variant snap = property_model_->GetValueForTarget(t);
        if (!snap.is_valid() || !snap.is_sequential_container()) {
            return false;
        }
        const auto view = snap.create_sequential_view();
        if (!view.is_valid() || index >= view.get_size()) {
            return false;
        }
    }
    return writable > 0;
}

bool SequenceContainerDataModel::CanRemoveElementAt(std::size_t index) const {
    return CanRemoveElement() && CanSetElement(index);
}

bool SequenceContainerDataModel::CanMoveElement(std::size_t from_index, std::size_t to_index) const {
    return from_index != to_index &&
           CanReorderElements() &&
           CanSetElement(from_index) &&
           CanSetElement(to_index);
}

bool SequenceContainerDataModel::HasMixedSizes() const {
    if (property_model_ == nullptr || !property_model_->IsMultiTarget()) {
        return false;
    }
    const std::size_t baseline = GetBaselineTargetIndex();
    const std::size_t baseline_size = GetSize();
    for (std::size_t t = 0; t < property_model_->GetTargetCount(); ++t) {
        if (t == baseline) {
            continue;
        }
        if (GetReadSnapshotForTarget(t) != nullptr) {
            if (GetReadSnapshotSizeForTarget(t) != baseline_size) {
                return true;
            }
            continue;
        }
        const Variant snap = property_model_->GetValueForTarget(t);
        const std::size_t sz = (snap.is_valid() && snap.is_sequential_container())
                ? snap.create_sequential_view().get_size()
                : 0;
        if (sz != baseline_size) {
            return true;
        }
    }
    return false;
}

bool SequenceContainerDataModel::HasMixedElement(std::size_t index) const {
    if (property_model_ == nullptr || !property_model_->IsMultiTarget()) {
        return false;
    }
    const std::size_t baseline = GetBaselineTargetIndex();
    const Variant baseline_elem = GetValue(index);
    if (!baseline_elem.is_valid()) {
        return true;
    }
    for (std::size_t t = 0; t < property_model_->GetTargetCount(); ++t) {
        if (t == baseline) {
            continue;
        }
        if (const Variant* cached = GetReadSnapshotForTarget(t); cached != nullptr) {
            if (!cached->is_valid() || !cached->is_sequential_container()) {
                return true;
            }
            const auto view = cached->create_sequential_view();
            if (!view.is_valid() || index >= view.get_size()) {
                return true;
            }
            const Variant elem = UnwrapContainerItem(view.get_value(index), value_type_);
            if (!PropertyValuesEquivalent(baseline_elem, elem)) {
                return true;
            }
            continue;
        }
        const Variant snap = property_model_->GetValueForTarget(t);
        if (!snap.is_valid() || !snap.is_sequential_container()) {
            return true;
        }
        const auto view = snap.create_sequential_view();
        if (!view.is_valid() || index >= view.get_size()) {
            return true;
        }
        const Variant elem = UnwrapContainerItem(view.get_value(index), value_type_);
        if (!PropertyValuesEquivalent(baseline_elem, elem)) {
            return true;
        }
    }
    return false;
}

std::size_t SequenceContainerDataModel::GetSize() const {
    if (has_direct_view_) {
        return sc_cache_.variant_list_view.get_size();
    }
    const std::size_t baseline = GetBaselineTargetIndex();
    if (read_snapshot_depth_ > 0) {
        return GetReadSnapshotSizeForTarget(baseline);
    }
    const Variant snapshot = FetchContainerSnapshot();
    if (!snapshot.is_valid() || !snapshot.is_sequential_container()) {
        return 0;
    }
    const auto view = snapshot.create_sequential_view();
    return view.is_valid() ? view.get_size() : 0;
}

std::string SequenceContainerDataModel::GetElementLabel(std::size_t index) const {
    if (property_model_ != nullptr) {
        const auto& labels = property_model_->GetPropertyInfo().container_info.element_labels;
        if (index < labels.size() && !labels[index].empty()) {
            return labels[index];
        }
    }
    return fmt::format("[{}]", index);
}

Variant SequenceContainerDataModel::GetValue(std::size_t index) const {
    if (has_direct_view_) {
        if (index >= sc_cache_.variant_list_view.get_size()) {
            return {};
        }
        return UnwrapContainerItem(sc_cache_.variant_list_view.get_value(index), value_type_);
    }
    const std::size_t baseline = GetBaselineTargetIndex();
    if (const Variant* cached = GetReadSnapshotForTarget(baseline); cached != nullptr) {
        if (!cached->is_valid() || !cached->is_sequential_container()) {
            return {};
        }
        const auto view = cached->create_sequential_view();
        if (!view.is_valid() || index >= view.get_size()) {
            return {};
        }
        return UnwrapContainerItem(view.get_value(index), value_type_);
    }
    const Variant snapshot = FetchContainerSnapshot();
    if (!snapshot.is_valid() || !snapshot.is_sequential_container()) {
        return {};
    }
    const auto view = snapshot.create_sequential_view();
    if (!view.is_valid() || index >= view.get_size()) {
        return {};
    }
    return UnwrapContainerItem(view.get_value(index), value_type_);
}

bool SequenceContainerDataModel::SetElementValue(std::size_t index,
                                                 Variant value,
                                                 bool allow_merge,
                                                 std::uint64_t merge_group_id) {
    return SetElementComponents(index, std::move(value), 0, allow_merge, merge_group_id);
}

bool SequenceContainerDataModel::SetElementComponents(std::size_t index,
                                                      Variant value,
                                                      std::uint32_t component_mask,
                                                      bool allow_merge,
                                                      std::uint64_t merge_group_id) {
    if (!CanSetElement(index)) {
        return false;
    }
    Variant converted;
    if (!ConvertVariantForTargetType(value, value_type_, &converted)) {
        return false;
    }

    auto apply_to_container = [&](Variant& working_copy) -> bool {
        if (!working_copy.is_valid() || !working_copy.is_sequential_container()) {
            return false;
        }
        auto view = working_copy.create_sequential_view();
        if (!view.is_valid() || index >= view.get_size()) {
            return false;
        }
        Variant next_elem = converted;
        if (component_mask != 0) {
            const Variant current_elem = UnwrapContainerItem(view.get_value(index), value_type_);
            if (!MergeVariantComponents(current_elem, converted, component_mask, &next_elem)) {
                return false;
            }
        }
        return view.set_value(index, next_elem);
    };

    bool ok = false;
    if (property_model_->IsMultiTarget()) {
        ok = property_model_->ApplyPerTargetValues(
                [&](std::size_t target_index, Variant* out_container) -> PropertyTargetApplyDecision {
                    Variant working_copy = property_model_->GetValueForTarget(target_index);
                    if (!apply_to_container(working_copy)) {
                        return PropertyTargetApplyDecision::Abort;
                    }
                    *out_container = std::move(working_copy);
                    return PropertyTargetApplyDecision::Write;
                },
                fmt::format("Set {}[{}] ({} nodes)",
                            property_model_->GetPropertyName(),
                            index,
                            property_model_->GetTargetCount()),
                allow_merge,
                merge_group_id);
    } else {
        Variant working_copy = FetchContainerSnapshot();
        if (apply_to_container(working_copy)) {
            ok = property_model_->SetValue(std::move(working_copy), allow_merge, merge_group_id);
        }
    }
    InvalidateReadSnapshot();
    return ok;
}

bool SequenceContainerDataModel::AppendDefaultElement() {
    if (!CanAddElement()) {
        return false;
    }
    Variant default_elem = PropertyDataModel::CreateDefaultVariantForType(value_type_);
    if (!default_elem.is_valid()) {
        return false;
    }
    if (property_model_->IsMultiTarget()) {
        const auto& info = property_model_->GetPropertyInfo().container_info;
        const bool ok = property_model_->ApplyPerTargetValues(
                [&](std::size_t target_index, Variant* out_container) -> PropertyTargetApplyDecision {
                    Variant working_copy = property_model_->GetValueForTarget(target_index);
                    if (!working_copy.is_valid() || !working_copy.is_sequential_container()) {
                        return PropertyTargetApplyDecision::Abort;
                    }
                    auto view = working_copy.create_sequential_view();
                    if (!view.is_valid() ||
                        (info.max_size.has_value() && view.get_size() >= *info.max_size)) {
                        return PropertyTargetApplyDecision::Abort;
                    }
                    if (view.insert(view.end(), default_elem) == view.end()) {
                        return PropertyTargetApplyDecision::Abort;
                    }
                    *out_container = std::move(working_copy);
                    return PropertyTargetApplyDecision::Write;
                },
                fmt::format("Append {} ({} nodes)",
                            property_model_->GetPropertyName(),
                            property_model_->GetTargetCount()),
                false,
                0);
        InvalidateReadSnapshot();
        return ok;
    }
    return InsertElement(GetSize(), std::move(default_elem));
}

bool SequenceContainerDataModel::InsertElement(std::size_t index, Variant value) {
    if (!CanAddElement()) {
        return false;
    }
    Variant converted;
    if (!ConvertVariantForTargetType(value, value_type_, &converted)) {
        return false;
    }

    if (property_model_->IsMultiTarget()) {
        const auto& info = property_model_->GetPropertyInfo().container_info;
        const bool ok = property_model_->ApplyPerTargetValues(
                [&](std::size_t target_index, Variant* out_container) -> PropertyTargetApplyDecision {
                    Variant working_copy = property_model_->GetValueForTarget(target_index);
                    if (!working_copy.is_valid() || !working_copy.is_sequential_container()) {
                        return PropertyTargetApplyDecision::Abort;
                    }
                    auto view = working_copy.create_sequential_view();
                    if (!view.is_valid() ||
                        index > view.get_size() ||
                        (info.max_size.has_value() && view.get_size() >= *info.max_size)) {
                        return PropertyTargetApplyDecision::Abort;
                    }
                    auto it = view.begin();
                    for (std::size_t i = 0; i < index; ++i) {
                        ++it;
                    }
                    if (view.insert(it, converted) == view.end()) {
                        return PropertyTargetApplyDecision::Abort;
                    }
                    *out_container = std::move(working_copy);
                    return PropertyTargetApplyDecision::Write;
                },
                fmt::format("Insert {}[{}] ({} nodes)",
                            property_model_->GetPropertyName(),
                            index,
                            property_model_->GetTargetCount()),
                false,
                0);
        InvalidateReadSnapshot();
        return ok;
    }

    Variant working_copy = FetchContainerSnapshot();
    if (!working_copy.is_valid() || !working_copy.is_sequential_container()) {
        return false;
    }
    auto view = working_copy.create_sequential_view();
    if (!view.is_valid() || index > view.get_size()) {
        return false;
    }
    auto it = view.begin();
    for (std::size_t i = 0; i < index; ++i) {
        ++it;
    }
    if (view.insert(it, converted) == view.end()) {
        return false;
    }
    const bool ok = property_model_->SetValue(std::move(working_copy), false);
    InvalidateReadSnapshot();
    return ok;
}

bool SequenceContainerDataModel::RemoveElement(std::size_t index) {
    if (!CanRemoveElement()) {
        return false;
    }
    if (property_model_->IsMultiTarget()) {
        const auto& info = property_model_->GetPropertyInfo().container_info;
        const bool ok = property_model_->ApplyPerTargetValues(
                [&](std::size_t target_index, Variant* out_container) -> PropertyTargetApplyDecision {
                    Variant working_copy = property_model_->GetValueForTarget(target_index);
                    if (!working_copy.is_valid() || !working_copy.is_sequential_container()) {
                        return PropertyTargetApplyDecision::Abort;
                    }
                    auto view = working_copy.create_sequential_view();
                    if (!view.is_valid() ||
                        index >= view.get_size() ||
                        (info.min_size.has_value() && view.get_size() <= *info.min_size)) {
                        return PropertyTargetApplyDecision::Abort;
                    }
                    auto it = view.begin();
                    for (std::size_t i = 0; i < index; ++i) {
                        ++it;
                    }
                    view.erase(it);
                    *out_container = std::move(working_copy);
                    return PropertyTargetApplyDecision::Write;
                },
                fmt::format("Remove {}[{}] ({} nodes)",
                            property_model_->GetPropertyName(),
                            index,
                            property_model_->GetTargetCount()),
                false,
                0);
        InvalidateReadSnapshot();
        return ok;
    }

    Variant working_copy = FetchContainerSnapshot();
    if (!working_copy.is_valid() || !working_copy.is_sequential_container()) {
        return false;
    }
    auto view = working_copy.create_sequential_view();
    if (!view.is_valid() || index >= view.get_size()) {
        return false;
    }
    auto it = view.begin();
    for (std::size_t i = 0; i < index; ++i) {
        ++it;
    }
    view.erase(it);
    const bool ok = property_model_->SetValue(std::move(working_copy), false);
    InvalidateReadSnapshot();
    return ok;
}

bool SequenceContainerDataModel::MoveElement(std::size_t from_index, std::size_t to_index) {
    if (!CanReorderElements() || from_index == to_index) {
        return false;
    }
    auto apply_move = [&](Variant& working_copy) -> bool {
        if (!working_copy.is_valid() || !working_copy.is_sequential_container()) {
            return false;
        }
        auto view = working_copy.create_sequential_view();
        if (!view.is_valid() || from_index >= view.get_size() || to_index >= view.get_size()) {
            return false;
        }
        Variant moved_value = UnwrapContainerItem(view.get_value(from_index), value_type_);
        if (!moved_value.is_valid()) {
            return false;
        }
        if (from_index < to_index) {
            for (std::size_t i = from_index; i < to_index; ++i) {
                Variant next_val = UnwrapContainerItem(view.get_value(i + 1), value_type_);
                if (!view.set_value(i, next_val)) {
                    return false;
                }
            }
        } else {
            for (std::size_t i = from_index; i > to_index; --i) {
                Variant prev_val = UnwrapContainerItem(view.get_value(i - 1), value_type_);
                if (!view.set_value(i, prev_val)) {
                    return false;
                }
            }
        }
        return view.set_value(to_index, moved_value);
    };

    if (property_model_->IsMultiTarget()) {
        const bool ok = property_model_->ApplyPerTargetValues(
                [&](std::size_t target_index, Variant* out_container) -> PropertyTargetApplyDecision {
                    Variant working_copy = property_model_->GetValueForTarget(target_index);
                    if (!apply_move(working_copy)) {
                        return PropertyTargetApplyDecision::Abort;
                    }
                    *out_container = std::move(working_copy);
                    return PropertyTargetApplyDecision::Write;
                },
                fmt::format("Reorder {} ({} nodes)",
                            property_model_->GetPropertyName(),
                            property_model_->GetTargetCount()),
                false,
                0);
        InvalidateReadSnapshot();
        return ok;
    }

    Variant working_copy = FetchContainerSnapshot();
    if (!apply_move(working_copy)) {
        return false;
    }
    const bool ok = property_model_->SetValue(std::move(working_copy), false);
    InvalidateReadSnapshot();
    return ok;
}

bool SequenceContainerDataModel::Resize(std::size_t new_size) {
    if (!CanResize()) {
        return false;
    }
    const auto& info = property_model_->GetPropertyInfo().container_info;
    if (info.min_size.has_value() && new_size < *info.min_size) {
        return false;
    }
    if (info.max_size.has_value() && new_size > *info.max_size) {
        return false;
    }
    if (property_model_->IsMultiTarget()) {
        const bool ok = property_model_->ApplyPerTargetValues(
                [&](std::size_t target_index, Variant* out_container) -> PropertyTargetApplyDecision {
                    Variant working_copy = property_model_->GetValueForTarget(target_index);
                    if (!working_copy.is_valid() || !working_copy.is_sequential_container()) {
                        return PropertyTargetApplyDecision::Abort;
                    }
                    auto view = working_copy.create_sequential_view();
                    if (!view.is_valid() || !view.set_size(new_size)) {
                        return PropertyTargetApplyDecision::Abort;
                    }
                    *out_container = std::move(working_copy);
                    return PropertyTargetApplyDecision::Write;
                },
                fmt::format("Resize {} ({} nodes)",
                            property_model_->GetPropertyName(),
                            property_model_->GetTargetCount()),
                false,
                0);
        InvalidateReadSnapshot();
        return ok;
    }

    Variant working_copy = FetchContainerSnapshot();
    if (!working_copy.is_valid() || !working_copy.is_sequential_container()) {
        return false;
    }
    auto view = working_copy.create_sequential_view();
    if (!view.is_valid() || !view.set_size(new_size)) {
        return false;
    }
    const bool ok = property_model_->SetValue(std::move(working_copy), false);
    InvalidateReadSnapshot();
    return ok;
}

bool SequenceContainerDataModel::Clear() {
    if (!CanClear()) {
        return false;
    }
    if (property_model_->IsMultiTarget()) {
        const bool ok = property_model_->ApplyPerTargetValues(
                [&](std::size_t target_index, Variant* out_container) -> PropertyTargetApplyDecision {
                    Variant working_copy = property_model_->GetValueForTarget(target_index);
                    if (!working_copy.is_valid() || !working_copy.is_sequential_container()) {
                        return PropertyTargetApplyDecision::Abort;
                    }
                    auto view = working_copy.create_sequential_view();
                    if (!view.is_valid()) {
                        return PropertyTargetApplyDecision::Abort;
                    }
                    view.clear();
                    *out_container = std::move(working_copy);
                    return PropertyTargetApplyDecision::Write;
                },
                fmt::format("Clear {} ({} nodes)",
                            property_model_->GetPropertyName(),
                            property_model_->GetTargetCount()),
                false,
                0);
        InvalidateReadSnapshot();
        return ok;
    }

    Variant working_copy = FetchContainerSnapshot();
    if (!working_copy.is_valid() || !working_copy.is_sequential_container()) {
        return false;
    }
    auto view = working_copy.create_sequential_view();
    if (!view.is_valid()) {
        return false;
    }
    view.clear();
    const bool ok = property_model_->SetValue(std::move(working_copy), false);
    InvalidateReadSnapshot();
    return ok;
}

void SequenceContainerDataModel::SetValue(std::size_t index, Argument argument) {
    if (property_model_ == nullptr) {
        LOG_ERROR("Sequence property editing requires a PropertyDataModel binding.");
        return;
    }
    Variant arg_val = argument.get_value<Variant>();
    if (!arg_val.is_valid()) {
        LOG_ERROR("Sequence property SetValue called with unsupported Argument wrapper; use SetElementValue.");
        return;
    }
    SetElementValue(index, std::move(arg_val), false);
}

} // namespace gobot
