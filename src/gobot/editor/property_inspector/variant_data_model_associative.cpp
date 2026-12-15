/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "gobot/editor/property_inspector/variant_data_model.hpp"
#include "variant_data_model_internal.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <string_view>
#include <type_traits>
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

bool IsNaturallyOrderedAssociativeContainer(const Type& container_type, const Type& key_type) {
    if (!container_type.is_valid() || !key_type.is_valid()) {
        return false;
    }
    const bool key_naturally_ordered =
            (key_type == Type::get<std::string>()) ||
            (key_type.is_arithmetic() && key_type != Type::get<bool>());
    if (!key_naturally_ordered) {
        return false;
    }
    const std::string_view type_name = container_type.get_name().data();
    const std::size_t lt = type_name.find('<');
    if (lt == std::string_view::npos) {
        return false;
    }
    if (type_name.find("greater<") != std::string_view::npos) {
        return false;
    }
    std::string_view prefix = type_name.substr(0, lt);
    if (prefix.starts_with("class ")) {
        prefix.remove_prefix(6);
    } else if (prefix.starts_with("struct ")) {
        prefix.remove_prefix(7);
    }
    return prefix == "std::map" ||
           prefix == "std::set" ||
           prefix == "std::multimap" ||
           prefix == "std::multiset" ||
           prefix == "std::__1::map" ||
           prefix == "std::__1::set" ||
           prefix == "std::__1::multimap" ||
           prefix == "std::__1::multiset";
}

const std::string* TryGetWrappedStringPtr(const Variant& wrapped_key) {
    if (!wrapped_key.is_valid()) {
        return nullptr;
    }
    const Type t = wrapped_key.get_type();
    if (!t.is_wrapper() || t.get_wrapped_type().get_raw_type() != Type::get<std::string>()) {
        return nullptr;
    }
    return &wrapped_key.get_wrapped_value<std::string>();
}

bool IsSignedIntegerType(const Type& type) {
    if (type == Type::get<signed char>() ||
        type == Type::get<short>() ||
        type == Type::get<int>() ||
        type == Type::get<long>() ||
        type == Type::get<long long>()) {
        return true;
    }
    if constexpr (std::is_signed_v<char>) {
        if (type == Type::get<char>()) {
            return true;
        }
    }
    if constexpr (std::is_signed_v<wchar_t>) {
        if (type == Type::get<wchar_t>()) {
            return true;
        }
    }
    return false;
}

bool IsUnsignedIntegerType(const Type& type) {
    if (type == Type::get<unsigned char>() ||
        type == Type::get<unsigned short>() ||
        type == Type::get<unsigned int>() ||
        type == Type::get<unsigned long>() ||
        type == Type::get<unsigned long long>() ||
        type == Type::get<char16_t>() ||
        type == Type::get<char32_t>()) {
        return true;
    }
#if defined(__cpp_char8_t)
    if (type == Type::get<char8_t>()) {
        return true;
    }
#endif
    if constexpr (std::is_unsigned_v<char>) {
        if (type == Type::get<char>()) {
            return true;
        }
    }
    if constexpr (std::is_unsigned_v<wchar_t>) {
        if (type == Type::get<wchar_t>()) {
            return true;
        }
    }
    return false;
}

template <typename TargetT, typename SourceT>
bool TryReadWrappedExact(const Variant& wrapped_key, TargetT* out_value) {
    const Type t = wrapped_key.get_type();
    if (t.is_wrapper()) {
        if (t.get_wrapped_type().get_raw_type() == Type::get<SourceT>()) {
            *out_value = static_cast<TargetT>(wrapped_key.get_wrapped_value<SourceT>());
            return true;
        }
        return false;
    }
    if (t == Type::get<SourceT>()) {
        *out_value = static_cast<TargetT>(wrapped_key.get_value<SourceT>());
        return true;
    }
    return false;
}

bool TryExtractSignedInt64Key(const Variant& wrapped_key,
                              const Type& key_type,
                              std::int64_t* out_value) {
    if (!wrapped_key.is_valid() || out_value == nullptr) {
        return false;
    }
    if (key_type == Type::get<int>()) {
        return TryReadWrappedExact<std::int64_t, int>(wrapped_key, out_value);
    }
    if (key_type == Type::get<long>()) {
        return TryReadWrappedExact<std::int64_t, long>(wrapped_key, out_value);
    }
    if (key_type == Type::get<long long>()) {
        return TryReadWrappedExact<std::int64_t, long long>(wrapped_key, out_value);
    }
    if (key_type == Type::get<short>()) {
        return TryReadWrappedExact<std::int64_t, short>(wrapped_key, out_value);
    }
    if (key_type == Type::get<signed char>()) {
        return TryReadWrappedExact<std::int64_t, signed char>(wrapped_key, out_value);
    }
    if constexpr (std::is_signed_v<char>) {
        if (key_type == Type::get<char>()) {
            return TryReadWrappedExact<std::int64_t, char>(wrapped_key, out_value);
        }
    }
    if constexpr (std::is_signed_v<wchar_t>) {
        if (key_type == Type::get<wchar_t>()) {
            return TryReadWrappedExact<std::int64_t, wchar_t>(wrapped_key, out_value);
        }
    }
    return false;
}

bool TryExtractUnsignedInt64Key(const Variant& wrapped_key,
                                const Type& key_type,
                                std::uint64_t* out_value) {
    if (!wrapped_key.is_valid() || out_value == nullptr) {
        return false;
    }
    if (key_type == Type::get<unsigned int>()) {
        return TryReadWrappedExact<std::uint64_t, unsigned int>(wrapped_key, out_value);
    }
    if (key_type == Type::get<unsigned long>()) {
        return TryReadWrappedExact<std::uint64_t, unsigned long>(wrapped_key, out_value);
    }
    if (key_type == Type::get<unsigned long long>()) {
        return TryReadWrappedExact<std::uint64_t, unsigned long long>(wrapped_key, out_value);
    }
    if (key_type == Type::get<unsigned short>()) {
        return TryReadWrappedExact<std::uint64_t, unsigned short>(wrapped_key, out_value);
    }
    if (key_type == Type::get<unsigned char>()) {
        return TryReadWrappedExact<std::uint64_t, unsigned char>(wrapped_key, out_value);
    }
    if (key_type == Type::get<char16_t>()) {
        return TryReadWrappedExact<std::uint64_t, char16_t>(wrapped_key, out_value);
    }
    if (key_type == Type::get<char32_t>()) {
        return TryReadWrappedExact<std::uint64_t, char32_t>(wrapped_key, out_value);
    }
#if defined(__cpp_char8_t)
    if (key_type == Type::get<char8_t>()) {
        return TryReadWrappedExact<std::uint64_t, char8_t>(wrapped_key, out_value);
    }
#endif
    if constexpr (std::is_unsigned_v<char>) {
        if (key_type == Type::get<char>()) {
            return TryReadWrappedExact<std::uint64_t, char>(wrapped_key, out_value);
        }
    }
    if constexpr (std::is_unsigned_v<wchar_t>) {
        if (key_type == Type::get<wchar_t>()) {
            return TryReadWrappedExact<std::uint64_t, wchar_t>(wrapped_key, out_value);
        }
    }
    return false;
}

bool TryExtractDoubleKey(const Variant& wrapped_key,
                         const Type& key_type,
                         double* out_value) {
    if (!wrapped_key.is_valid() || out_value == nullptr) {
        return false;
    }
    if (key_type == Type::get<double>()) {
        return TryReadWrappedExact<double, double>(wrapped_key, out_value);
    }
    if (key_type == Type::get<float>()) {
        return TryReadWrappedExact<double, float>(wrapped_key, out_value);
    }
    return false;
}

bool TryExtractLongDoubleKey(const Variant& wrapped_key,
                             const Type& key_type,
                             long double* out_value) {
    if (!wrapped_key.is_valid() || out_value == nullptr) {
        return false;
    }
    if (key_type == Type::get<long double>()) {
        return TryReadWrappedExact<long double, long double>(wrapped_key, out_value);
    }
    return false;
}

template <typename KeyT, typename ExtractFn, typename TotalLessFn>
bool SelectAssociativePageByKey(const VariantMapView& view,
                                std::size_t total_count,
                                std::size_t offset,
                                std::size_t end,
                                bool use_bounded_heap,
                                ExtractFn&& extract_key,
                                TotalLessFn&& total_less,
                                std::vector<VariantMapView::const_iterator>* out_iters) {
    out_iters->clear();
    if (offset >= end) {
        return true;
    }

    struct Candidate {
        KeyT key;
        std::size_t order_index;
        VariantMapView::const_iterator it;
    };
    auto cand_less = [&](const Candidate& a, const Candidate& b) {
        return total_less(a.key, a.order_index, b.key, b.order_index);
    };

    if (use_bounded_heap) {
        std::vector<Candidate> heap;
        heap.reserve(end);
        std::size_t order_index = 0;
        for (auto it = view.begin(), it_end = view.end(); it != it_end; ++it, ++order_index) {
            KeyT key{};
            if (!extract_key(it.get_key(), &key)) {
                return false;
            }
            Candidate cand{std::move(key), order_index, it};
            if (heap.size() < end) {
                heap.push_back(std::move(cand));
                if (heap.size() == end) {
                    std::make_heap(heap.begin(), heap.end(), cand_less);
                }
            } else if (cand_less(cand, heap.front())) {
                std::pop_heap(heap.begin(), heap.end(), cand_less);
                heap.back() = std::move(cand);
                std::push_heap(heap.begin(), heap.end(), cand_less);
            }
        }
        std::sort(heap.begin(), heap.end(), cand_less);
        const std::size_t slice_end = std::min(end, heap.size());
        if (offset < slice_end) {
            out_iters->reserve(slice_end - offset);
            for (std::size_t i = offset; i < slice_end; ++i) {
                out_iters->push_back(heap[i].it);
            }
        }
        return true;
    }

    std::vector<Candidate> candidates;
    candidates.reserve(total_count);
    std::size_t order_index = 0;
    for (auto it = view.begin(), it_end = view.end(); it != it_end; ++it, ++order_index) {
        KeyT key{};
        if (!extract_key(it.get_key(), &key)) {
            return false;
        }
        candidates.push_back(Candidate{std::move(key), order_index, it});
    }
    const std::size_t slice_end = std::min(end, candidates.size());
    if (offset < slice_end) {
        if (offset > 0) {
            std::nth_element(candidates.begin(),
                             candidates.begin() + static_cast<std::ptrdiff_t>(offset),
                             candidates.end(),
                             cand_less);
        }
        if (slice_end < candidates.size()) {
            std::nth_element(candidates.begin() + static_cast<std::ptrdiff_t>(offset),
                             candidates.begin() + static_cast<std::ptrdiff_t>(slice_end),
                             candidates.end(),
                             cand_less);
        }
        std::sort(candidates.begin() + static_cast<std::ptrdiff_t>(offset),
                  candidates.begin() + static_cast<std::ptrdiff_t>(slice_end),
                  cand_less);
        out_iters->reserve(slice_end - offset);
        for (std::size_t i = offset; i < slice_end; ++i) {
            out_iters->push_back(candidates[i].it);
        }
    }
    return true;
}

} // namespace

namespace detail {

std::vector<VariantMapView::const_iterator> SelectAssociativePageIterators(
        const VariantMapView& view,
        const Type& key_type,
        std::size_t offset,
        std::size_t limit) {
    std::vector<VariantMapView::const_iterator> result;
    const std::size_t total_count = view.get_size();
    if (offset >= total_count || limit == 0) {
        return result;
    }
    const std::size_t remaining = total_count - offset;
    const std::size_t page_count = std::min(remaining, limit);
    const std::size_t end = offset + page_count;

    // Fast path 1: std::map / std::set / std::multimap / std::multiset with naturally ascending key order.
    if (IsNaturallyOrderedAssociativeContainer(view.get_type(), key_type)) {
        auto it = view.begin();
        const auto it_end = view.end();
        std::size_t idx = 0;
        while (idx < offset && it != it_end) {
            ++it;
            ++idx;
        }
        result.reserve(page_count);
        while (result.size() < page_count && it != it_end) {
            result.push_back(it);
            ++it;
        }
        return result;
    }

    const bool use_bounded_heap = (end <= total_count / 4) && (end < total_count);

    // Fast path 2: Unordered std::string keys (zero string copies during selection).
    if (key_type == Type::get<std::string>()) {
        if (SelectAssociativePageByKey<const std::string*>(
                    view,
                    total_count,
                    offset,
                    end,
                    use_bounded_heap,
                    [](const Variant& wrapped_key, const std::string** out_ptr) {
                        const std::string* ptr = TryGetWrappedStringPtr(wrapped_key);
                        if (ptr == nullptr) {
                            return false;
                        }
                        *out_ptr = ptr;
                        return true;
                    },
                    [](const std::string* a, std::size_t a_idx, const std::string* b, std::size_t b_idx) {
                        const int cmp = a->compare(*b);
                        return cmp != 0 ? cmp < 0 : a_idx < b_idx;
                    },
                    &result)) {
            return result;
        }
        if (SelectAssociativePageByKey<std::string>(
                    view,
                    total_count,
                    offset,
                    end,
                    use_bounded_heap,
                    [&](const Variant& wrapped_key, std::string* out_str) {
                        const Variant unwrapped = UnwrapContainerItem(wrapped_key, key_type);
                        if (!unwrapped.is_valid() || unwrapped.get_type() != Type::get<std::string>()) {
                            return false;
                        }
                        *out_str = unwrapped.get_value<std::string>();
                        return true;
                    },
                    [](const std::string& a, std::size_t a_idx, const std::string& b, std::size_t b_idx) {
                        const int cmp = a.compare(b);
                        return cmp != 0 ? cmp < 0 : a_idx < b_idx;
                    },
                    &result)) {
            return result;
        }
    }

    // Fast path 3a: Unordered signed integer keys (exact 64-bit integer comparison).
    if (IsSignedIntegerType(key_type)) {
        if (SelectAssociativePageByKey<std::int64_t>(
                    view,
                    total_count,
                    offset,
                    end,
                    use_bounded_heap,
                    [&](const Variant& wrapped_key, std::int64_t* out_val) {
                        return TryExtractSignedInt64Key(wrapped_key, key_type, out_val);
                    },
                    [](std::int64_t a, std::size_t a_idx, std::int64_t b, std::size_t b_idx) {
                        return a != b ? a < b : a_idx < b_idx;
                    },
                    &result)) {
            return result;
        }
    }

    // Fast path 3b: Unordered unsigned integer keys (exact 64-bit unsigned comparison).
    if (IsUnsignedIntegerType(key_type)) {
        if (SelectAssociativePageByKey<std::uint64_t>(
                    view,
                    total_count,
                    offset,
                    end,
                    use_bounded_heap,
                    [&](const Variant& wrapped_key, std::uint64_t* out_val) {
                        return TryExtractUnsignedInt64Key(wrapped_key, key_type, out_val);
                    },
                    [](std::uint64_t a, std::size_t a_idx, std::uint64_t b, std::size_t b_idx) {
                        return a != b ? a < b : a_idx < b_idx;
                    },
                    &result)) {
            return result;
        }
    }

    // Fast path 3c: Unordered floating-point keys (NaN ordered after all non-NaN values).
    if (key_type == Type::get<float>() || key_type == Type::get<double>()) {
        if (SelectAssociativePageByKey<double>(
                    view,
                    total_count,
                    offset,
                    end,
                    use_bounded_heap,
                    [&](const Variant& wrapped_key, double* out_val) {
                        return TryExtractDoubleKey(wrapped_key, key_type, out_val);
                    },
                    [](double a, std::size_t a_idx, double b, std::size_t b_idx) {
                        const bool a_nan = std::isnan(a);
                        const bool b_nan = std::isnan(b);
                        if (a_nan != b_nan) {
                            return !a_nan;
                        }
                        if (!a_nan && a != b) {
                            return a < b;
                        }
                        return a_idx < b_idx;
                    },
                    &result)) {
            return result;
        }
    }
    if (key_type == Type::get<long double>()) {
        if (SelectAssociativePageByKey<long double>(
                    view,
                    total_count,
                    offset,
                    end,
                    use_bounded_heap,
                    [&](const Variant& wrapped_key, long double* out_val) {
                        return TryExtractLongDoubleKey(wrapped_key, key_type, out_val);
                    },
                    [](long double a, std::size_t a_idx, long double b, std::size_t b_idx) {
                        const bool a_nan = std::isnan(a);
                        const bool b_nan = std::isnan(b);
                        if (a_nan != b_nan) {
                            return !a_nan;
                        }
                        if (!a_nan && a != b) {
                            return a < b;
                        }
                        return a_idx < b_idx;
                    },
                    &result)) {
            return result;
        }
    }

    // Generic fallback (e.g. enum / bool / custom keys).
    SelectAssociativePageByKey<std::string>(
            view,
            total_count,
            offset,
            end,
            use_bounded_heap,
            [&](const Variant& wrapped_key, std::string* out_sk) {
                *out_sk = PropertyDataModel::FormatVariantPreview(
                        UnwrapContainerItem(wrapped_key, key_type), 128);
                return true;
            },
            [](const std::string& a, std::size_t a_idx, const std::string& b, std::size_t b_idx) {
                const int cmp = a.compare(b);
                return cmp != 0 ? cmp < 0 : a_idx < b_idx;
            },
            &result);
    return result;
}

} // namespace detail

namespace {

using detail::SelectAssociativePageIterators;

bool HasUniqueKeyMatch(VariantMapView& view,
                       const Variant& converted_key,
                       VariantMapView::const_iterator* out_first = nullptr) {
    auto range = view.equal_range(converted_key);
    if (range.first == range.second) {
        return false;
    }
    auto next = range.first;
    ++next;
    if (next != range.second) {
        return false;
    }
    if (out_first != nullptr) {
        *out_first = range.first;
    }
    return true;
}

bool HasDuplicateKeyMatch(VariantMapView& view, const Variant& converted_key) {
    auto range = view.equal_range(converted_key);
    if (range.first == range.second) {
        return false;
    }
    auto next = range.first;
    ++next;
    return next != range.second;
}

} // namespace

///////////////////////////////////////////////////////////////////////////////////

AssociativeContainerDataModel::ScopedReadSnapshot::ScopedReadSnapshot(AssociativeContainerDataModel* model)
    : model_(model) {
    if (model_ != nullptr) {
        model_->BeginReadSnapshot();
    }
}

AssociativeContainerDataModel::ScopedReadSnapshot::~ScopedReadSnapshot() {
    if (model_ != nullptr) {
        model_->EndReadSnapshot();
    }
}

AssociativeContainerDataModel::AssociativeContainerDataModel(VariantCache& variant)
        : VariantDataModel(variant),
          property_model_(nullptr),
          has_direct_view_(true),
          ac_cache_(variant_cache_.variant.create_associative_view())
{
    is_key_only_type_ = ac_cache_.is_key_only_type;
    key_type_ = ac_cache_.key_type;
    value_type_ = ac_cache_.value_type;
}

AssociativeContainerDataModel::AssociativeContainerDataModel(PropertyDataModel* property_model)
        : VariantDataModel(property_model->GetVariantCache()),
          property_model_(property_model),
          has_direct_view_(false),
          ac_cache_(VariantMapView())
{
    const Variant snapshot = FetchContainerSnapshot();
    if (snapshot.is_valid() && snapshot.is_associative_container()) {
        const auto view = snapshot.create_associative_view();
        if (view.is_valid()) {
            is_key_only_type_ = view.is_key_only_type();
            key_type_ = view.get_key_type();
            value_type_ = view.get_value_type();
        }
    }
}

std::size_t AssociativeContainerDataModel::GetBaselineTargetIndex() const {
    if (property_model_ != nullptr && property_model_->IsMultiTarget()) {
        return property_model_->GetEditableBaselineTargetIndex();
    }
    return 0;
}

Variant AssociativeContainerDataModel::FetchContainerSnapshot() const {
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

void AssociativeContainerDataModel::BeginReadSnapshot() {
    ++read_snapshot_depth_;
}

void AssociativeContainerDataModel::EndReadSnapshot() {
    if (read_snapshot_depth_ == 0) {
        return;
    }
    --read_snapshot_depth_;
    if (read_snapshot_depth_ == 0) {
        InvalidateReadSnapshot();
    }
}

void AssociativeContainerDataModel::InvalidateReadSnapshot() {
    read_snapshot_valid_ = false;
    read_snapshot_targets_.clear();
    read_snapshot_sizes_.clear();
}

void AssociativeContainerDataModel::EnsureReadSnapshot() const {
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
            if (snap.is_valid() && snap.is_associative_container()) {
                const auto view = snap.create_associative_view();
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
        if (snap.is_valid() && snap.is_associative_container()) {
            const auto view = snap.create_associative_view();
            if (view.is_valid()) {
                sz = view.get_size();
            }
        }
        read_snapshot_targets_.push_back(std::move(snap));
        read_snapshot_sizes_.push_back(sz);
    }
    read_snapshot_valid_ = true;
}

const Variant* AssociativeContainerDataModel::GetReadSnapshotForTarget(std::size_t target_index) const {
    if (read_snapshot_depth_ == 0) {
        return nullptr;
    }
    EnsureReadSnapshot();
    if (target_index >= read_snapshot_targets_.size()) {
        return nullptr;
    }
    return &read_snapshot_targets_[target_index];
}

std::size_t AssociativeContainerDataModel::GetReadSnapshotSizeForTarget(std::size_t target_index) const {
    if (read_snapshot_depth_ == 0) {
        return 0;
    }
    EnsureReadSnapshot();
    if (target_index >= read_snapshot_sizes_.size()) {
        return 0;
    }
    return read_snapshot_sizes_[target_index];
}

bool AssociativeContainerDataModel::IsKeyOnlyType() const {
    return is_key_only_type_;
}

const Type& AssociativeContainerDataModel::GetValueType() const {
    return value_type_;
}

const Type& AssociativeContainerDataModel::GetKeyType() const {
    return key_type_;
}

bool AssociativeContainerDataModel::IsReadOnly() const {
    if (property_model_ != nullptr) {
        return property_model_->IsPropertyReadOnly();
    }
    return true;
}

bool AssociativeContainerDataModel::CanResize() const {
    if (IsReadOnly() || property_model_ == nullptr) {
        return false;
    }
    const auto& info = property_model_->GetPropertyInfo().container_info;
    return info.resizable && !info.fixed_size.has_value();
}

bool AssociativeContainerDataModel::CanAddEntry() const {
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
                if (!cached->is_valid() || !cached->is_associative_container()) {
                    return false;
                }
                const std::size_t sz = GetReadSnapshotSizeForTarget(t);
                if (info.max_size.has_value() && sz >= *info.max_size) {
                    return false;
                }
                continue;
            }
            const Variant snap = property_model_->GetValueForTarget(t);
            if (!snap.is_valid() || !snap.is_associative_container()) {
                return false;
            }
            const auto view = snap.create_associative_view();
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

bool AssociativeContainerDataModel::CanRemoveEntry() const {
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
                if (!cached->is_valid() || !cached->is_associative_container()) {
                    return false;
                }
                const std::size_t sz = GetReadSnapshotSizeForTarget(t);
                if (sz == 0 || (info.min_size.has_value() && sz <= *info.min_size)) {
                    return false;
                }
                continue;
            }
            const Variant snap = property_model_->GetValueForTarget(t);
            if (!snap.is_valid() || !snap.is_associative_container()) {
                return false;
            }
            const auto view = snap.create_associative_view();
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

bool AssociativeContainerDataModel::CanClear() const {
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
                if (cached->is_valid() && cached->is_associative_container() &&
                    GetReadSnapshotSizeForTarget(t) > 0) {
                    return true;
                }
                continue;
            }
            const Variant snap = property_model_->GetValueForTarget(t);
            if (snap.is_valid() && snap.is_associative_container() &&
                snap.create_associative_view().get_size() > 0) {
                return true;
            }
        }
        return false;
    }
    return GetSize() > 0;
}

std::size_t AssociativeContainerDataModel::GetSize() const {
    if (has_direct_view_) {
        return ac_cache_.variant_map_view.get_size();
    }
    const std::size_t baseline = GetBaselineTargetIndex();
    if (read_snapshot_depth_ > 0) {
        return GetReadSnapshotSizeForTarget(baseline);
    }
    const Variant snapshot = FetchContainerSnapshot();
    if (!snapshot.is_valid() || !snapshot.is_associative_container()) {
        return 0;
    }
    const auto view = snapshot.create_associative_view();
    return view.is_valid() ? view.get_size() : 0;
}

std::vector<AssociativeContainerDataModel::Entry> AssociativeContainerDataModel::GetSortedEntries() const {
    return GetSortedEntriesPage(0, std::numeric_limits<std::size_t>::max(), nullptr);
}

std::vector<AssociativeContainerDataModel::Entry> AssociativeContainerDataModel::GetSortedEntriesPage(
        std::size_t offset,
        std::size_t limit,
        std::size_t* out_total_count) const {
    std::vector<Entry> entries;
    if (out_total_count != nullptr) {
        *out_total_count = 0;
    }
    const std::size_t baseline = GetBaselineTargetIndex();
    const Variant* cached = GetReadSnapshotForTarget(baseline);
    Variant owned_snapshot;
    const Variant* snapshot_ptr = cached;
    if (snapshot_ptr == nullptr) {
        owned_snapshot = FetchContainerSnapshot();
        snapshot_ptr = &owned_snapshot;
    }
    if (!snapshot_ptr->is_valid() || !snapshot_ptr->is_associative_container()) {
        return entries;
    }
    const auto view = snapshot_ptr->create_associative_view();
    if (!view.is_valid()) {
        return entries;
    }

    const std::size_t total_count = view.get_size();
    if (out_total_count != nullptr) {
        *out_total_count = total_count;
    }
    if (offset >= total_count || limit == 0) {
        return entries;
    }

    const auto selected_iters = SelectAssociativePageIterators(view, key_type_, offset, limit);
    entries.reserve(selected_iters.size());
    for (const auto& it : selected_iters) {
        Entry entry;
        entry.key = UnwrapContainerItem(it.get_key(), key_type_);
        if (!is_key_only_type_) {
            entry.value = UnwrapContainerItem(it.get_value(), value_type_);
        }
        entry.sort_key = PropertyDataModel::FormatVariantPreview(entry.key, 128);
        entries.push_back(std::move(entry));
    }
    return entries;
}

bool AssociativeContainerDataModel::ContainsKey(const Variant& key) const {
    Variant converted_key;
    if (!ConvertVariantForTargetType(key, key_type_, &converted_key)) {
        return false;
    }
    const std::size_t baseline = GetBaselineTargetIndex();
    const Variant* cached = GetReadSnapshotForTarget(baseline);
    Variant owned_snapshot;
    const Variant* snapshot_ptr = cached;
    if (snapshot_ptr == nullptr) {
        owned_snapshot = FetchContainerSnapshot();
        snapshot_ptr = &owned_snapshot;
    }
    if (!snapshot_ptr->is_valid() || !snapshot_ptr->is_associative_container()) {
        return false;
    }
    auto view = snapshot_ptr->create_associative_view();
    return view.is_valid() && view.find(converted_key) != view.end();
}

bool AssociativeContainerDataModel::HasDuplicateKey(const Variant& key) const {
    Variant converted_key;
    if (!ConvertVariantForTargetType(key, key_type_, &converted_key)) {
        return false;
    }
    auto check_snapshot = [&](const Variant& snap) -> bool {
        if (!snap.is_valid() || !snap.is_associative_container()) {
            return false;
        }
        auto view = snap.create_associative_view();
        return view.is_valid() && HasDuplicateKeyMatch(view, converted_key);
    };
    if (property_model_ != nullptr && property_model_->IsMultiTarget()) {
        bool checked_any_writable = false;
        for (std::size_t t = 0; t < property_model_->GetTargetCount(); ++t) {
            if (property_model_->IsTargetReadOnly(t)) {
                continue;
            }
            checked_any_writable = true;
            if (const Variant* cached = GetReadSnapshotForTarget(t); cached != nullptr) {
                if (check_snapshot(*cached)) {
                    return true;
                }
                continue;
            }
            if (check_snapshot(property_model_->GetValueForTarget(t))) {
                return true;
            }
        }
        if (checked_any_writable) {
            return false;
        }
    }
    const std::size_t baseline = GetBaselineTargetIndex();
    const Variant* cached = GetReadSnapshotForTarget(baseline);
    Variant owned_snapshot;
    const Variant* snapshot_ptr = cached;
    if (snapshot_ptr == nullptr) {
        owned_snapshot = FetchContainerSnapshot();
        snapshot_ptr = &owned_snapshot;
    }
    return check_snapshot(*snapshot_ptr);
}

bool AssociativeContainerDataModel::HasUniqueKeyAcrossWritableTargets(const Variant& converted_key) const {
    if (property_model_ == nullptr) {
        return false;
    }
    auto check_unique = [&](const Variant& snap) -> bool {
        if (!snap.is_valid() || !snap.is_associative_container()) {
            return false;
        }
        auto view = snap.create_associative_view();
        return view.is_valid() && HasUniqueKeyMatch(view, converted_key);
    };
    if (!property_model_->IsMultiTarget()) {
        const std::size_t baseline = GetBaselineTargetIndex();
        const Variant* cached = GetReadSnapshotForTarget(baseline);
        Variant owned_snapshot;
        const Variant* snapshot_ptr = cached;
        if (snapshot_ptr == nullptr) {
            owned_snapshot = FetchContainerSnapshot();
            snapshot_ptr = &owned_snapshot;
        }
        return check_unique(*snapshot_ptr);
    }
    std::size_t writable = 0;
    for (std::size_t t = 0; t < property_model_->GetTargetCount(); ++t) {
        if (property_model_->IsTargetReadOnly(t)) {
            continue;
        }
        ++writable;
        if (const Variant* cached = GetReadSnapshotForTarget(t); cached != nullptr) {
            if (!check_unique(*cached)) {
                return false;
            }
            continue;
        }
        if (!check_unique(property_model_->GetValueForTarget(t))) {
            return false;
        }
    }
    return writable > 0;
}

bool AssociativeContainerDataModel::TryGetValue(const Variant& key, Variant* out_value) const {
    if (is_key_only_type_) {
        return false;
    }
    Variant converted_key;
    if (!ConvertVariantForTargetType(key, key_type_, &converted_key)) {
        return false;
    }
    const std::size_t baseline = GetBaselineTargetIndex();
    const Variant* cached = GetReadSnapshotForTarget(baseline);
    Variant owned_snapshot;
    const Variant* snapshot_ptr = cached;
    if (snapshot_ptr == nullptr) {
        owned_snapshot = FetchContainerSnapshot();
        snapshot_ptr = &owned_snapshot;
    }
    if (!snapshot_ptr->is_valid() || !snapshot_ptr->is_associative_container()) {
        return false;
    }
    auto view = snapshot_ptr->create_associative_view();
    if (!view.is_valid()) {
        return false;
    }
    VariantMapView::const_iterator found = view.end();
    if (!HasUniqueKeyMatch(view, converted_key, &found)) {
        return false;
    }
    if (out_value != nullptr) {
        *out_value = UnwrapContainerItem(found.get_value(), value_type_);
    }
    return true;
}

bool AssociativeContainerDataModel::InsertKey(Variant key) {
    if (!is_key_only_type_ || !CanAddEntry()) {
        return false;
    }
    Variant converted_key;
    if (!ConvertVariantForTargetType(key, key_type_, &converted_key)) {
        return false;
    }
    if (property_model_->IsMultiTarget()) {
        const auto& info = property_model_->GetPropertyInfo().container_info;
        const bool ok = property_model_->ApplyPerTargetValues(
                [&](std::size_t target_index, Variant* out_container) -> PropertyTargetApplyDecision {
                    Variant working_copy = property_model_->GetValueForTarget(target_index);
                    if (!working_copy.is_valid() || !working_copy.is_associative_container()) {
                        return PropertyTargetApplyDecision::Abort;
                    }
                    auto view = working_copy.create_associative_view();
                    if (!view.is_valid() ||
                        view.find(converted_key) != view.end() ||
                        (info.max_size.has_value() && view.get_size() >= *info.max_size) ||
                        !view.insert(converted_key).second) {
                        return PropertyTargetApplyDecision::Abort;
                    }
                    *out_container = std::move(working_copy);
                    return PropertyTargetApplyDecision::Write;
                },
                fmt::format("Insert {} key ({} nodes)",
                            property_model_->GetPropertyName(),
                            property_model_->GetTargetCount()),
                false,
                0);
        InvalidateReadSnapshot();
        return ok;
    }
    Variant working_copy = FetchContainerSnapshot();
    if (!working_copy.is_valid() || !working_copy.is_associative_container()) {
        return false;
    }
    auto view = working_copy.create_associative_view();
    if (!view.is_valid() || view.find(converted_key) != view.end()) {
        return false;
    }
    if (!view.insert(converted_key).second) {
        return false;
    }
    const bool ok = property_model_->SetValue(std::move(working_copy), false);
    InvalidateReadSnapshot();
    return ok;
}

bool AssociativeContainerDataModel::InsertEntry(Variant key, Variant value) {
    if (is_key_only_type_ || !CanAddEntry()) {
        return false;
    }
    Variant converted_key;
    Variant converted_val;
    if (!ConvertVariantForTargetType(key, key_type_, &converted_key) ||
        !ConvertVariantForTargetType(value, value_type_, &converted_val)) {
        return false;
    }
    if (property_model_->IsMultiTarget()) {
        const auto& info = property_model_->GetPropertyInfo().container_info;
        const bool ok = property_model_->ApplyPerTargetValues(
                [&](std::size_t target_index, Variant* out_container) -> PropertyTargetApplyDecision {
                    Variant working_copy = property_model_->GetValueForTarget(target_index);
                    if (!working_copy.is_valid() || !working_copy.is_associative_container()) {
                        return PropertyTargetApplyDecision::Abort;
                    }
                    auto view = working_copy.create_associative_view();
                    if (!view.is_valid() ||
                        view.find(converted_key) != view.end() ||
                        (info.max_size.has_value() && view.get_size() >= *info.max_size) ||
                        !view.insert(converted_key, converted_val).second) {
                        return PropertyTargetApplyDecision::Abort;
                    }
                    *out_container = std::move(working_copy);
                    return PropertyTargetApplyDecision::Write;
                },
                fmt::format("Insert {} entry ({} nodes)",
                            property_model_->GetPropertyName(),
                            property_model_->GetTargetCount()),
                false,
                0);
        InvalidateReadSnapshot();
        return ok;
    }
    Variant working_copy = FetchContainerSnapshot();
    if (!working_copy.is_valid() || !working_copy.is_associative_container()) {
        return false;
    }
    auto view = working_copy.create_associative_view();
    if (!view.is_valid() || view.find(converted_key) != view.end()) {
        return false;
    }
    if (!view.insert(converted_key, converted_val).second) {
        return false;
    }
    const bool ok = property_model_->SetValue(std::move(working_copy), false);
    InvalidateReadSnapshot();
    return ok;
}

bool AssociativeContainerDataModel::InsertDefaultEntry(Variant key) {
    if (is_key_only_type_) {
        return InsertKey(std::move(key));
    }
    Variant default_val = PropertyDataModel::CreateDefaultVariantForType(value_type_);
    if (!default_val.is_valid()) {
        return false;
    }
    return InsertEntry(std::move(key), std::move(default_val));
}

bool AssociativeContainerDataModel::CanRenameKey(const Variant& key) const {
    if (property_model_ == nullptr || IsReadOnly()) {
        return false;
    }
    Variant converted_key;
    if (!ConvertVariantForTargetType(key, key_type_, &converted_key)) {
        return false;
    }
    return HasUniqueKeyAcrossWritableTargets(converted_key);
}

bool AssociativeContainerDataModel::CanRemoveKey(const Variant& key) const {
    return CanRemoveEntry() && CanRenameKey(key);
}

bool AssociativeContainerDataModel::CanSetEntryValue(const Variant& key) const {
    if (is_key_only_type_) {
        return false;
    }
    return CanRenameKey(key);
}

bool AssociativeContainerDataModel::SetEntryValue(const Variant& key,
                                                  Variant value,
                                                  bool allow_merge,
                                                  std::uint64_t merge_group_id) {
    return SetEntryValueComponents(key, std::move(value), 0, allow_merge, merge_group_id);
}

bool AssociativeContainerDataModel::SetEntryValueComponents(const Variant& key,
                                                            Variant value,
                                                            std::uint32_t component_mask,
                                                            bool allow_merge,
                                                            std::uint64_t merge_group_id) {
    if (!CanSetEntryValue(key)) {
        return false;
    }
    Variant converted_key;
    Variant converted_val;
    if (!ConvertVariantForTargetType(key, key_type_, &converted_key) ||
        !ConvertVariantForTargetType(value, value_type_, &converted_val)) {
        return false;
    }

    auto apply_to_container = [&](Variant& working_copy) -> bool {
        if (!working_copy.is_valid() || !working_copy.is_associative_container()) {
            return false;
        }
        auto view = working_copy.create_associative_view();
        if (!view.is_valid()) {
            return false;
        }
        VariantMapView::const_iterator found = view.end();
        if (!HasUniqueKeyMatch(view, converted_key, &found)) {
            return false;
        }
        Variant next_val = converted_val;
        if (component_mask != 0) {
            const Variant current_val = UnwrapContainerItem(found.get_value(), value_type_);
            if (!MergeVariantComponents(current_val, converted_val, component_mask, &next_val)) {
                return false;
            }
        }
        return view.erase(converted_key) == 1 && view.insert(converted_key, next_val).second;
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
                fmt::format("Set {} entry ({} nodes)",
                            property_model_->GetPropertyName(),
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

bool AssociativeContainerDataModel::RenameKey(const Variant& old_key, Variant new_key) {
    if (!CanRenameKey(old_key)) {
        return false;
    }
    Variant converted_old;
    Variant converted_new;
    if (!ConvertVariantForTargetType(old_key, key_type_, &converted_old) ||
        !ConvertVariantForTargetType(new_key, key_type_, &converted_new)) {
        return false;
    }
    if (converted_old == converted_new) {
        return false;
    }
    auto apply_rename = [&](Variant& working_copy) -> bool {
        if (!working_copy.is_valid() || !working_copy.is_associative_container()) {
            return false;
        }
        auto view = working_copy.create_associative_view();
        if (!view.is_valid()) {
            return false;
        }
        VariantMapView::const_iterator existing_old = view.end();
        if (!HasUniqueKeyMatch(view, converted_old, &existing_old) ||
            view.find(converted_new) != view.end()) {
            return false;
        }
        Variant preserved_value;
        if (!is_key_only_type_) {
            preserved_value = UnwrapContainerItem(existing_old.get_value(), value_type_);
        }
        if (view.erase(converted_old) != 1) {
            return false;
        }
        return is_key_only_type_
                ? view.insert(converted_new).second
                : view.insert(converted_new, preserved_value).second;
    };
    if (property_model_->IsMultiTarget()) {
        const bool ok = property_model_->ApplyPerTargetValues(
                [&](std::size_t target_index, Variant* out_container) -> PropertyTargetApplyDecision {
                    Variant working_copy = property_model_->GetValueForTarget(target_index);
                    if (!apply_rename(working_copy)) {
                        return PropertyTargetApplyDecision::Abort;
                    }
                    *out_container = std::move(working_copy);
                    return PropertyTargetApplyDecision::Write;
                },
                fmt::format("Rename {} key ({} nodes)",
                            property_model_->GetPropertyName(),
                            property_model_->GetTargetCount()),
                false,
                0);
        InvalidateReadSnapshot();
        return ok;
    }
    Variant working_copy = FetchContainerSnapshot();
    if (!apply_rename(working_copy)) {
        return false;
    }
    const bool ok = property_model_->SetValue(std::move(working_copy), false);
    InvalidateReadSnapshot();
    return ok;
}

bool AssociativeContainerDataModel::RemoveKey(const Variant& key) {
    if (!CanRemoveKey(key)) {
        return false;
    }
    Variant converted_key;
    if (!ConvertVariantForTargetType(key, key_type_, &converted_key)) {
        return false;
    }
    if (property_model_->IsMultiTarget()) {
        const auto& info = property_model_->GetPropertyInfo().container_info;
        const bool ok = property_model_->ApplyPerTargetValues(
                [&](std::size_t target_index, Variant* out_container) -> PropertyTargetApplyDecision {
                    Variant working_copy = property_model_->GetValueForTarget(target_index);
                    if (!working_copy.is_valid() || !working_copy.is_associative_container()) {
                        return PropertyTargetApplyDecision::Abort;
                    }
                    auto view = working_copy.create_associative_view();
                    if (!view.is_valid() ||
                        !HasUniqueKeyMatch(view, converted_key) ||
                        (info.min_size.has_value() && view.get_size() <= *info.min_size) ||
                        view.erase(converted_key) != 1) {
                        return PropertyTargetApplyDecision::Abort;
                    }
                    *out_container = std::move(working_copy);
                    return PropertyTargetApplyDecision::Write;
                },
                fmt::format("Remove {} key ({} nodes)",
                            property_model_->GetPropertyName(),
                            property_model_->GetTargetCount()),
                false,
                0);
        InvalidateReadSnapshot();
        return ok;
    }
    Variant working_copy = FetchContainerSnapshot();
    if (!working_copy.is_valid() || !working_copy.is_associative_container()) {
        return false;
    }
    auto view = working_copy.create_associative_view();
    if (!view.is_valid() ||
        !HasUniqueKeyMatch(view, converted_key) ||
        view.erase(converted_key) != 1) {
        return false;
    }
    const bool ok = property_model_->SetValue(std::move(working_copy), false);
    InvalidateReadSnapshot();
    return ok;
}

bool AssociativeContainerDataModel::Clear() {
    if (!CanClear()) {
        return false;
    }
    if (property_model_->IsMultiTarget()) {
        const bool ok = property_model_->ApplyPerTargetValues(
                [&](std::size_t target_index, Variant* out_container) -> PropertyTargetApplyDecision {
                    Variant working_copy = property_model_->GetValueForTarget(target_index);
                    if (!working_copy.is_valid() || !working_copy.is_associative_container()) {
                        return PropertyTargetApplyDecision::Abort;
                    }
                    auto view = working_copy.create_associative_view();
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
    if (!working_copy.is_valid() || !working_copy.is_associative_container()) {
        return false;
    }
    auto view = working_copy.create_associative_view();
    if (!view.is_valid()) {
        return false;
    }
    view.clear();
    const bool ok = property_model_->SetValue(std::move(working_copy), false);
    InvalidateReadSnapshot();
    return ok;
}

///////////////////////////////////////////////////////////////////////////////////

FunctionDataModel::FunctionDataModel(VariantCache& variant, const Method& method)
        : VariantDataModel(variant),
          method_(method),
          method_cache_{method.get_name().data(),
                        method.get_declaring_type(),
                        method.get_return_type()}
{
}

const Type& FunctionDataModel::GetValueType() const {
    return method_cache_.declaring_type;
}

const std::string& FunctionDataModel::GetMethodName() const {
    return method_cache_.method_name;
}

void FunctionDataModel::DoMethodCall() {
    method_.invoke(variant_cache_.instance);
}

}
