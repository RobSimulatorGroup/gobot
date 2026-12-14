/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * This file is created by Qiqi Wu, 23-3-31
 * SPDX-License-Identifier: Apache-2.0
 */

#include "gobot/editor/property_inspector/variant_data_model.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <limits>
#include <string_view>
#include <type_traits>
#include <utility>

#include <fmt/format.h>

#include "gobot/core/color.hpp"
#include "gobot/core/io/resource.hpp"
#include "gobot/core/math/geometry.hpp"
#include "gobot/core/math/matrix.hpp"
#include "gobot/core/ref_counted.hpp"
#include "gobot/editor/editor.hpp"
#include "gobot/main/engine_context.hpp"
#include "gobot/log.hpp"
#include "gobot/scene/node_3d.hpp"
#include "gobot/scene/node_path.hpp"
#include "gobot/scene/resources/packed_scene.hpp"
#include "gobot/scene/scene_command.hpp"

namespace gobot {
namespace {

Variant UnwrapContainerItem(const Variant& item, const Type& expected_type) {
    if (item.is_valid() &&
        expected_type.is_valid() &&
        item.get_type() != expected_type &&
        item.get_type().is_wrapper()) {
        return item.extract_wrapped_value();
    }
    return item;
}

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

bool ConvertVariantForTargetType(const Variant& input, const Type& target_type, Variant* out_value) {
    if (!input.is_valid()) {
        return false;
    }
    Variant candidate = input;
    if (target_type.is_valid() && candidate.get_type() != target_type) {
        const Type src_type = candidate.get_type();
        const bool src_numeric = src_type.is_arithmetic() && src_type != Type::get<bool>();
        const bool dst_numeric = target_type.is_arithmetic() && target_type != Type::get<bool>();
        if (src_numeric && dst_numeric) {
            Variant strict_numeric;
            if (!PackedScene::ConvertNumericVariantStrict(candidate, target_type, &strict_numeric)) {
                return false;
            }
            candidate = std::move(strict_numeric);
        } else {
            const bool src_is_ref = src_type.is_wrapper() &&
                                    src_type.get_wrapper_holder_type() == WrapperHolderType::Ref;
            const bool dst_is_ref = target_type.is_wrapper() &&
                                    target_type.get_wrapper_holder_type() == WrapperHolderType::Ref;
            bool was_non_null_ref = false;
            if (src_is_ref && dst_is_ref) {
                bool src_ok = false;
                const Ref<Resource> src_res = candidate.convert<Ref<Resource>>(&src_ok);
                was_non_null_ref = src_ok && src_res.IsValid();
            }
            Variant converted = candidate;
            if (!converted.convert(target_type)) {
                return false;
            }
            if (was_non_null_ref) {
                bool dst_ok = false;
                const Ref<Resource> dst_res = converted.convert<Ref<Resource>>(&dst_ok);
                if (!dst_ok || !dst_res.IsValid()) {
                    return false;
                }
            }
            candidate = std::move(converted);
        }
    }
    if (!PackedScene::VariantHasOnlyFiniteNumbers(candidate)) {
        return false;
    }
    if (out_value != nullptr) {
        *out_value = std::move(candidate);
    }
    return true;
}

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

bool PropertyValuesEquivalent(const Variant& left, const Variant& right);

bool VariantValuesEqual(const Variant& left, const Variant& right) {
    if (!left.is_valid() || !right.is_valid()) {
        return left.is_valid() == right.is_valid();
    }

    Variant converted_right = right;
    if (left.get_type() != converted_right.get_type() && !converted_right.convert(left.get_type())) {
        return false;
    }

    if (left.is_sequential_container() || left.is_associative_container()) {
        return PropertyValuesEquivalent(left, converted_right);
    }

    return left == converted_right;
}

bool PropertyValuesEquivalent(const Variant& left, const Variant& right) {
    if (!left.is_valid() || !right.is_valid()) {
        return left.is_valid() == right.is_valid();
    }

    Variant converted_right = right;
    if (left.get_type() != converted_right.get_type() && !converted_right.convert(left.get_type())) {
        return false;
    }

    const Type type = left.get_type();
    if (type == Type::get<double>()) {
        return std::abs(left.get_value<double>() - converted_right.get_value<double>()) <= 1.0e-6;
    }
    if (type == Type::get<float>()) {
        return std::abs(left.get_value<float>() - converted_right.get_value<float>()) <= 1.0e-5f;
    }
    if (type == Type::get<Vector2>()) {
        return left.get_value<Vector2>().isApprox(converted_right.get_value<Vector2>(), 1.0e-5);
    }
    if (type == Type::get<Vector3>()) {
        return left.get_value<Vector3>().isApprox(converted_right.get_value<Vector3>(), 1.0e-5);
    }
    if (type == Type::get<Vector4>()) {
        return left.get_value<Vector4>().isApprox(converted_right.get_value<Vector4>(), 1.0e-5);
    }
    if (type == Type::get<Vector2f>()) {
        return left.get_value<Vector2f>().isApprox(converted_right.get_value<Vector2f>(), 1.0e-5f);
    }
    if (type == Type::get<Vector3f>()) {
        return left.get_value<Vector3f>().isApprox(converted_right.get_value<Vector3f>(), 1.0e-5f);
    }
    if (type == Type::get<Vector4f>()) {
        return left.get_value<Vector4f>().isApprox(converted_right.get_value<Vector4f>(), 1.0e-5f);
    }
    if (type == Type::get<Color>()) {
        const Color a = left.get_value<Color>();
        const Color b = converted_right.get_value<Color>();
        return std::abs(a.red() - b.red()) <= 1.0e-5f &&
               std::abs(a.green() - b.green()) <= 1.0e-5f &&
               std::abs(a.blue() - b.blue()) <= 1.0e-5f &&
               std::abs(a.alpha() - b.alpha()) <= 1.0e-5f;
    }
    if (type == Type::get<Quaternion>()) {
        const Quaternion a = left.get_value<Quaternion>().normalized();
        const Quaternion b = converted_right.get_value<Quaternion>().normalized();
        return std::abs(a.dot(b)) >= 1.0 - 1.0e-6;
    }
    if (type.get_wrapper_holder_type() == WrapperHolderType::Ref && left.can_convert<Ref<Resource>>()) {
        const Ref<Resource> a = left.convert<Ref<Resource>>();
        const Ref<Resource> b = converted_right.convert<Ref<Resource>>();
        return a.Get() == b.Get();
    }
    if (left.is_sequential_container()) {
        auto left_view = left.create_sequential_view();
        auto right_view = converted_right.create_sequential_view();
        if (!left_view.is_valid() || !right_view.is_valid() || left_view.get_size() != right_view.get_size()) {
            return false;
        }
        const Type elem_type = left_view.get_value_type();
        const std::size_t count = left_view.get_size();
        for (std::size_t i = 0; i < count; ++i) {
            const Variant a = UnwrapContainerItem(left_view.get_value(i), elem_type);
            const Variant b = UnwrapContainerItem(right_view.get_value(i), elem_type);
            if (!PropertyValuesEquivalent(a, b)) {
                return false;
            }
        }
        return true;
    }
    if (left.is_associative_container()) {
        auto left_view = left.create_associative_view();
        auto right_view = converted_right.create_associative_view();
        if (!left_view.is_valid() || !right_view.is_valid() || left_view.get_size() != right_view.get_size()) {
            return false;
        }
        const Type key_type = left_view.get_key_type();
        const Type value_type = left_view.get_value_type();
        const bool key_only = left_view.is_key_only_type();
        for (auto it = left_view.begin(); it != left_view.end(); ++it) {
            const Variant key = UnwrapContainerItem(it.get_key(), key_type);
            auto left_range = left_view.equal_range(key);
            if (left_range.first == left_range.second) {
                return false;
            }
            // Verify each equivalent-key group once when visiting its first iterator.
            if (it != left_range.first) {
                continue;
            }
            auto right_range = right_view.equal_range(key);
            if (right_range.first == right_range.second) {
                return false;
            }
            auto left_next = left_range.first;
            ++left_next;
            auto right_next = right_range.first;
            ++right_next;
            if (left_next == left_range.second && right_next == right_range.second) {
                if (!key_only) {
                    const Variant left_val = UnwrapContainerItem(left_range.first.get_value(), value_type);
                    const Variant right_val = UnwrapContainerItem(right_range.first.get_value(), value_type);
                    if (!PropertyValuesEquivalent(left_val, right_val)) {
                        return false;
                    }
                }
                continue;
            }
            if (key_only) {
                std::size_t left_count = 0;
                for (auto lit = left_range.first; lit != left_range.second; ++lit) {
                    ++left_count;
                }
                std::size_t right_count = 0;
                for (auto rit = right_range.first; rit != right_range.second; ++rit) {
                    ++right_count;
                }
                if (left_count != right_count) {
                    return false;
                }
                continue;
            }
            std::vector<Variant> left_vals;
            for (auto lit = left_range.first; lit != left_range.second; ++lit) {
                left_vals.push_back(UnwrapContainerItem(lit.get_value(), value_type));
            }
            std::vector<Variant> right_vals;
            for (auto rit = right_range.first; rit != right_range.second; ++rit) {
                right_vals.push_back(UnwrapContainerItem(rit.get_value(), value_type));
            }
            if (left_vals.size() != right_vals.size()) {
                return false;
            }
            std::vector<bool> matched(right_vals.size(), false);
            for (const auto& lv : left_vals) {
                bool found_match = false;
                for (std::size_t r = 0; r < right_vals.size(); ++r) {
                    if (!matched[r] && PropertyValuesEquivalent(lv, right_vals[r])) {
                        matched[r] = true;
                        found_match = true;
                        break;
                    }
                }
                if (!found_match) {
                    return false;
                }
            }
        }
        return true;
    }

    return left == converted_right;
}

std::string TruncatePreview(std::string text, std::size_t max_chars) {
    if (max_chars >= 4 && text.size() > max_chars) {
        text.resize(max_chars - 3);
        text += "...";
    }
    return text;
}

bool ExtractVectorComponentDouble(const Variant& vec_val, int axis, double* out_component) {
    if (!vec_val.is_valid() || axis < 0) {
        return false;
    }
    const Type t = vec_val.get_type();
    auto read = [&](auto&& v, int dim) -> bool {
        if (axis >= dim) {
            return false;
        }
        if (out_component != nullptr) {
            *out_component = static_cast<double>(v[axis]);
        }
        return true;
    };
    if (t == Type::get<Vector2i>()) return read(vec_val.get_value<Vector2i>(), 2);
    if (t == Type::get<Vector2f>()) return read(vec_val.get_value<Vector2f>(), 2);
    if (t == Type::get<Vector2d>()) return read(vec_val.get_value<Vector2d>(), 2);
    if (t == Type::get<Vector3i>()) return read(vec_val.get_value<Vector3i>(), 3);
    if (t == Type::get<Vector3f>()) return read(vec_val.get_value<Vector3f>(), 3);
    if (t == Type::get<Vector3d>()) return read(vec_val.get_value<Vector3d>(), 3);
    if (t == Type::get<Vector4i>()) return read(vec_val.get_value<Vector4i>(), 4);
    if (t == Type::get<Vector4f>()) return read(vec_val.get_value<Vector4f>(), 4);
    if (t == Type::get<Vector4d>()) return read(vec_val.get_value<Vector4d>(), 4);
    return false;
}

bool ReplaceVectorComponentDouble(const Variant& vec_val, int axis, double component, Variant* out_vec) {
    if (!vec_val.is_valid() || axis < 0 || !std::isfinite(component)) {
        return false;
    }
    const Type t = vec_val.get_type();
    auto replace = [&](auto v, int dim) -> bool {
        if (axis >= dim) {
            return false;
        }
        using Scalar = std::decay_t<decltype(v[0])>;
        v[axis] = static_cast<Scalar>(component);
        if (out_vec != nullptr) {
            *out_vec = Variant(v);
        }
        return true;
    };
    if (t == Type::get<Vector2i>()) return replace(vec_val.get_value<Vector2i>(), 2);
    if (t == Type::get<Vector2f>()) return replace(vec_val.get_value<Vector2f>(), 2);
    if (t == Type::get<Vector2d>()) return replace(vec_val.get_value<Vector2d>(), 2);
    if (t == Type::get<Vector3i>()) return replace(vec_val.get_value<Vector3i>(), 3);
    if (t == Type::get<Vector3f>()) return replace(vec_val.get_value<Vector3f>(), 3);
    if (t == Type::get<Vector3d>()) return replace(vec_val.get_value<Vector3d>(), 3);
    if (t == Type::get<Vector4i>()) return replace(vec_val.get_value<Vector4i>(), 4);
    if (t == Type::get<Vector4f>()) return replace(vec_val.get_value<Vector4f>(), 4);
    if (t == Type::get<Vector4d>()) return replace(vec_val.get_value<Vector4d>(), 4);
    return false;
}

bool MergeVariantComponents(const Variant& target_current,
                            const Variant& edited_value,
                            std::uint32_t component_mask,
                            Variant* out_merged) {
    if (!edited_value.is_valid()) {
        return false;
    }
    if (component_mask == 0 || !target_current.is_valid()) {
        if (out_merged != nullptr) {
            *out_merged = edited_value;
        }
        return true;
    }

    const Type t = edited_value.get_type();
    Variant target_converted = target_current;
    if (target_converted.get_type() != t && !target_converted.convert(t)) {
        return false;
    }

    auto merge_vec = [&](auto dst, const auto& src, int dim) -> bool {
        using Scalar = std::decay_t<decltype(dst[0])>;
        for (int axis = 0; axis < dim; ++axis) {
            if ((component_mask & (1u << static_cast<std::uint32_t>(axis))) != 0) {
                if constexpr (std::is_floating_point_v<Scalar>) {
                    if (!std::isfinite(src[axis])) {
                        return false;
                    }
                }
                dst[axis] = src[axis];
            }
        }
        if (out_merged != nullptr) {
            *out_merged = Variant(dst);
        }
        return true;
    };

    if (t == Type::get<Vector2i>()) {
        return merge_vec(target_converted.get_value<Vector2i>(), edited_value.get_value<Vector2i>(), 2);
    }
    if (t == Type::get<Vector2f>()) {
        return merge_vec(target_converted.get_value<Vector2f>(), edited_value.get_value<Vector2f>(), 2);
    }
    if (t == Type::get<Vector2d>()) {
        return merge_vec(target_converted.get_value<Vector2d>(), edited_value.get_value<Vector2d>(), 2);
    }
    if (t == Type::get<Vector3i>()) {
        return merge_vec(target_converted.get_value<Vector3i>(), edited_value.get_value<Vector3i>(), 3);
    }
    if (t == Type::get<Vector3f>()) {
        return merge_vec(target_converted.get_value<Vector3f>(), edited_value.get_value<Vector3f>(), 3);
    }
    if (t == Type::get<Vector3d>()) {
        return merge_vec(target_converted.get_value<Vector3d>(), edited_value.get_value<Vector3d>(), 3);
    }
    if (t == Type::get<Vector4i>()) {
        return merge_vec(target_converted.get_value<Vector4i>(), edited_value.get_value<Vector4i>(), 4);
    }
    if (t == Type::get<Vector4f>()) {
        return merge_vec(target_converted.get_value<Vector4f>(), edited_value.get_value<Vector4f>(), 4);
    }
    if (t == Type::get<Vector4d>()) {
        return merge_vec(target_converted.get_value<Vector4d>(), edited_value.get_value<Vector4d>(), 4);
    }
    if (t == Type::get<Color>()) {
        Color dst = target_converted.get_value<Color>();
        const Color src = edited_value.get_value<Color>();
        if ((component_mask & (1u << 0u)) != 0) {
            if (!std::isfinite(src.red())) return false;
            dst.red() = src.red();
        }
        if ((component_mask & (1u << 1u)) != 0) {
            if (!std::isfinite(src.green())) return false;
            dst.green() = src.green();
        }
        if ((component_mask & (1u << 2u)) != 0) {
            if (!std::isfinite(src.blue())) return false;
            dst.blue() = src.blue();
        }
        if ((component_mask & (1u << 3u)) != 0) {
            if (!std::isfinite(src.alpha())) return false;
            dst.alpha() = src.alpha();
        }
        if (out_merged != nullptr) {
            *out_merged = Variant(dst);
        }
        return true;
    }

    if (out_merged != nullptr) {
        *out_merged = edited_value;
    }
    return true;
}

} // namespace

std::uint64_t PropertyDataModel::AllocateEditGestureId() {
    static std::atomic<std::uint64_t> s_next_gesture_id{1};
    return s_next_gesture_id.fetch_add(1, std::memory_order_relaxed);
}

PropertyDataModel::PropertyDataModel(VariantCache& variant,
                                     const Property& property,
                                     const std::unordered_map<std::string, Variant>* default_values,
                                     bool force_read_only,
                                     std::string force_read_only_reason,
                                     bool is_runtime_object)
        : VariantDataModel(variant),
          property_(property),
          property_cache_(property_.get_type(),
                          property_.get_name().data(),
                          property_.is_readonly(),
                          property_.get_metadata(PROPERTY_INFO_KEY)),
          targets_{{&variant, property, default_values}},
          default_values_(default_values),
          force_read_only_(force_read_only),
          force_read_only_reason_(std::move(force_read_only_reason)),
          is_runtime_object_(is_runtime_object)
{
}

PropertyDataModel::PropertyDataModel(
        std::vector<VariantCache*> targets,
        const Property& primary_property,
        const std::unordered_map<Type, std::unordered_map<std::string, Variant>>* default_values_by_type)
        : VariantDataModel(*targets.front()),
          property_(primary_property),
          property_cache_(property_.get_type(),
                          property_.get_name().data(),
                          property_.is_readonly(),
                          property_.get_metadata(PROPERTY_INFO_KEY)),
          default_values_(nullptr)
{
    targets_.reserve(targets.size());
    for (VariantCache* target : targets) {
        if (target == nullptr) {
            continue;
        }
        Property target_prop = target->type.get_property(property_cache_.property_name);
        if (!target_prop.is_valid()) {
            target_prop = primary_property;
        }
        const std::unordered_map<std::string, Variant>* target_defaults = nullptr;
        if (default_values_by_type != nullptr) {
            if (const auto it = default_values_by_type->find(target->type); it != default_values_by_type->end()) {
                target_defaults = &it->second;
            }
        }
        targets_.push_back({target, target_prop, target_defaults});
    }
    if (!targets_.empty()) {
        default_values_ = targets_.front().default_values;
    }
}

bool PropertyDataModel::IsTargetRuntime(std::size_t index) const {
    if (is_runtime_object_) {
        return true;
    }
    if (index >= targets_.size() || targets_[index].cache == nullptr) {
        return false;
    }
    const Object* object = targets_[index].cache->object;
    if (object == nullptr) {
        return false;
    }
    Editor* editor = Editor::GetInstanceOrNull();
    return editor != nullptr && editor->IsRuntimeObject(object);
}

bool PropertyDataModel::IsRuntimeTarget() const {
    if (targets_.empty()) {
        return is_runtime_object_;
    }
    for (std::size_t i = 0; i < targets_.size(); ++i) {
        if (!IsTargetRuntime(i)) {
            return false;
        }
    }
    return true;
}

Object* PropertyDataModel::GetTargetObject(std::size_t index) const {
    if (index >= targets_.size() || targets_[index].cache == nullptr) {
        return nullptr;
    }
    return targets_[index].cache->object;
}

Variant PropertyDataModel::GetValueForTarget(std::size_t index) const {
    if (index >= targets_.size() || targets_[index].cache == nullptr) {
        return {};
    }
    return targets_[index].property.get_value(targets_[index].cache->instance);
}

const Type& PropertyDataModel::GetValueType() const {
    return property_cache_.property_type;
}

const std::string& PropertyDataModel::GetPropertyName() const {
    return property_cache_.property_name;
}

const std::string& PropertyDataModel::GetPropertyNameStr() const {
    return property_cache_.property_name_str;
}

bool PropertyDataModel::IsRuntimePropertyBlockedForTarget(std::size_t index, std::string* out_reason) const {
    if (!IsTargetRuntime(index) || index >= targets_.size() || targets_[index].cache == nullptr) {
        return false;
    }

    const Object* object = targets_[index].cache->object;
    if (object == nullptr) {
        return false;
    }

    if (Editor* editor = Editor::GetInstanceOrNull();
        editor != nullptr && editor->IsScenePlaySessionRunning() && !editor->IsRuntimeObject(object)) {
        if (out_reason != nullptr) {
            *out_reason = "Shared asset is read-only during Play Mode to avoid mutating the edited scene.";
        }
        return true;
    }

    if (const auto* resource = Object::PointerCastTo<Resource>(const_cast<Object*>(object));
        resource != nullptr &&
        !resource->CanWriteRuntimeProperty(resource->GetType().get_property(property_cache_.property_name))) {
        if (out_reason != nullptr) {
            *out_reason = "This property is read-only during Play Mode because its setter may modify a shared asset.";
        }
        return true;
    }

    return false;
}

bool PropertyDataModel::IsRuntimePropertyBlocked(std::string* out_reason) const {
    return IsRuntimePropertyBlockedForTarget(0, out_reason);
}

bool PropertyDataModel::IsTargetReadOnly(std::size_t index, std::string* out_reason) const {
    if (index >= targets_.size() || targets_[index].cache == nullptr) {
        return true;
    }
    if (property_cache_.property_readonly || targets_[index].property.is_readonly() || force_read_only_) {
        if (out_reason != nullptr && force_read_only_ && !force_read_only_reason_.empty()) {
            *out_reason = force_read_only_reason_;
        }
        return true;
    }

    if (IsTargetRuntime(index)) {
        return IsRuntimePropertyBlockedForTarget(index, out_reason);
    }

    const Object* object = targets_[index].cache->object;
    const Node* node = object != nullptr ? Object::PointerCastTo<Node>(object) : nullptr;
    if (node == nullptr) {
        return false;
    }

    Editor* editor = Editor::GetInstanceOrNull();
    const Node* scene_root = editor != nullptr ? editor->GetEditedSceneRoot() : nullptr;
    if (property_cache_.property_name == "name" &&
        Node::IsInheritedSceneInstanceNode(node, scene_root)) {
        if (out_reason != nullptr) {
            *out_reason = "Inherited node name is read-only inside a scene instance.";
        }
        return true;
    }

    std::string edit_reason;
    if (!node->CanEditProperty(property_cache_.property_name, &edit_reason)) {
        if (out_reason != nullptr) {
            *out_reason = std::move(edit_reason);
        }
        return true;
    }
    return false;
}

std::size_t PropertyDataModel::GetWritableTargetCount() const {
    if (GetDisplayUnit().has_conflict) {
        return 0;
    }
    std::size_t count = 0;
    for (std::size_t i = 0; i < targets_.size(); ++i) {
        if (!IsTargetReadOnly(i)) {
            ++count;
        }
    }
    return count;
}

std::size_t PropertyDataModel::GetEditableBaselineTargetIndex() const {
    for (std::size_t i = 0; i < targets_.size(); ++i) {
        if (!IsTargetReadOnly(i)) {
            return i;
        }
    }
    return 0;
}

bool PropertyDataModel::HasMixedValues() const {
    if (targets_.size() <= 1) {
        return false;
    }
    const Variant first = GetValueForTarget(0);
    for (std::size_t i = 1; i < targets_.size(); ++i) {
        if (!PropertyValuesEquivalent(first, GetValueForTarget(i))) {
            return true;
        }
    }
    return false;
}

bool PropertyDataModel::HasMixedVectorComponent(int axis) const {
    if (targets_.size() <= 1) {
        return false;
    }
    double first_comp = 0.0;
    if (!ExtractVectorComponentDouble(GetValueForTarget(0), axis, &first_comp)) {
        return HasMixedValues();
    }
    for (std::size_t i = 1; i < targets_.size(); ++i) {
        double other_comp = 0.0;
        if (!ExtractVectorComponentDouble(GetValueForTarget(i), axis, &other_comp) ||
            std::abs(first_comp - other_comp) > 1.0e-5) {
            return true;
        }
    }
    return false;
}

bool PropertyDataModel::IsPropertyReadOnly() const {
    if (GetDisplayUnit().has_conflict) {
        return true;
    }
    if (targets_.size() <= 1) {
        return IsTargetReadOnly(0);
    }
    return GetWritableTargetCount() == 0;
}

const PropertyInfo& PropertyDataModel::GetPropertyInfo() const {
    return property_cache_.property_info;
}

const std::string& PropertyDataModel::GetPropertyToolTipStr() const {
    return property_cache_.tool_tip_str;
}

const std::string& PropertyDataModel::GetPropertyGroup() const {
    return property_cache_.property_info.group;
}

bool PropertyDataModel::IsPropertyGroupDefaultOpen() const {
    return property_cache_.property_info.group_default_open;
}

bool PropertyDataModel::EvaluateCondition(const Instance& instance, const PropertyCondition& condition) {
    if (!instance.is_valid() || condition.property.empty()) {
        return false;
    }

    const Type derived_type = instance.get_derived_type().get_raw_type();
    if (!derived_type.is_valid()) {
        return false;
    }

    const Property prop = derived_type.get_property(condition.property);
    if (!prop.is_valid()) {
        return false;
    }

    const Variant actual = prop.get_value(instance);
    if (condition.op == PropertyCondition::Op::IsValidRef ||
        condition.op == PropertyCondition::Op::IsNullRef) {
        bool valid_ref = false;
        if (actual.is_valid()) {
            const Type actual_type = actual.get_type();
            if (actual_type.is_wrapper() &&
                actual_type.get_wrapper_holder_type() == WrapperHolderType::Ref &&
                actual.can_convert<Ref<Resource>>()) {
                valid_ref = actual.convert<Ref<Resource>>().IsValid();
            } else if (actual_type.is_pointer()) {
                valid_ref = actual.get_value<void*>() != nullptr;
            }
        }
        return condition.op == PropertyCondition::Op::IsValidRef ? valid_ref : !valid_ref;
    }

    auto matches_expected = [&](const Variant& expected) -> bool {
        if (PropertyValuesEquivalent(actual, expected)) {
            return true;
        }
        if (actual.is_valid() && expected.is_valid() && actual.get_type().is_enumeration()) {
            if (expected.get_type() == Type::get<std::string>()) {
                return actual.to_string() == expected.get_value<std::string>();
            }
            if (expected.get_type().is_enumeration() &&
                expected.get_type() == actual.get_type()) {
                return actual.to_string() == expected.to_string();
            }
        }
        return false;
    };

    switch (condition.op) {
        case PropertyCondition::Op::Equals:
            return !condition.values.empty() && matches_expected(condition.values.front());
        case PropertyCondition::Op::NotEquals:
            return !condition.values.empty() && !matches_expected(condition.values.front());
        case PropertyCondition::Op::In:
            for (const auto& candidate : condition.values) {
                if (matches_expected(candidate)) {
                    return true;
                }
            }
            return false;
        case PropertyCondition::Op::NotIn:
            for (const auto& candidate : condition.values) {
                if (matches_expected(candidate)) {
                    return false;
                }
            }
            return true;
        case PropertyCondition::Op::IsValidRef:
        case PropertyCondition::Op::IsNullRef:
            break;
    }
    return false;
}

bool PropertyDataModel::EvaluateVisibleWhen(const Instance& instance, const PropertyInfo& info) {
    for (const auto& condition : info.visible_when) {
        if (!EvaluateCondition(instance, condition)) {
            return false;
        }
    }
    return true;
}

PropertyDisplayUnit PropertyDataModel::ResolveDisplayUnit(const Instance& instance, const PropertyInfo& info) {
    PropertyDisplayUnit resolved;
    resolved.unit = info.unit;
    resolved.radians_as_degrees = info.radians_as_degrees;

    for (const auto& rule : info.unit_rules) {
        bool all_match = true;
        for (const auto& cond : rule.when) {
            if (!EvaluateCondition(instance, cond)) {
                all_match = false;
                break;
            }
        }
        if (all_match) {
            resolved.unit = rule.unit;
            resolved.radians_as_degrees = rule.radians_as_degrees;
            return resolved;
        }
    }
    return resolved;
}

bool PropertyDataModel::IsConditionallyVisible() const {
    for (const auto& target : targets_) {
        if (target.cache == nullptr) {
            continue;
        }
        if (!EvaluateVisibleWhen(target.cache->instance, property_cache_.property_info)) {
            return false;
        }
    }
    return true;
}

PropertyDisplayUnit PropertyDataModel::GetDisplayUnit() const {
    if (targets_.empty()) {
        return ResolveDisplayUnit(variant_cache_.instance, property_cache_.property_info);
    }
    PropertyDisplayUnit first = ResolveDisplayUnit(
            targets_.front().cache->instance, property_cache_.property_info);
    for (std::size_t i = 1; i < targets_.size(); ++i) {
        if (targets_[i].cache == nullptr) {
            continue;
        }
        const PropertyDisplayUnit other = ResolveDisplayUnit(
                targets_[i].cache->instance, property_cache_.property_info);
        if (other.unit != first.unit || other.radians_as_degrees != first.radians_as_degrees) {
            first.has_conflict = true;
            const std::string lhs_label = first.unit.empty() ? "raw" : first.unit;
            const std::string rhs_label = other.unit.empty() ? "raw" : other.unit;
            first.conflict_reason = fmt::format(
                    "Mixed units across selected nodes ({} / {})", lhs_label, rhs_label);
            return first;
        }
    }
    return first;
}

double PropertyDataModel::ToDisplayScalar(double stored_value) const {
    if (!std::isfinite(stored_value)) {
        return stored_value;
    }
    const PropertyDisplayUnit display_unit = GetDisplayUnit();
    if (display_unit.radians_as_degrees) {
        return stored_value * (180.0 / 3.14159265358979323846);
    }
    return stored_value;
}

bool PropertyDataModel::FromDisplayScalar(double display_value, double* out_stored) const {
    if (!std::isfinite(display_value)) {
        return false;
    }
    const PropertyDisplayUnit display_unit = GetDisplayUnit();
    if (display_unit.has_conflict) {
        return false;
    }
    const double stored = display_unit.radians_as_degrees
            ? display_value * (3.14159265358979323846 / 180.0)
            : display_value;
    if (!std::isfinite(stored)) {
        return false;
    }
    if (out_stored != nullptr) {
        *out_stored = stored;
    }
    return true;
}

bool PropertyDataModel::ValidatePropertyValueForObject(
        Object* object,
        const std::string& property_name,
        const Variant& input_value,
        Variant* out_accepted) {
    if (object == nullptr || !input_value.is_valid()) {
        return false;
    }

    const Type property_type = object->GetPropertyType(property_name);
    Variant candidate;
    if (!ConvertVariantForTargetType(input_value, property_type, &candidate)) {
        return false;
    }

    Variant accepted = candidate;
    if (!object->ValidatePropertyValue(property_name, candidate, &accepted)) {
        return false;
    }
    if (!accepted.is_valid()) {
        accepted = candidate;
    }
    if (!ConvertVariantForTargetType(accepted, property_type, &accepted)) {
        return false;
    }

    if (out_accepted != nullptr) {
        *out_accepted = std::move(accepted);
    }
    return true;
}

Variant PropertyDataModel::CreateDefaultVariantForType(const Type& type) {
    if (!type.is_valid()) {
        return {};
    }
    if (type == Type::get<bool>()) {
        return Variant(false);
    }
    if (type == Type::get<std::int8_t>()) {
        return Variant(static_cast<std::int8_t>(0));
    }
    if (type == Type::get<std::int16_t>()) {
        return Variant(static_cast<std::int16_t>(0));
    }
    if (type == Type::get<std::int32_t>()) {
        return Variant(static_cast<std::int32_t>(0));
    }
    if (type == Type::get<std::int64_t>()) {
        return Variant(static_cast<std::int64_t>(0));
    }
    if (type == Type::get<std::uint8_t>()) {
        return Variant(static_cast<std::uint8_t>(0));
    }
    if (type == Type::get<std::uint16_t>()) {
        return Variant(static_cast<std::uint16_t>(0));
    }
    if (type == Type::get<std::uint32_t>()) {
        return Variant(static_cast<std::uint32_t>(0));
    }
    if (type == Type::get<std::uint64_t>()) {
        return Variant(static_cast<std::uint64_t>(0));
    }
    if (type == Type::get<float>()) {
        return Variant(0.0f);
    }
    if (type == Type::get<double>()) {
        return Variant(0.0);
    }
    if (type == Type::get<std::string>()) {
        return Variant(std::string());
    }
    if (type == Type::get<NodePath>()) {
        return Variant(NodePath());
    }
    if (type == Type::get<Color>()) {
        return Variant(Color(1.0f, 1.0f, 1.0f, 1.0f));
    }
    if (type == Type::get<Vector2i>()) {
        return Variant(Vector2i(0, 0));
    }
    if (type == Type::get<Vector2f>()) {
        return Variant(Vector2f(0.0f, 0.0f));
    }
    if (type == Type::get<Vector2d>()) {
        return Variant(Vector2d(0.0, 0.0));
    }
    if (type == Type::get<Vector3i>()) {
        return Variant(Vector3i(0, 0, 0));
    }
    if (type == Type::get<Vector3f>()) {
        return Variant(Vector3f(0.0f, 0.0f, 0.0f));
    }
    if (type == Type::get<Vector3d>()) {
        return Variant(Vector3d(0.0, 0.0, 0.0));
    }
    if (type == Type::get<Vector4i>()) {
        return Variant(Vector4i(0, 0, 0, 0));
    }
    if (type == Type::get<Vector4f>()) {
        return Variant(Vector4f(0.0f, 0.0f, 0.0f, 0.0f));
    }
    if (type == Type::get<Vector4d>()) {
        return Variant(Vector4d(0.0, 0.0, 0.0, 0.0));
    }
    if (type == Type::get<Quaternionf>()) {
        return Variant(Quaternionf::Identity());
    }
    if (type == Type::get<Quaterniond>()) {
        return Variant(Quaterniond::Identity());
    }
    if (type.is_enumeration()) {
        const auto enumeration = type.get_enumeration();
        const auto values = enumeration.get_values();
        if (!values.empty()) {
            return *values.begin();
        }
    }
    if (type.is_wrapper() && type.get_wrapper_holder_type() == WrapperHolderType::Ref) {
        Variant empty_ref(Ref<Resource>{});
        if (empty_ref.get_type() == type || empty_ref.convert(type)) {
            return empty_ref;
        }
    }
    Variant created = type.create();
    if (created.is_valid()) {
        return created;
    }
    return {};
}

bool PropertyDataModel::AreVariantsEquivalent(const Variant& left, const Variant& right) {
    return PropertyValuesEquivalent(left, right);
}

std::unordered_map<std::string, Variant> PropertyDataModel::CollectDefaultPropertyValues(const Type& type) {
    std::unordered_map<std::string, Variant> defaults;
    if (!type.is_valid()) {
        return defaults;
    }

    Variant proto = type.create();
    if (!proto.is_valid()) {
        return defaults;
    }

    bool is_ref_counted = false;
    RefCounted* rc = proto.convert<RefCounted*>(&is_ref_counted);
    Ref<RefCounted> rc_guard;
    Object* raw_obj = nullptr;
    if (is_ref_counted && rc != nullptr) {
        rc_guard = Ref<RefCounted>(rc);
        raw_obj = rc;
    } else {
        bool is_object = false;
        raw_obj = proto.convert<Object*>(&is_object);
        if (!is_object) {
            raw_obj = nullptr;
        }
    }

    const Instance proto_instance = raw_obj != nullptr ? Instance(raw_obj) : Instance(proto);
    for (const auto& prop : type.get_properties()) {
        if (prop.is_readonly()) {
            continue;
        }
        const std::string prop_name = prop.get_name().to_string();
        if (prop_name == "name" || prop_name == "scene_instance") {
            continue;
        }
        Variant value = prop.get_value(proto_instance);
        if (value.is_valid()) {
            defaults.emplace(prop_name, std::move(value));
        }
    }

    if (raw_obj != nullptr && !rc_guard.IsValid()) {
        Object::Delete(raw_obj);
    }
    return defaults;
}

std::string PropertyDataModel::FormatVariantPreview(const Variant& value, std::size_t max_chars) {
    if (!value.is_valid()) {
        return "<unset>";
    }

    const Type type = value.get_type();
    if (type == Type::get<bool>()) {
        return value.get_value<bool>() ? "true" : "false";
    }
    if (type == Type::get<double>()) {
        return fmt::format("{:.4g}", value.get_value<double>());
    }
    if (type == Type::get<float>()) {
        return fmt::format("{:.4g}", value.get_value<float>());
    }
    if (type == Type::get<std::string>()) {
        return TruncatePreview("\"" + value.get_value<std::string>() + "\"", max_chars);
    }
    if (type == Type::get<Vector2>()) {
        const auto v = value.get_value<Vector2>();
        return fmt::format("({:.3g}, {:.3g})", v.x(), v.y());
    }
    if (type == Type::get<Vector3>()) {
        const auto v = value.get_value<Vector3>();
        return fmt::format("({:.3g}, {:.3g}, {:.3g})", v.x(), v.y(), v.z());
    }
    if (type == Type::get<Vector4>()) {
        const auto v = value.get_value<Vector4>();
        return fmt::format("({:.3g}, {:.3g}, {:.3g}, {:.3g})", v.x(), v.y(), v.z(), v.w());
    }
    if (type == Type::get<Color>()) {
        const auto c = value.get_value<Color>();
        return fmt::format("rgba({:.2f}, {:.2f}, {:.2f}, {:.2f})",
                           c.red(), c.green(), c.blue(), c.alpha());
    }
    if (type.get_wrapper_holder_type() == WrapperHolderType::Ref && value.can_convert<Ref<Resource>>()) {
        const Ref<Resource> res = value.convert<Ref<Resource>>();
        if (!res.IsValid()) {
            return "<empty>";
        }
        std::string label = res->GetType().get_name().to_string();
        if (!res->GetPath().empty()) {
            label += " (" + res->GetPath() + ")";
        } else if (!res->GetUniqueId().empty()) {
            label += " (#" + res->GetUniqueId() + ")";
        }
        return TruncatePreview(std::move(label), max_chars);
    }
    if (value.is_sequential_container()) {
        auto view = value.create_sequential_view();
        if (view.is_valid()) {
            const std::size_t count = view.get_size();
            const Type elem_type = view.get_value_type();
            std::string preview = "[";
            const std::size_t shown = std::min<std::size_t>(count, 4);
            for (std::size_t i = 0; i < shown; ++i) {
                if (i > 0) {
                    preview += ", ";
                }
                const Variant item = UnwrapContainerItem(view.get_value(i), elem_type);
                preview += FormatVariantPreview(item, 20);
            }
            if (count > shown) {
                preview += ", ...";
            }
            preview += fmt::format("] ({} items)", count);
            return TruncatePreview(std::move(preview), max_chars);
        }
    }
    if (value.is_associative_container()) {
        auto view = value.create_associative_view();
        if (view.is_valid()) {
            const std::size_t count = view.get_size();
            const Type key_type = view.get_key_type();
            const Type val_type = view.get_value_type();
            constexpr std::size_t kPreviewLimit = 3;
            std::vector<std::string> formatted;
            formatted.reserve(std::min(count, kPreviewLimit));
            const auto selected_iters = SelectAssociativePageIterators(view, key_type, 0, kPreviewLimit);
            for (const auto& it : selected_iters) {
                const Variant key = UnwrapContainerItem(it.get_key(), key_type);
                if (view.is_key_only_type()) {
                    formatted.push_back(FormatVariantPreview(key, 20));
                } else {
                    const Variant val = UnwrapContainerItem(it.get_value(), val_type);
                    formatted.push_back(FormatVariantPreview(key, 16) + ": " + FormatVariantPreview(val, 20));
                }
            }
            std::string preview = "{";
            const std::size_t shown = formatted.size();
            for (std::size_t i = 0; i < shown; ++i) {
                if (i > 0) {
                    preview += ", ";
                }
                preview += formatted[i];
            }
            if (count > shown) {
                preview += ", ...";
            }
            preview += fmt::format("}} ({} {})", count, view.is_key_only_type() ? "keys" : "entries");
            return TruncatePreview(std::move(preview), max_chars);
        }
    }

    std::string text = value.to_string();
    if (text.empty()) {
        text = "<" + type.get_name().to_string() + ">";
    }
    return TruncatePreview(std::move(text), max_chars);
}

bool PropertyDataModel::TryGetDefaultValueForTarget(std::size_t index, Variant* out_value) const {
    if (out_value != nullptr) {
        *out_value = Variant();
    }
    if (index >= targets_.size() || targets_[index].cache == nullptr) {
        return false;
    }
    if (property_cache_.property_name == "name" || property_cache_.property_name == "scene_instance") {
        return false;
    }
    const auto* defaults_map = targets_[index].default_values;
    if (defaults_map != nullptr) {
        const auto it = defaults_map->find(property_cache_.property_name);
        if (it == defaults_map->end() || !it->second.is_valid()) {
            return false;
        }
        if (out_value != nullptr) {
            *out_value = it->second;
        }
        return true;
    }

    if (index == 0) {
        if (!computed_fallback_default_) {
            computed_fallback_default_ = true;
            auto defaults = CollectDefaultPropertyValues(targets_[0].cache->type);
            if (const auto it = defaults.find(property_cache_.property_name); it != defaults.end()) {
                fallback_default_value_ = std::move(it->second);
            }
        }
        if (!fallback_default_value_.is_valid()) {
            return false;
        }
        if (out_value != nullptr) {
            *out_value = fallback_default_value_;
        }
        return true;
    }

    auto defaults = CollectDefaultPropertyValues(targets_[index].cache->type);
    const auto it = defaults.find(property_cache_.property_name);
    if (it == defaults.end() || !it->second.is_valid()) {
        return false;
    }
    if (out_value != nullptr) {
        *out_value = it->second;
    }
    return true;
}

bool PropertyDataModel::TryGetDefaultValue(Variant* out_value) const {
    return TryGetDefaultValueForTarget(0, out_value);
}

PropertyProvenanceInfo PropertyDataModel::GetProvenanceInfoForTarget(std::size_t index) const {
    PropertyProvenanceInfo info;
    if (property_cache_.property_name == "name" || index >= targets_.size() || targets_[index].cache == nullptr) {
        return info;
    }

    Object* object = targets_[index].cache->object;
    Node* node = object != nullptr ? Object::PointerCastTo<Node>(object) : nullptr;
    Editor* editor = Editor::GetInstanceOrNull();
    info.is_runtime_node = IsTargetRuntime(index);

    info.has_default_value = TryGetDefaultValueForTarget(index, &info.default_value);
    const Variant current_value = GetValueForTarget(index);

    std::string readonly_reason;
    const bool editable = !IsTargetReadOnly(index, &readonly_reason);
    info.writable_target_count = editable ? 1 : 0;
    info.readonly_target_count = editable ? 0 : 1;
    if (!editable && !readonly_reason.empty()) {
        info.disabled_reason = std::move(readonly_reason);
    }

    const Node* scene_root = editor != nullptr ? editor->GetEditedSceneRoot() : nullptr;
    SceneInstanceOverrideTarget override_target;
    if (node != nullptr && !info.is_runtime_node && !property_cache_.property_readonly) {
        USING_ENUM_BITWISE_OPERATORS;
        if (static_cast<bool>(property_cache_.property_info.usage & PropertyUsageFlags::Storage) &&
            property_cache_.property_info.instance_overridable) {
            override_target = Node::ResolvePropertyOverrideTarget(node, scene_root);
        }
    }

    if (override_target.IsValid()) {
        info.is_scene_instance_property = true;
        info.has_inherited_value = override_target.instance_root->TryGetInheritedProperty(
                override_target.target_path,
                property_cache_.property_name,
                &info.inherited_value);

        PropertyOverride record;
        if (override_target.instance_root->TryGetPropertyOverrideRecord(
                    override_target.target_path,
                    property_cache_.property_name,
                    &record)) {
            if (record.status == PropertyOverrideStatus::Applied) {
                info.provenance = PropertyProvenance::AuthoredOverride;
                info.can_revert_to_source = editable;
                info.can_reset_to_default =
                        editable &&
                        info.has_default_value &&
                        !PropertyValuesEquivalent(current_value, info.default_value);
                return info;
            }
            if (record.status == PropertyOverrideStatus::Rejected) {
                info.provenance = PropertyProvenance::RejectedOverride;
                info.rejected_value = record.value;
                if (record.value.is_valid()) {
                    info.rejected_value_preview = FormatVariantPreview(record.value);
                } else if (record.raw_json.has_value()) {
                    const std::string dumped = record.raw_json->dump();
                    info.rejected_value_preview =
                            dumped.size() > 64 ? dumped.substr(0, 61) + "..." : dumped;
                }
                info.can_revert_to_source = !property_cache_.property_readonly && !force_read_only_;
                info.can_reset_to_default =
                        editable &&
                        info.has_default_value &&
                        !PropertyValuesEquivalent(current_value, info.default_value);
                return info;
            }
        }

        const bool inherited_differs_from_default =
                info.has_default_value &&
                ((info.has_inherited_value && !PropertyValuesEquivalent(info.inherited_value, info.default_value)) ||
                 (!info.has_inherited_value && !PropertyValuesEquivalent(current_value, info.default_value)));
        info.provenance = inherited_differs_from_default
                ? PropertyProvenance::InheritedValue
                : PropertyProvenance::ClassDefault;
        info.can_revert_to_source = false;
        info.can_reset_to_default =
                editable &&
                info.has_default_value &&
                !PropertyValuesEquivalent(current_value, info.default_value);
        return info;
    }

    if (info.has_default_value && !PropertyValuesEquivalent(current_value, info.default_value)) {
        info.provenance = PropertyProvenance::ModifiedFromDefault;
        info.can_reset_to_default = !info.is_runtime_node && editable;
    } else {
        info.provenance = PropertyProvenance::ClassDefault;
        info.can_reset_to_default = false;
    }
    return info;
}

PropertyProvenanceInfo PropertyDataModel::GetProvenanceInfo() const {
    if (targets_.size() <= 1) {
        return GetProvenanceInfoForTarget(0);
    }

    PropertyProvenanceInfo agg;
    agg.total_target_count = targets_.size();
    agg.writable_target_count = 0;
    agg.readonly_target_count = 0;
    agg.is_mixed_value = HasMixedValues();
    agg.is_runtime_node = true;

    const PropertyDisplayUnit unit_info = GetDisplayUnit();
    bool any_rejected = false;
    bool any_authored = false;
    bool any_inherited = false;
    bool any_modified = false;
    std::string first_readonly_reason;

    for (std::size_t i = 0; i < targets_.size(); ++i) {
        const PropertyProvenanceInfo item = GetProvenanceInfoForTarget(i);
        agg.is_runtime_node = agg.is_runtime_node && item.is_runtime_node;
        agg.is_scene_instance_property = agg.is_scene_instance_property || item.is_scene_instance_property;
        agg.writable_target_count += item.writable_target_count;
        agg.readonly_target_count += item.readonly_target_count;
        if (!item.disabled_reason.empty() && first_readonly_reason.empty()) {
            first_readonly_reason = item.disabled_reason;
        }
        if (item.can_revert_to_source) {
            agg.can_revert_to_source = true;
        }
        if (item.can_reset_to_default) {
            agg.can_reset_to_default = true;
        }
        if (!agg.has_default_value && item.has_default_value) {
            agg.has_default_value = true;
            agg.default_value = item.default_value;
        }
        if (!agg.has_inherited_value && item.has_inherited_value) {
            agg.has_inherited_value = true;
            agg.inherited_value = item.inherited_value;
        }
        switch (item.provenance) {
            case PropertyProvenance::RejectedOverride: any_rejected = true; break;
            case PropertyProvenance::AuthoredOverride: any_authored = true; break;
            case PropertyProvenance::InheritedValue: any_inherited = true; break;
            case PropertyProvenance::ModifiedFromDefault: any_modified = true; break;
            case PropertyProvenance::ClassDefault: break;
        }
    }

    if (any_rejected) {
        agg.provenance = PropertyProvenance::RejectedOverride;
    } else if (any_authored) {
        agg.provenance = PropertyProvenance::AuthoredOverride;
    } else if (any_inherited) {
        agg.provenance = PropertyProvenance::InheritedValue;
    } else if (any_modified) {
        agg.provenance = PropertyProvenance::ModifiedFromDefault;
    } else {
        agg.provenance = PropertyProvenance::ClassDefault;
    }

    if (unit_info.has_conflict) {
        agg.writable_target_count = 0;
        agg.readonly_target_count = agg.total_target_count;
        agg.can_revert_to_source = false;
        agg.can_reset_to_default = false;
        agg.disabled_reason = unit_info.conflict_reason;
    } else if (agg.writable_target_count == 0) {
        agg.disabled_reason = first_readonly_reason.empty()
                ? "All selected nodes are read-only for this property."
                : first_readonly_reason;
    } else if (agg.readonly_target_count > 0) {
        agg.multi_edit_summary = fmt::format(
                "Will modify {}/{} nodes ({} read-only)",
                agg.writable_target_count,
                agg.total_target_count,
                agg.readonly_target_count);
    }
    return agg;
}

bool PropertyDataModel::RevertToSource() {
    if (targets_.size() <= 1) {
        const PropertyProvenanceInfo info = GetProvenanceInfoForTarget(0);
        if (info.is_runtime_node || !info.is_scene_instance_property || !info.can_revert_to_source) {
            return false;
        }
        Object* object = GetTargetObject(0);
        Node* node = object != nullptr ? Object::PointerCastTo<Node>(object) : nullptr;
        if (node == nullptr) {
            return false;
        }
        Editor* editor = Editor::GetInstanceOrNull();
        const Node* scene_root = editor != nullptr ? editor->GetEditedSceneRoot() : nullptr;
        const SceneInstanceOverrideTarget override_target = Node::ResolvePropertyOverrideTarget(node, scene_root);
        if (!override_target.IsValid()) {
            return false;
        }
        if (editor != nullptr) {
            auto* context = editor->GetEngineContext();
            return context != nullptr &&
                   context->ExecuteSceneCommand(std::make_unique<ClearPropertyOverrideCommand>(
                           override_target.instance_root->GetInstanceId(),
                           override_target.target_path,
                           property_cache_.property_name));
        }
        return override_target.instance_root->ClearPropertyOverride(
                override_target.target_path,
                property_cache_.property_name);
    }

    Editor* editor = Editor::GetInstanceOrNull();
    const Node* scene_root = editor != nullptr ? editor->GetEditedSceneRoot() : nullptr;
    std::vector<SceneInstanceOverrideTarget> revert_targets;
    for (std::size_t i = 0; i < targets_.size(); ++i) {
        const PropertyProvenanceInfo item = GetProvenanceInfoForTarget(i);
        if (item.is_runtime_node || !item.is_scene_instance_property || !item.can_revert_to_source) {
            continue;
        }
        Node* node = Object::PointerCastTo<Node>(GetTargetObject(i));
        if (node == nullptr) {
            continue;
        }
        const SceneInstanceOverrideTarget resolved = Node::ResolvePropertyOverrideTarget(node, scene_root);
        if (resolved.IsValid()) {
            revert_targets.push_back(resolved);
        }
    }
    if (revert_targets.empty()) {
        return false;
    }

    std::vector<std::unique_ptr<SceneCommand>> commands;
    commands.reserve(revert_targets.size());
    for (const auto& target : revert_targets) {
        commands.push_back(std::make_unique<ClearPropertyOverrideCommand>(
                target.instance_root->GetInstanceId(),
                target.target_path,
                property_cache_.property_name));
    }

    if (editor != nullptr) {
        EngineContext* context = editor->GetEngineContext();
        if (context == nullptr) {
            return false;
        }
        if (commands.size() == 1) {
            return context->ExecuteSceneCommand(std::move(commands.front()));
        }
        return context->ExecuteSceneCommand(std::make_unique<CompoundSceneCommand>(
                fmt::format("Revert {} ({} nodes)", property_cache_.property_name, revert_targets.size()),
                std::move(commands),
                false,
                0));
    }

    if (commands.size() == 1) {
        return commands.front()->Do();
    }
    CompoundSceneCommand batch(
            fmt::format("Revert {} ({} nodes)", property_cache_.property_name, revert_targets.size()),
            std::move(commands),
            false,
            0);
    return batch.Do();
}

bool PropertyDataModel::ResetToDefault() {
    if (targets_.size() <= 1) {
        const PropertyProvenanceInfo info = GetProvenanceInfoForTarget(0);
        if (info.is_runtime_node || !info.can_reset_to_default || !info.has_default_value) {
            return false;
        }
        return SetValue(info.default_value, false, 0);
    }

    std::vector<std::pair<std::size_t, Variant>> resets;
    for (std::size_t i = 0; i < targets_.size(); ++i) {
        const PropertyProvenanceInfo item = GetProvenanceInfoForTarget(i);
        if (!item.is_runtime_node && item.can_reset_to_default && item.has_default_value) {
            resets.emplace_back(i, item.default_value);
        }
    }
    if (resets.empty()) {
        return false;
    }

    return ApplyPerTargetValues(
            [&](std::size_t target_index, Variant* out_val) -> PropertyTargetApplyDecision {
                for (const auto& [idx, def_val] : resets) {
                    if (idx == target_index) {
                        *out_val = def_val;
                        return PropertyTargetApplyDecision::Write;
                    }
                }
                return PropertyTargetApplyDecision::Skip;
            },
            fmt::format("Reset {} ({} nodes)", property_cache_.property_name, targets_.size()),
            false,
            0);
}

bool PropertyDataModel::ApplyPerTargetValues(
        const std::function<PropertyTargetApplyDecision(std::size_t, Variant*)>& value_builder,
        const std::string& transaction_name,
        bool allow_merge,
        std::uint64_t merge_group_id) {
    if (force_read_only_ || GetDisplayUnit().has_conflict || targets_.empty()) {
        return false;
    }

    struct PreparedTarget {
        std::size_t index{0};
        Object* object{nullptr};
        Node* node{nullptr};
        bool runtime_target{false};
        Variant accepted_value;
    };

    std::vector<PreparedTarget> prepared;
    prepared.reserve(targets_.size());
    bool any_runtime = false;
    bool any_authoring = false;

    for (std::size_t i = 0; i < targets_.size(); ++i) {
        if (IsTargetReadOnly(i)) {
            continue;
        }
        Object* object = GetTargetObject(i);
        if (object == nullptr) {
            return false;
        }
        Variant candidate;
        const PropertyTargetApplyDecision decision = value_builder(i, &candidate);
        if (decision == PropertyTargetApplyDecision::Skip) {
            continue;
        }
        if (decision == PropertyTargetApplyDecision::Abort || !candidate.is_valid()) {
            return false;
        }
        Variant accepted;
        if (!ValidatePropertyValueForObject(object, property_cache_.property_name, candidate, &accepted)) {
            return false;
        }
        const bool is_rt = IsTargetRuntime(i);
        any_runtime = any_runtime || is_rt;
        any_authoring = any_authoring || !is_rt;
        prepared.push_back({i, object, Object::PointerCastTo<Node>(object), is_rt, std::move(accepted)});
    }

    if (prepared.empty()) {
        return false;
    }
    if (any_runtime && any_authoring) {
        return false;
    }

    Editor* editor = Editor::GetInstanceOrNull();

    // Runtime direct path with full atomic rollback including dependent properties.
    if (any_runtime) {
        struct AppliedDirectBackup {
            Object* object{nullptr};
            Node* node{nullptr};
            Variant old_value;
            std::unique_ptr<NodePropertyUndoState> undo_state;
        };
        std::vector<AppliedDirectBackup> backups;
        backups.reserve(prepared.size());

        auto restore_backup = [&](const AppliedDirectBackup& b) {
            if (b.object != nullptr) {
                b.object->Set(property_cache_.property_name, b.old_value);
            }
            if (b.node != nullptr && b.undo_state != nullptr) {
                b.node->RestorePropertyUndoState(property_cache_.property_name, *b.undo_state);
            }
        };

        auto rollback_all = [&]() {
            for (std::size_t k = backups.size(); k > 0; --k) {
                restore_backup(backups[k - 1]);
            }
        };

        for (const auto& entry : prepared) {
            AppliedDirectBackup backup;
            backup.object = entry.object;
            backup.node = entry.node;
            backup.old_value = entry.object->Get(property_cache_.property_name);
            if (entry.node != nullptr) {
                backup.undo_state = entry.node->CapturePropertyUndoState(property_cache_.property_name);
            }

            if (!Node::ApplyValidatedPropertyValue(
                        entry.object, property_cache_.property_name, entry.accepted_value)) {
                restore_backup(backup);
                rollback_all();
                return false;
            }
            backups.push_back(std::move(backup));
        }
        return true;
    }

    // Headless authoring path without an Editor instance: reuse SetObjectPropertyCommand
    // so scene-instance overrides and dependent-property undo/rollback stay exact.
    if (editor == nullptr) {
        std::vector<std::unique_ptr<SetObjectPropertyCommand>> cmds;
        cmds.reserve(prepared.size());
        for (auto& entry : prepared) {
            auto cmd = std::make_unique<SetObjectPropertyCommand>(
                    entry.object->GetInstanceId(),
                    property_cache_.property_name,
                    std::move(entry.accepted_value),
                    false,
                    0);
            if (!cmd->Do()) {
                for (std::size_t k = cmds.size(); k > 0; --k) {
                    cmds[k - 1]->Rollback();
                }
                return false;
            }
            cmds.push_back(std::move(cmd));
        }
        return true;
    }

    EngineContext* context = editor->GetEngineContext();
    if (context == nullptr) {
        return false;
    }

    if (prepared.size() == 1 && !IsMultiTarget()) {
        return context->ExecuteSceneCommand(std::make_unique<SetObjectPropertyCommand>(
                prepared.front().object->GetInstanceId(),
                property_cache_.property_name,
                std::move(prepared.front().accepted_value),
                allow_merge,
                merge_group_id));
    }

    std::vector<std::unique_ptr<SceneCommand>> commands;
    commands.reserve(prepared.size());
    for (auto& entry : prepared) {
        commands.push_back(std::make_unique<SetObjectPropertyCommand>(
                entry.object->GetInstanceId(),
                property_cache_.property_name,
                std::move(entry.accepted_value),
                allow_merge,
                merge_group_id));
    }
    return context->ExecuteSceneCommand(std::make_unique<CompoundSceneCommand>(
            transaction_name,
            std::move(commands),
            allow_merge,
            merge_group_id));
}

bool PropertyDataModel::SetValue(Variant new_value, bool allow_merge, std::uint64_t merge_group_id) {
    if (force_read_only_ || GetDisplayUnit().has_conflict) {
        return false;
    }

    if (IsMultiTarget()) {
        return ApplyPerTargetValues(
                [&](std::size_t, Variant* out_value) -> PropertyTargetApplyDecision {
                    *out_value = new_value;
                    return PropertyTargetApplyDecision::Write;
                },
                fmt::format("Set {} ({} nodes)", property_cache_.property_name, targets_.size()),
                allow_merge,
                merge_group_id);
    }

    Object* object = variant_cache_.object;
    Node* node = object != nullptr ? Object::PointerCastTo<Node>(object) : nullptr;
    Editor* editor = Editor::GetInstanceOrNull();
    if (IsRuntimeTarget()) {
        if (property_cache_.property_readonly || IsRuntimePropertyBlocked() || object == nullptr) {
            return false;
        }
        return Node::ApplyValidatedPropertyValue(object, property_cache_.property_name, new_value);
    }

    if (property_cache_.property_readonly) {
        return false;
    }

    const Node* scene_root = editor != nullptr ? editor->GetEditedSceneRoot() : nullptr;
    if (node != nullptr &&
        property_cache_.property_name == "name" &&
        Node::IsInheritedSceneInstanceNode(node, scene_root)) {
        return false;
    }

    if (node != nullptr && !node->CanEditProperty(property_cache_.property_name)) {
        return false;
    }

    SceneInstanceOverrideTarget override_target;
    bool is_instance_override_property = false;
    if (node != nullptr &&
        property_cache_.property_name != "name" &&
        !property_cache_.property_readonly) {
        USING_ENUM_BITWISE_OPERATORS;
        if (static_cast<bool>(property_cache_.property_info.usage & PropertyUsageFlags::Storage)) {
            override_target = Node::ResolvePropertyOverrideTarget(node, scene_root);
            is_instance_override_property = override_target.IsValid();
        }
    }

    PropertyOverride existing_override;
    const bool has_existing_override =
            is_instance_override_property &&
            override_target.instance_root->TryGetPropertyOverrideRecord(
                    override_target.target_path,
                    property_cache_.property_name,
                    &existing_override);
    const bool needs_override_authoring =
            is_instance_override_property &&
            (!has_existing_override || existing_override.status != PropertyOverrideStatus::Applied);
    const bool authored_value_differs =
            has_existing_override &&
            existing_override.status == PropertyOverrideStatus::Applied &&
            !VariantValuesEqual(existing_override.value, new_value);

    Variant old_value = GetValue();
    if (!needs_override_authoring && !authored_value_differs && VariantValuesEqual(old_value, new_value)) {
        return true;
    }

    if (object != nullptr) {
        if (editor != nullptr) {
            auto* context = editor->GetEngineContext();
            return context != nullptr &&
                   context->ExecuteSceneCommand(std::make_unique<SetObjectPropertyCommand>(
                           object->GetInstanceId(),
                           property_cache_.property_name,
                           std::move(new_value),
                           allow_merge,
                           merge_group_id));
        }

        if (is_instance_override_property) {
            return override_target.instance_root->SetPropertyOverride(
                    override_target.target_path,
                    property_cache_.property_name,
                    std::move(new_value));
        }

        return Node::ApplyValidatedPropertyValue(object, property_cache_.property_name, new_value);
    }

    return false;
}

bool PropertyDataModel::SetVectorComponent(int axis,
                                           double component_value,
                                           bool allow_merge,
                                           std::uint64_t merge_group_id) {
    if (!std::isfinite(component_value)) {
        return false;
    }
    return ApplyPerTargetValues(
            [&](std::size_t target_index, Variant* out_value) -> PropertyTargetApplyDecision {
                const Variant current = GetValueForTarget(target_index);
                return ReplaceVectorComponentDouble(current, axis, component_value, out_value)
                        ? PropertyTargetApplyDecision::Write
                        : PropertyTargetApplyDecision::Abort;
            },
            fmt::format("Set {}.{} ({} nodes)", property_cache_.property_name, axis, targets_.size()),
            allow_merge,
            merge_group_id);
}

Variant PropertyDataModel::GetValue() const {
    return property_.get_value(variant_cache_.instance);
}

Variant PropertyDataModel::GetEditableBaselineValue() const {
    if (targets_.size() <= 1) {
        return GetValue();
    }
    return GetValueForTarget(GetEditableBaselineTargetIndex());
}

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
