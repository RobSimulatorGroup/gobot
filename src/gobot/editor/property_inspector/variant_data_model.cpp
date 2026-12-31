/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * This file is created by Qiqi Wu, 23-3-31
 * SPDX-License-Identifier: Apache-2.0
 */

#include "gobot/editor/property_inspector/variant_data_model.hpp"
#include "variant_data_model_internal.hpp"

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
namespace detail {

Variant UnwrapContainerItem(const Variant& item, const Type& expected_type) {
    if (item.is_valid() &&
        expected_type.is_valid() &&
        item.get_type() != expected_type &&
        item.get_type().is_wrapper()) {
        return item.extract_wrapped_value();
    }
    return item;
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

bool FloatingPointEquivalent(double lhs, double rhs, double tolerance) {
    if (std::isnan(lhs) || std::isnan(rhs)) {
        return false;
    }
    if (lhs == rhs) {
        return true;
    }
    if (!std::isfinite(lhs) || !std::isfinite(rhs)) {
        return false;
    }
    const double scale = std::max<double>(1.0, std::max(std::abs(lhs), std::abs(rhs)));
    return std::abs(lhs - rhs) <= tolerance * scale;
}

namespace {

template <typename MatrixT>
bool EigenMatrixExactEqual(const MatrixT& lhs, const MatrixT& rhs) {
    return lhs.rows() == rhs.rows() && lhs.cols() == rhs.cols() && lhs == rhs;
}

template <typename MatrixT>
bool EigenMatrixEquivalent(const MatrixT& lhs, const MatrixT& rhs) {
    if (lhs.rows() != rhs.rows() || lhs.cols() != rhs.cols()) {
        return false;
    }
    using Scalar = typename MatrixT::Scalar;
    if constexpr (std::is_floating_point_v<Scalar>) {
        const double tolerance = std::is_same_v<Scalar, float> ? 1.0e-5 : 1.0e-9;
        for (Eigen::Index r = 0; r < lhs.rows(); ++r) {
            for (Eigen::Index c = 0; c < lhs.cols(); ++c) {
                if (!FloatingPointEquivalent(
                            static_cast<double>(lhs(r, c)),
                            static_cast<double>(rhs(r, c)),
                            tolerance)) {
                    return false;
                }
            }
        }
        return true;
    } else {
        return lhs == rhs;
    }
}

template <typename QuatT>
bool QuaternionEquivalent(const QuatT& lhs, const QuatT& rhs) {
    return EigenMatrixEquivalent(lhs.coeffs(), rhs.coeffs()) ||
           EigenMatrixEquivalent(lhs.coeffs(), (-rhs.coeffs()).eval());
}

template <typename CompareFn>
bool CompareSequentialContainers(const Variant& left, const Variant& right, CompareFn&& cmp) {
    auto left_view = left.create_sequential_view();
    auto right_view = right.create_sequential_view();
    if (!left_view.is_valid() || !right_view.is_valid() || left_view.get_size() != right_view.get_size()) {
        return false;
    }
    const Type elem_type = left_view.get_value_type();
    const std::size_t count = left_view.get_size();
    for (std::size_t i = 0; i < count; ++i) {
        const Variant a = UnwrapContainerItem(left_view.get_value(i), elem_type);
        const Variant b = UnwrapContainerItem(right_view.get_value(i), elem_type);
        if (!cmp(a, b)) {
            return false;
        }
    }
    return true;
}

template <typename CompareFn>
bool CompareAssociativeContainers(const Variant& left, const Variant& right, CompareFn&& cmp) {
    auto left_view = left.create_associative_view();
    auto right_view = right.create_associative_view();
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
                if (!cmp(left_val, right_val)) {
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
                if (!matched[r] && cmp(lv, right_vals[r])) {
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

} // namespace

bool VariantValuesEqual(const Variant& left, const Variant& right) {
    if (!left.is_valid() || !right.is_valid()) {
        return left.is_valid() == right.is_valid();
    }

    Variant converted_right = right;
    if (left.get_type() != converted_right.get_type() && !converted_right.convert(left.get_type())) {
        return false;
    }

    const Type type = left.get_type();
    if (type == Type::get<Vector2i>()) {
        return EigenMatrixExactEqual(left.get_value<Vector2i>(), converted_right.get_value<Vector2i>());
    }
    if (type == Type::get<Vector2f>()) {
        return EigenMatrixExactEqual(left.get_value<Vector2f>(), converted_right.get_value<Vector2f>());
    }
    if (type == Type::get<Vector2d>()) {
        return EigenMatrixExactEqual(left.get_value<Vector2d>(), converted_right.get_value<Vector2d>());
    }
    if (type == Type::get<Vector3i>()) {
        return EigenMatrixExactEqual(left.get_value<Vector3i>(), converted_right.get_value<Vector3i>());
    }
    if (type == Type::get<Vector3f>()) {
        return EigenMatrixExactEqual(left.get_value<Vector3f>(), converted_right.get_value<Vector3f>());
    }
    if (type == Type::get<Vector3d>()) {
        return EigenMatrixExactEqual(left.get_value<Vector3d>(), converted_right.get_value<Vector3d>());
    }
    if (type == Type::get<Vector4i>()) {
        return EigenMatrixExactEqual(left.get_value<Vector4i>(), converted_right.get_value<Vector4i>());
    }
    if (type == Type::get<Vector4f>()) {
        return EigenMatrixExactEqual(left.get_value<Vector4f>(), converted_right.get_value<Vector4f>());
    }
    if (type == Type::get<Vector4d>()) {
        return EigenMatrixExactEqual(left.get_value<Vector4d>(), converted_right.get_value<Vector4d>());
    }
    if (type == Type::get<VectorXi>()) {
        return EigenMatrixExactEqual(left.get_value<VectorXi>(), converted_right.get_value<VectorXi>());
    }
    if (type == Type::get<VectorXf>()) {
        return EigenMatrixExactEqual(left.get_value<VectorXf>(), converted_right.get_value<VectorXf>());
    }
    if (type == Type::get<VectorXd>()) {
        return EigenMatrixExactEqual(left.get_value<VectorXd>(), converted_right.get_value<VectorXd>());
    }
    if (type == Type::get<Matrix2i>()) {
        return EigenMatrixExactEqual(left.get_value<Matrix2i>(), converted_right.get_value<Matrix2i>());
    }
    if (type == Type::get<Matrix2f>()) {
        return EigenMatrixExactEqual(left.get_value<Matrix2f>(), converted_right.get_value<Matrix2f>());
    }
    if (type == Type::get<Matrix2d>()) {
        return EigenMatrixExactEqual(left.get_value<Matrix2d>(), converted_right.get_value<Matrix2d>());
    }
    if (type == Type::get<Matrix3i>()) {
        return EigenMatrixExactEqual(left.get_value<Matrix3i>(), converted_right.get_value<Matrix3i>());
    }
    if (type == Type::get<Matrix3f>()) {
        return EigenMatrixExactEqual(left.get_value<Matrix3f>(), converted_right.get_value<Matrix3f>());
    }
    if (type == Type::get<Matrix3d>()) {
        return EigenMatrixExactEqual(left.get_value<Matrix3d>(), converted_right.get_value<Matrix3d>());
    }
    if (type == Type::get<MatrixXi>()) {
        return EigenMatrixExactEqual(left.get_value<MatrixXi>(), converted_right.get_value<MatrixXi>());
    }
    if (type == Type::get<MatrixXf>()) {
        return EigenMatrixExactEqual(left.get_value<MatrixXf>(), converted_right.get_value<MatrixXf>());
    }
    if (type == Type::get<MatrixXd>()) {
        return EigenMatrixExactEqual(left.get_value<MatrixXd>(), converted_right.get_value<MatrixXd>());
    }
    if (type == Type::get<Quaternionf>()) {
        return EigenMatrixExactEqual(
                left.get_value<Quaternionf>().coeffs(), converted_right.get_value<Quaternionf>().coeffs());
    }
    if (type == Type::get<Quaterniond>()) {
        return EigenMatrixExactEqual(
                left.get_value<Quaterniond>().coeffs(), converted_right.get_value<Quaterniond>().coeffs());
    }
    if (type == Type::get<Isometry2f>()) {
        return EigenMatrixExactEqual(
                left.get_value<Isometry2f>().matrix(), converted_right.get_value<Isometry2f>().matrix());
    }
    if (type == Type::get<Isometry2d>()) {
        return EigenMatrixExactEqual(
                left.get_value<Isometry2d>().matrix(), converted_right.get_value<Isometry2d>().matrix());
    }
    if (type == Type::get<Isometry3f>()) {
        return EigenMatrixExactEqual(
                left.get_value<Isometry3f>().matrix(), converted_right.get_value<Isometry3f>().matrix());
    }
    if (type == Type::get<Isometry3d>()) {
        return EigenMatrixExactEqual(
                left.get_value<Isometry3d>().matrix(), converted_right.get_value<Isometry3d>().matrix());
    }
    if (type == Type::get<Affine2f>()) {
        return EigenMatrixExactEqual(
                left.get_value<Affine2f>().matrix(), converted_right.get_value<Affine2f>().matrix());
    }
    if (type == Type::get<Affine2d>()) {
        return EigenMatrixExactEqual(
                left.get_value<Affine2d>().matrix(), converted_right.get_value<Affine2d>().matrix());
    }
    if (type == Type::get<Affine3f>()) {
        return EigenMatrixExactEqual(
                left.get_value<Affine3f>().matrix(), converted_right.get_value<Affine3f>().matrix());
    }
    if (type == Type::get<Affine3d>()) {
        return EigenMatrixExactEqual(
                left.get_value<Affine3d>().matrix(), converted_right.get_value<Affine3d>().matrix());
    }
    if (type == Type::get<Projective2f>()) {
        return EigenMatrixExactEqual(
                left.get_value<Projective2f>().matrix(), converted_right.get_value<Projective2f>().matrix());
    }
    if (type == Type::get<Projective2d>()) {
        return EigenMatrixExactEqual(
                left.get_value<Projective2d>().matrix(), converted_right.get_value<Projective2d>().matrix());
    }
    if (type == Type::get<Projective3f>()) {
        return EigenMatrixExactEqual(
                left.get_value<Projective3f>().matrix(), converted_right.get_value<Projective3f>().matrix());
    }
    if (type == Type::get<Projective3d>()) {
        return EigenMatrixExactEqual(
                left.get_value<Projective3d>().matrix(), converted_right.get_value<Projective3d>().matrix());
    }
    if (type == Type::get<Color>()) {
        const Color a = left.get_value<Color>();
        const Color b = converted_right.get_value<Color>();
        return a.red() == b.red() && a.green() == b.green() &&
               a.blue() == b.blue() && a.alpha() == b.alpha();
    }
    if (type.get_wrapper_holder_type() == WrapperHolderType::Ref && left.can_convert<Ref<Resource>>()) {
        const Ref<Resource> a = left.convert<Ref<Resource>>();
        const Ref<Resource> b = converted_right.convert<Ref<Resource>>();
        return a.Get() == b.Get();
    }
    if (left.is_sequential_container()) {
        return CompareSequentialContainers(left, converted_right, VariantValuesEqual);
    }
    if (left.is_associative_container()) {
        return CompareAssociativeContainers(left, converted_right, VariantValuesEqual);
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
        return FloatingPointEquivalent(
                left.get_value<double>(), converted_right.get_value<double>(), 1.0e-9);
    }
    if (type == Type::get<float>()) {
        return FloatingPointEquivalent(
                static_cast<double>(left.get_value<float>()),
                static_cast<double>(converted_right.get_value<float>()),
                1.0e-5);
    }
    if (type == Type::get<Vector2i>()) {
        return EigenMatrixEquivalent(left.get_value<Vector2i>(), converted_right.get_value<Vector2i>());
    }
    if (type == Type::get<Vector2f>()) {
        return EigenMatrixEquivalent(left.get_value<Vector2f>(), converted_right.get_value<Vector2f>());
    }
    if (type == Type::get<Vector2d>()) {
        return EigenMatrixEquivalent(left.get_value<Vector2d>(), converted_right.get_value<Vector2d>());
    }
    if (type == Type::get<Vector3i>()) {
        return EigenMatrixEquivalent(left.get_value<Vector3i>(), converted_right.get_value<Vector3i>());
    }
    if (type == Type::get<Vector3f>()) {
        return EigenMatrixEquivalent(left.get_value<Vector3f>(), converted_right.get_value<Vector3f>());
    }
    if (type == Type::get<Vector3d>()) {
        return EigenMatrixEquivalent(left.get_value<Vector3d>(), converted_right.get_value<Vector3d>());
    }
    if (type == Type::get<Vector4i>()) {
        return EigenMatrixEquivalent(left.get_value<Vector4i>(), converted_right.get_value<Vector4i>());
    }
    if (type == Type::get<Vector4f>()) {
        return EigenMatrixEquivalent(left.get_value<Vector4f>(), converted_right.get_value<Vector4f>());
    }
    if (type == Type::get<Vector4d>()) {
        return EigenMatrixEquivalent(left.get_value<Vector4d>(), converted_right.get_value<Vector4d>());
    }
    if (type == Type::get<VectorXi>()) {
        return EigenMatrixEquivalent(left.get_value<VectorXi>(), converted_right.get_value<VectorXi>());
    }
    if (type == Type::get<VectorXf>()) {
        return EigenMatrixEquivalent(left.get_value<VectorXf>(), converted_right.get_value<VectorXf>());
    }
    if (type == Type::get<VectorXd>()) {
        return EigenMatrixEquivalent(left.get_value<VectorXd>(), converted_right.get_value<VectorXd>());
    }
    if (type == Type::get<Matrix2i>()) {
        return EigenMatrixEquivalent(left.get_value<Matrix2i>(), converted_right.get_value<Matrix2i>());
    }
    if (type == Type::get<Matrix2f>()) {
        return EigenMatrixEquivalent(left.get_value<Matrix2f>(), converted_right.get_value<Matrix2f>());
    }
    if (type == Type::get<Matrix2d>()) {
        return EigenMatrixEquivalent(left.get_value<Matrix2d>(), converted_right.get_value<Matrix2d>());
    }
    if (type == Type::get<Matrix3i>()) {
        return EigenMatrixEquivalent(left.get_value<Matrix3i>(), converted_right.get_value<Matrix3i>());
    }
    if (type == Type::get<Matrix3f>()) {
        return EigenMatrixEquivalent(left.get_value<Matrix3f>(), converted_right.get_value<Matrix3f>());
    }
    if (type == Type::get<Matrix3d>()) {
        return EigenMatrixEquivalent(left.get_value<Matrix3d>(), converted_right.get_value<Matrix3d>());
    }
    if (type == Type::get<MatrixXi>()) {
        return EigenMatrixEquivalent(left.get_value<MatrixXi>(), converted_right.get_value<MatrixXi>());
    }
    if (type == Type::get<MatrixXf>()) {
        return EigenMatrixEquivalent(left.get_value<MatrixXf>(), converted_right.get_value<MatrixXf>());
    }
    if (type == Type::get<MatrixXd>()) {
        return EigenMatrixEquivalent(left.get_value<MatrixXd>(), converted_right.get_value<MatrixXd>());
    }
    if (type == Type::get<Color>()) {
        const Color a = left.get_value<Color>();
        const Color b = converted_right.get_value<Color>();
        return FloatingPointEquivalent(a.red(), b.red(), 1.0e-5) &&
               FloatingPointEquivalent(a.green(), b.green(), 1.0e-5) &&
               FloatingPointEquivalent(a.blue(), b.blue(), 1.0e-5) &&
               FloatingPointEquivalent(a.alpha(), b.alpha(), 1.0e-5);
    }
    if (type == Type::get<Quaternionf>()) {
        return QuaternionEquivalent(left.get_value<Quaternionf>(), converted_right.get_value<Quaternionf>());
    }
    if (type == Type::get<Quaterniond>()) {
        return QuaternionEquivalent(left.get_value<Quaterniond>(), converted_right.get_value<Quaterniond>());
    }
    if (type == Type::get<Isometry2f>()) {
        return EigenMatrixEquivalent(
                left.get_value<Isometry2f>().matrix(), converted_right.get_value<Isometry2f>().matrix());
    }
    if (type == Type::get<Isometry2d>()) {
        return EigenMatrixEquivalent(
                left.get_value<Isometry2d>().matrix(), converted_right.get_value<Isometry2d>().matrix());
    }
    if (type == Type::get<Isometry3f>()) {
        return EigenMatrixEquivalent(
                left.get_value<Isometry3f>().matrix(), converted_right.get_value<Isometry3f>().matrix());
    }
    if (type == Type::get<Isometry3d>()) {
        return EigenMatrixEquivalent(
                left.get_value<Isometry3d>().matrix(), converted_right.get_value<Isometry3d>().matrix());
    }
    if (type == Type::get<Affine2f>()) {
        return EigenMatrixEquivalent(
                left.get_value<Affine2f>().matrix(), converted_right.get_value<Affine2f>().matrix());
    }
    if (type == Type::get<Affine2d>()) {
        return EigenMatrixEquivalent(
                left.get_value<Affine2d>().matrix(), converted_right.get_value<Affine2d>().matrix());
    }
    if (type == Type::get<Affine3f>()) {
        return EigenMatrixEquivalent(
                left.get_value<Affine3f>().matrix(), converted_right.get_value<Affine3f>().matrix());
    }
    if (type == Type::get<Affine3d>()) {
        return EigenMatrixEquivalent(
                left.get_value<Affine3d>().matrix(), converted_right.get_value<Affine3d>().matrix());
    }
    if (type == Type::get<Projective2f>()) {
        return EigenMatrixEquivalent(
                left.get_value<Projective2f>().matrix(), converted_right.get_value<Projective2f>().matrix());
    }
    if (type == Type::get<Projective2d>()) {
        return EigenMatrixEquivalent(
                left.get_value<Projective2d>().matrix(), converted_right.get_value<Projective2d>().matrix());
    }
    if (type == Type::get<Projective3f>()) {
        return EigenMatrixEquivalent(
                left.get_value<Projective3f>().matrix(), converted_right.get_value<Projective3f>().matrix());
    }
    if (type == Type::get<Projective3d>()) {
        return EigenMatrixEquivalent(
                left.get_value<Projective3d>().matrix(), converted_right.get_value<Projective3d>().matrix());
    }
    if (type.get_wrapper_holder_type() == WrapperHolderType::Ref && left.can_convert<Ref<Resource>>()) {
        const Ref<Resource> a = left.convert<Ref<Resource>>();
        const Ref<Resource> b = converted_right.convert<Ref<Resource>>();
        return a.Get() == b.Get();
    }
    if (left.is_sequential_container()) {
        return CompareSequentialContainers(left, converted_right, PropertyValuesEquivalent);
    }
    if (left.is_associative_container()) {
        return CompareAssociativeContainers(left, converted_right, PropertyValuesEquivalent);
    }

    return left == converted_right;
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

bool ExtractDynamicMathDimensions(const Variant& value, int* out_rows, int* out_cols) {
    if (!value.is_valid()) {
        return false;
    }
    const Type t = value.get_type();
    auto read_vec = [&](const auto& v) -> bool {
        const Eigen::Index sz = v.size();
        if (sz < 0 || sz > static_cast<Eigen::Index>(std::numeric_limits<int>::max())) {
            return false;
        }
        if (out_rows != nullptr) {
            *out_rows = static_cast<int>(sz);
        }
        if (out_cols != nullptr) {
            *out_cols = 1;
        }
        return true;
    };
    auto read_mat = [&](const auto& m) -> bool {
        const Eigen::Index r = m.rows();
        const Eigen::Index c = m.cols();
        if (r < 0 || c < 0 ||
            r > static_cast<Eigen::Index>(std::numeric_limits<int>::max()) ||
            c > static_cast<Eigen::Index>(std::numeric_limits<int>::max())) {
            return false;
        }
        if (out_rows != nullptr) {
            *out_rows = static_cast<int>(r);
        }
        if (out_cols != nullptr) {
            *out_cols = static_cast<int>(c);
        }
        return true;
    };
    if (t == Type::get<VectorXi>()) return read_vec(value.get_value<VectorXi>());
    if (t == Type::get<VectorXf>()) return read_vec(value.get_value<VectorXf>());
    if (t == Type::get<VectorXd>()) return read_vec(value.get_value<VectorXd>());
    if (t == Type::get<MatrixXi>()) return read_mat(value.get_value<MatrixXi>());
    if (t == Type::get<MatrixXf>()) return read_mat(value.get_value<MatrixXf>());
    if (t == Type::get<MatrixXd>()) return read_mat(value.get_value<MatrixXd>());
    return false;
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
    auto read_dynamic = [&](auto&& v) -> bool {
        if (static_cast<Eigen::Index>(axis) >= v.size()) {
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
    if (t == Type::get<VectorXi>()) return read_dynamic(vec_val.get_value<VectorXi>());
    if (t == Type::get<VectorXf>()) return read_dynamic(vec_val.get_value<VectorXf>());
    if (t == Type::get<VectorXd>()) return read_dynamic(vec_val.get_value<VectorXd>());
    return false;
}

bool ExtractMatrixCellDouble(const Variant& value,
                             int row,
                             int col,
                             double* out_cell,
                             bool* out_is_int,
                             bool* out_is_double) {
    if (!value.is_valid() || row < 0 || col < 0) {
        return false;
    }
    const Type t = value.get_type();
    auto read_matrix = [&](const auto& m) -> bool {
        if (static_cast<Eigen::Index>(row) >= m.rows() ||
            static_cast<Eigen::Index>(col) >= m.cols()) {
            return false;
        }
        using Scalar = typename std::decay_t<decltype(m)>::Scalar;
        if (out_cell != nullptr) {
            *out_cell = static_cast<double>(m(row, col));
        }
        if (out_is_int != nullptr) {
            *out_is_int = std::is_same_v<Scalar, int>;
        }
        if (out_is_double != nullptr) {
            *out_is_double = std::is_same_v<Scalar, double>;
        }
        return true;
    };
    auto read_transform = [&](const auto& tf, int linear_dim) -> bool {
        if (row >= linear_dim || col >= linear_dim) {
            return false;
        }
        using Scalar = typename std::decay_t<decltype(tf)>::Scalar;
        if (out_cell != nullptr) {
            *out_cell = static_cast<double>(tf(row, col));
        }
        if (out_is_int != nullptr) {
            *out_is_int = false;
        }
        if (out_is_double != nullptr) {
            *out_is_double = std::is_same_v<Scalar, double>;
        }
        return true;
    };
    if (t == Type::get<Matrix2i>()) return read_matrix(value.get_value<Matrix2i>());
    if (t == Type::get<Matrix2f>()) return read_matrix(value.get_value<Matrix2f>());
    if (t == Type::get<Matrix2d>()) return read_matrix(value.get_value<Matrix2d>());
    if (t == Type::get<Matrix3i>()) return read_matrix(value.get_value<Matrix3i>());
    if (t == Type::get<Matrix3f>()) return read_matrix(value.get_value<Matrix3f>());
    if (t == Type::get<Matrix3d>()) return read_matrix(value.get_value<Matrix3d>());
    if (t == Type::get<MatrixXi>()) return read_matrix(value.get_value<MatrixXi>());
    if (t == Type::get<MatrixXf>()) return read_matrix(value.get_value<MatrixXf>());
    if (t == Type::get<MatrixXd>()) return read_matrix(value.get_value<MatrixXd>());
    if (t == Type::get<Isometry2f>()) return read_transform(value.get_value<Isometry2f>(), 2);
    if (t == Type::get<Isometry2d>()) return read_transform(value.get_value<Isometry2d>(), 2);
    if (t == Type::get<Affine2f>()) return read_transform(value.get_value<Affine2f>(), 2);
    if (t == Type::get<Affine2d>()) return read_transform(value.get_value<Affine2d>(), 2);
    if (t == Type::get<Projective2f>()) return read_transform(value.get_value<Projective2f>(), 2);
    if (t == Type::get<Projective2d>()) return read_transform(value.get_value<Projective2d>(), 2);
    if (t == Type::get<Isometry3f>()) return read_transform(value.get_value<Isometry3f>(), 3);
    if (t == Type::get<Isometry3d>()) return read_transform(value.get_value<Isometry3d>(), 3);
    if (t == Type::get<Affine3f>()) return read_transform(value.get_value<Affine3f>(), 3);
    if (t == Type::get<Affine3d>()) return read_transform(value.get_value<Affine3d>(), 3);
    if (t == Type::get<Projective3f>()) return read_transform(value.get_value<Projective3f>(), 3);
    if (t == Type::get<Projective3d>()) return read_transform(value.get_value<Projective3d>(), 3);
    return false;
}

} // namespace detail

namespace {

using detail::ConvertVariantForTargetType;
using detail::ExtractDynamicMathDimensions;
using detail::ExtractMatrixCellDouble;
using detail::ExtractVectorComponentDouble;
using detail::MergeVariantComponents;
using detail::PropertyValuesEquivalent;
using detail::SelectAssociativePageIterators;
using detail::UnwrapContainerItem;
using detail::VariantValuesEqual;

std::string TruncatePreview(std::string text, std::size_t max_chars) {
    if (max_chars >= 4 && text.size() > max_chars) {
        text.resize(max_chars - 3);
        text += "...";
    }
    return text;
}

template <typename Scalar>
bool ConvertScalarFromDouble(double value, Scalar* out_scalar) {
    if (!std::isfinite(value)) {
        return false;
    }
    if constexpr (std::is_same_v<Scalar, int>) {
        if (value < static_cast<double>(std::numeric_limits<int>::min()) ||
            value > static_cast<double>(std::numeric_limits<int>::max())) {
            return false;
        }
        if (out_scalar != nullptr) {
            *out_scalar = static_cast<int>(value);
        }
        return true;
    } else if constexpr (std::is_same_v<Scalar, float>) {
        if (value < static_cast<double>(std::numeric_limits<float>::lowest()) ||
            value > static_cast<double>(std::numeric_limits<float>::max())) {
            return false;
        }
        const float narrowed = static_cast<float>(value);
        if (!std::isfinite(narrowed)) {
            return false;
        }
        if (out_scalar != nullptr) {
            *out_scalar = narrowed;
        }
        return true;
    } else {
        if (out_scalar != nullptr) {
            *out_scalar = static_cast<Scalar>(value);
        }
        return true;
    }
}

bool IsDynamicMathType(const Type& t) {
    return t == Type::get<VectorXi>() || t == Type::get<VectorXf>() || t == Type::get<VectorXd>() ||
           t == Type::get<MatrixXi>() || t == Type::get<MatrixXf>() || t == Type::get<MatrixXd>();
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
        Scalar converted{};
        if (!ConvertScalarFromDouble(component, &converted)) {
            return false;
        }
        v[axis] = converted;
        if (out_vec != nullptr) {
            *out_vec = Variant(v);
        }
        return true;
    };
    auto replace_dynamic = [&](auto v) -> bool {
        if (static_cast<Eigen::Index>(axis) >= v.size()) {
            return false;
        }
        using Scalar = std::decay_t<decltype(v[0])>;
        Scalar converted{};
        if (!ConvertScalarFromDouble(component, &converted)) {
            return false;
        }
        v[axis] = converted;
        if (out_vec != nullptr) {
            *out_vec = Variant(std::move(v));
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
    if (t == Type::get<VectorXi>()) return replace_dynamic(vec_val.get_value<VectorXi>());
    if (t == Type::get<VectorXf>()) return replace_dynamic(vec_val.get_value<VectorXf>());
    if (t == Type::get<VectorXd>()) return replace_dynamic(vec_val.get_value<VectorXd>());
    return false;
}

bool ReplaceMatrixCellDouble(const Variant& value,
                             int row,
                             int col,
                             double cell_value,
                             Variant* out_value) {
    if (!value.is_valid() || row < 0 || col < 0 || !std::isfinite(cell_value)) {
        return false;
    }
    const Type t = value.get_type();
    auto replace_matrix = [&](auto m) -> bool {
        if (static_cast<Eigen::Index>(row) >= m.rows() ||
            static_cast<Eigen::Index>(col) >= m.cols()) {
            return false;
        }
        using Scalar = typename std::decay_t<decltype(m)>::Scalar;
        Scalar converted{};
        if (!ConvertScalarFromDouble(cell_value, &converted)) {
            return false;
        }
        m(row, col) = converted;
        if (out_value != nullptr) {
            *out_value = Variant(std::move(m));
        }
        return true;
    };
    auto replace_transform = [&](auto tf, int linear_dim) -> bool {
        if (row >= linear_dim || col >= linear_dim) {
            return false;
        }
        using Scalar = typename std::decay_t<decltype(tf)>::Scalar;
        Scalar converted{};
        if (!ConvertScalarFromDouble(cell_value, &converted)) {
            return false;
        }
        tf(row, col) = converted;
        if (out_value != nullptr) {
            *out_value = Variant(std::move(tf));
        }
        return true;
    };
    if (t == Type::get<Matrix2i>()) return replace_matrix(value.get_value<Matrix2i>());
    if (t == Type::get<Matrix2f>()) return replace_matrix(value.get_value<Matrix2f>());
    if (t == Type::get<Matrix2d>()) return replace_matrix(value.get_value<Matrix2d>());
    if (t == Type::get<Matrix3i>()) return replace_matrix(value.get_value<Matrix3i>());
    if (t == Type::get<Matrix3f>()) return replace_matrix(value.get_value<Matrix3f>());
    if (t == Type::get<Matrix3d>()) return replace_matrix(value.get_value<Matrix3d>());
    if (t == Type::get<MatrixXi>()) return replace_matrix(value.get_value<MatrixXi>());
    if (t == Type::get<MatrixXf>()) return replace_matrix(value.get_value<MatrixXf>());
    if (t == Type::get<MatrixXd>()) return replace_matrix(value.get_value<MatrixXd>());
    if (t == Type::get<Isometry2f>()) return replace_transform(value.get_value<Isometry2f>(), 2);
    if (t == Type::get<Isometry2d>()) return replace_transform(value.get_value<Isometry2d>(), 2);
    if (t == Type::get<Affine2f>()) return replace_transform(value.get_value<Affine2f>(), 2);
    if (t == Type::get<Affine2d>()) return replace_transform(value.get_value<Affine2d>(), 2);
    if (t == Type::get<Projective2f>()) return replace_transform(value.get_value<Projective2f>(), 2);
    if (t == Type::get<Projective2d>()) return replace_transform(value.get_value<Projective2d>(), 2);
    if (t == Type::get<Isometry3f>()) return replace_transform(value.get_value<Isometry3f>(), 3);
    if (t == Type::get<Isometry3d>()) return replace_transform(value.get_value<Isometry3d>(), 3);
    if (t == Type::get<Affine3f>()) return replace_transform(value.get_value<Affine3f>(), 3);
    if (t == Type::get<Affine3d>()) return replace_transform(value.get_value<Affine3d>(), 3);
    if (t == Type::get<Projective3f>()) return replace_transform(value.get_value<Projective3f>(), 3);
    if (t == Type::get<Projective3d>()) return replace_transform(value.get_value<Projective3d>(), 3);
    return false;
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

    Editor* editor = Editor::GetInstanceOrNull();
    if (editor != nullptr && editor->HasPendingDeferredPlayReset()) {
        if (out_reason != nullptr) {
            *out_reason = "Scene properties are read-only while Play Mode is resetting.";
        }
        return true;
    }

    const Object* object = targets_[index].cache->object;
    const Node* node = object != nullptr ? Object::PointerCastTo<Node>(object) : nullptr;
    if (node == nullptr) {
        return false;
    }
    if (node->IsDeletedInUndo()) {
        if (out_reason != nullptr) {
            *out_reason = "Node has been deleted in undo history.";
        }
        return true;
    }

    const Node* scene_root = editor != nullptr ? editor->GetEditedSceneRoot() : nullptr;
    if (editor != nullptr && editor->IsPlayActiveOrResetPending() &&
        scene_root != nullptr && (node == scene_root || scene_root->IsAncestorOf(node))) {
        if (out_reason != nullptr) {
            *out_reason = "Edited scene properties are read-only while Play Mode is active or resetting.";
        }
        return true;
    }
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
    const Variant first_val = GetValueForTarget(0);
    int first_rows = 0;
    int first_cols = 0;
    const bool first_is_dynamic = ExtractDynamicMathDimensions(first_val, &first_rows, &first_cols);
    double first_comp = 0.0;
    if (!ExtractVectorComponentDouble(first_val, axis, &first_comp)) {
        return HasMixedValues();
    }
    const Type t = first_val.get_type();
    const bool is_int = (t == Type::get<Vector2i>() || t == Type::get<Vector3i>() ||
                         t == Type::get<Vector4i>() || t == Type::get<VectorXi>());
    const bool is_double = (t == Type::get<Vector2d>() || t == Type::get<Vector3d>() ||
                            t == Type::get<Vector4d>() || t == Type::get<VectorXd>());
    const double tol = is_int ? 0.0 : (is_double ? 1.0e-9 : 1.0e-5);
    for (std::size_t i = 1; i < targets_.size(); ++i) {
        const Variant other_val = GetValueForTarget(i);
        if (first_is_dynamic) {
            int other_rows = 0;
            int other_cols = 0;
            if (!ExtractDynamicMathDimensions(other_val, &other_rows, &other_cols) ||
                other_rows != first_rows || other_cols != first_cols) {
                return true;
            }
        }
        double other_comp = 0.0;
        if (!ExtractVectorComponentDouble(other_val, axis, &other_comp)) {
            return true;
        }
        if (is_int) {
            if (first_comp != other_comp) {
                return true;
            }
        } else if (!detail::FloatingPointEquivalent(first_comp, other_comp, tol)) {
            return true;
        }
    }
    return false;
}

bool PropertyDataModel::HasMixedMatrixCell(int row, int col) const {
    if (targets_.size() <= 1) {
        return false;
    }
    const Variant first_val = GetValueForTarget(0);
    int first_rows = 0;
    int first_cols = 0;
    const bool first_is_dynamic = ExtractDynamicMathDimensions(first_val, &first_rows, &first_cols);
    double first_cell = 0.0;
    bool is_int = false;
    bool is_double = false;
    if (!ExtractMatrixCellDouble(first_val, row, col, &first_cell, &is_int, &is_double)) {
        return HasMixedValues();
    }
    const double tol = is_int ? 0.0 : (is_double ? 1.0e-9 : 1.0e-5);
    for (std::size_t i = 1; i < targets_.size(); ++i) {
        const Variant other_val = GetValueForTarget(i);
        if (first_is_dynamic) {
            int other_rows = 0;
            int other_cols = 0;
            if (!ExtractDynamicMathDimensions(other_val, &other_rows, &other_cols) ||
                other_rows != first_rows || other_cols != first_cols) {
                return true;
            }
        }
        double other_cell = 0.0;
        if (!ExtractMatrixCellDouble(other_val, row, col, &other_cell)) {
            return true;
        }
        if (is_int) {
            if (first_cell != other_cell) {
                return true;
            }
        } else if (!detail::FloatingPointEquivalent(first_cell, other_cell, tol)) {
            return true;
        }
    }
    return false;
}

bool PropertyDataModel::HasIncompatibleDynamicMathDimensions() const {
    if (targets_.size() <= 1 || !IsDynamicMathType(property_cache_.property_type)) {
        return false;
    }
    bool has_baseline = false;
    int expected_rows = 0;
    int expected_cols = 0;
    for (std::size_t i = 0; i < targets_.size(); ++i) {
        if (IsTargetReadOnly(i)) {
            continue;
        }
        const Variant val = GetValueForTarget(i);
        int rows = 0;
        int cols = 0;
        if (!ExtractDynamicMathDimensions(val, &rows, &cols)) {
            return true;
        }
        if (!has_baseline) {
            expected_rows = rows;
            expected_cols = cols;
            has_baseline = true;
        } else if (rows != expected_rows || cols != expected_cols) {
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
    if (type == Type::get<Matrix2i>()) {
        return Variant(Matrix2i(Matrix2i::Identity()));
    }
    if (type == Type::get<Matrix2f>()) {
        return Variant(Matrix2f(Matrix2f::Identity()));
    }
    if (type == Type::get<Matrix2d>()) {
        return Variant(Matrix2d(Matrix2d::Identity()));
    }
    if (type == Type::get<Matrix3i>()) {
        return Variant(Matrix3i(Matrix3i::Identity()));
    }
    if (type == Type::get<Matrix3f>()) {
        return Variant(Matrix3f(Matrix3f::Identity()));
    }
    if (type == Type::get<Matrix3d>()) {
        return Variant(Matrix3d(Matrix3d::Identity()));
    }
    if (type == Type::get<VectorXi>()) {
        return Variant(VectorXi());
    }
    if (type == Type::get<VectorXf>()) {
        return Variant(VectorXf());
    }
    if (type == Type::get<VectorXd>()) {
        return Variant(VectorXd());
    }
    if (type == Type::get<MatrixXi>()) {
        return Variant(MatrixXi());
    }
    if (type == Type::get<MatrixXf>()) {
        return Variant(MatrixXf());
    }
    if (type == Type::get<MatrixXd>()) {
        return Variant(MatrixXd());
    }
    if (type == Type::get<Isometry2f>()) {
        return Variant(Isometry2f(Isometry2f::Identity()));
    }
    if (type == Type::get<Isometry2d>()) {
        return Variant(Isometry2d(Isometry2d::Identity()));
    }
    if (type == Type::get<Isometry3f>()) {
        return Variant(Isometry3f(Isometry3f::Identity()));
    }
    if (type == Type::get<Isometry3d>()) {
        return Variant(Isometry3d(Isometry3d::Identity()));
    }
    if (type == Type::get<Affine2f>()) {
        return Variant(Affine2f(Affine2f::Identity()));
    }
    if (type == Type::get<Affine2d>()) {
        return Variant(Affine2d(Affine2d::Identity()));
    }
    if (type == Type::get<Affine3f>()) {
        return Variant(Affine3f(Affine3f::Identity()));
    }
    if (type == Type::get<Affine3d>()) {
        return Variant(Affine3d(Affine3d::Identity()));
    }
    if (type == Type::get<Projective2f>()) {
        return Variant(Projective2f(Projective2f::Identity()));
    }
    if (type == Type::get<Projective2d>()) {
        return Variant(Projective2d(Projective2d::Identity()));
    }
    if (type == Type::get<Projective3f>()) {
        return Variant(Projective3f(Projective3f::Identity()));
    }
    if (type == Type::get<Projective3d>()) {
        return Variant(Projective3d(Projective3d::Identity()));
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
    if (axis < 0 || !std::isfinite(component_value)) {
        return false;
    }
    if (!IsMultiTarget()) {
        if (IsTargetReadOnly(0)) {
            return false;
        }
        Variant updated;
        if (!ReplaceVectorComponentDouble(GetValue(), axis, component_value, &updated)) {
            return false;
        }
        return SetValue(std::move(updated), allow_merge, merge_group_id);
    }
    if (HasIncompatibleDynamicMathDimensions()) {
        return false;
    }
    bool has_dynamic_shape = false;
    int expected_rows = 0;
    int expected_cols = 0;
    return ApplyPerTargetValues(
            [&](std::size_t target_index, Variant* out_value) -> PropertyTargetApplyDecision {
                const Variant current = GetValueForTarget(target_index);
                int rows = 0;
                int cols = 0;
                if (ExtractDynamicMathDimensions(current, &rows, &cols)) {
                    if (!has_dynamic_shape) {
                        expected_rows = rows;
                        expected_cols = cols;
                        has_dynamic_shape = true;
                    } else if (rows != expected_rows || cols != expected_cols) {
                        return PropertyTargetApplyDecision::Abort;
                    }
                }
                return ReplaceVectorComponentDouble(current, axis, component_value, out_value)
                        ? PropertyTargetApplyDecision::Write
                        : PropertyTargetApplyDecision::Abort;
            },
            fmt::format("Set {}.{} ({} nodes)", property_cache_.property_name, axis, targets_.size()),
            allow_merge,
            merge_group_id);
}

bool PropertyDataModel::SetMatrixCell(int row,
                                      int col,
                                      double cell_value,
                                      bool allow_merge,
                                      std::uint64_t merge_group_id) {
    if (row < 0 || col < 0 || !std::isfinite(cell_value)) {
        return false;
    }
    if (!IsMultiTarget()) {
        if (IsTargetReadOnly(0)) {
            return false;
        }
        Variant updated;
        if (!ReplaceMatrixCellDouble(GetValue(), row, col, cell_value, &updated)) {
            return false;
        }
        return SetValue(std::move(updated), allow_merge, merge_group_id);
    }
    if (HasIncompatibleDynamicMathDimensions()) {
        return false;
    }
    bool has_dynamic_shape = false;
    int expected_rows = 0;
    int expected_cols = 0;
    return ApplyPerTargetValues(
            [&](std::size_t target_index, Variant* out_value) -> PropertyTargetApplyDecision {
                const Variant current = GetValueForTarget(target_index);
                int rows = 0;
                int cols = 0;
                if (ExtractDynamicMathDimensions(current, &rows, &cols)) {
                    if (!has_dynamic_shape) {
                        expected_rows = rows;
                        expected_cols = cols;
                        has_dynamic_shape = true;
                    } else if (rows != expected_rows || cols != expected_cols) {
                        return PropertyTargetApplyDecision::Abort;
                    }
                }
                return ReplaceMatrixCellDouble(current, row, col, cell_value, out_value)
                        ? PropertyTargetApplyDecision::Write
                        : PropertyTargetApplyDecision::Abort;
            },
            fmt::format("Set {}({},{}) ({} nodes)",
                        property_cache_.property_name,
                        row,
                        col,
                        targets_.size()),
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

} // namespace gobot
