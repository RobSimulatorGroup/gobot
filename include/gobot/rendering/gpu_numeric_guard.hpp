/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "gobot/core/color.hpp"
#include "gobot/core/math/math_defs.hpp"
#include "gobot/core/math/matrix.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <utility>

namespace gobot::rendering {

// Backend-neutral double -> float32 narrowing guards for GPU uploads.
//
// CPU scene nodes retain authoritative RealType (double in f64 builds) values
// unchanged. At GPU upload boundaries, values are narrowed using semantic
// category-specific strategies rather than blanket zeroing:
//   - Photometric scalars: preserve full HDR dynamic range up to 1e12f,
//     saturate positive overflow (never collapse to black), use explicit
//     semantic fallbacks on NaN.
//   - Geometric coordinates/distances: saturate to signed +/-1e15f so
//     length^2 <= 3e30 << FLT_MAX while preserving far-field direction.
//   - Direction vectors: normalize in double with max-abs scaling before cast.
//   - Matrices: preserve normal-range matrices verbatim; rescale overflowing
//     direction/projective matrices in double to preserve directions/clip ratio;
//     clamp overflowing affine translations while preserving linear orientation;
//     fall back to identity only when non-finite or linearly unrepresentable.

inline constexpr float kMaxGpuPhotometricScalar = 1.0e12f;
inline constexpr float kMaxGpuShaderRadiance = 1.0e15f;
inline constexpr float kGpuAcesInputMax = 1024.0f;
inline constexpr float kMaxGpuCoordinate = 1.0e15f;
inline constexpr float kMaxGpuMatrixEntry = 1.0e15f;
inline constexpr float kMinGpuRescaleThreshold = 1.0e-15f;
inline constexpr float kMaxGpuNormalScale = 1.0e6f;
inline constexpr float kMaxGpuShadowBias = 1.0e6f;

[[nodiscard]] inline float NarrowGpuPhotometricScalar(RealType value,
                                                      float min_value = 0.0f,
                                                      float fallback = 0.0f) noexcept {
    const double d = static_cast<double>(value);
    if (std::isnan(d)) {
        return fallback;
    }
    const double lo = static_cast<double>(min_value);
    const double hi = static_cast<double>(kMaxGpuPhotometricScalar);
    if (d <= lo) {
        return min_value;
    }
    if (d >= hi) {
        return kMaxGpuPhotometricScalar;
    }
    return static_cast<float>(d);
}

[[nodiscard]] inline float SanitizeGpuFloatChannel(float value,
                                                   float min_value,
                                                   float max_value,
                                                   float fallback = 0.0f) noexcept {
    if (std::isnan(value)) {
        return fallback;
    }
    if (value <= min_value) {
        return min_value;
    }
    if (value >= max_value) {
        return max_value;
    }
    return value;
}

[[nodiscard]] inline Color SanitizeGpuColor(
        const Color& color,
        float max_rgb = kMaxGpuPhotometricScalar) noexcept {
    return Color{
            SanitizeGpuFloatChannel(color.red(), 0.0f, max_rgb, 0.0f),
            SanitizeGpuFloatChannel(color.green(), 0.0f, max_rgb, 0.0f),
            SanitizeGpuFloatChannel(color.blue(), 0.0f, max_rgb, 0.0f),
            SanitizeGpuFloatChannel(color.alpha(), 0.0f, 1.0f, 1.0f)};
}

[[nodiscard]] inline float NarrowGpuUnitScalar(RealType value, float fallback = 0.0f) noexcept {
    const double d = static_cast<double>(value);
    if (std::isnan(d)) {
        return fallback;
    }
    if (d <= 0.0) {
        return 0.0f;
    }
    if (d >= 1.0) {
        return 1.0f;
    }
    return static_cast<float>(d);
}

[[nodiscard]] inline float NarrowGpuNormalScale(RealType value) noexcept {
    const double d = static_cast<double>(value);
    if (std::isnan(d)) {
        return 1.0f;
    }
    if (d <= 0.0) {
        return 0.0f;
    }
    if (d >= static_cast<double>(kMaxGpuNormalScale)) {
        return kMaxGpuNormalScale;
    }
    return static_cast<float>(d);
}

[[nodiscard]] inline float NarrowGpuShadowBias(RealType value) noexcept {
    const double d = static_cast<double>(value);
    if (std::isnan(d)) {
        return 0.0f;
    }
    if (d <= 0.0) {
        return 0.0f;
    }
    if (d >= static_cast<double>(kMaxGpuShadowBias)) {
        return kMaxGpuShadowBias;
    }
    return static_cast<float>(d);
}

[[nodiscard]] inline float NarrowGpuCoordinate(RealType value) noexcept {
    const double d = static_cast<double>(value);
    if (std::isnan(d)) {
        return 0.0f;
    }
    const double limit = static_cast<double>(kMaxGpuCoordinate);
    if (d >= limit) {
        return kMaxGpuCoordinate;
    }
    if (d <= -limit) {
        return -kMaxGpuCoordinate;
    }
    return static_cast<float>(d);
}

[[nodiscard]] inline float NarrowGpuPositiveDistance(RealType value,
                                                     float min_value,
                                                     float fallback) noexcept {
    const double d = static_cast<double>(value);
    if (std::isnan(d)) {
        return fallback;
    }
    const double lo = static_cast<double>(min_value);
    const double hi = static_cast<double>(kMaxGpuCoordinate);
    if (d <= lo) {
        return min_value;
    }
    if (d >= hi) {
        return kMaxGpuCoordinate;
    }
    return static_cast<float>(d);
}

[[nodiscard]] inline Eigen::Vector3f NarrowGpuPosition3(const Vector3& value) noexcept {
    return Eigen::Vector3f{
            NarrowGpuCoordinate(value.x()),
            NarrowGpuCoordinate(value.y()),
            NarrowGpuCoordinate(value.z())};
}

[[nodiscard]] inline Eigen::Vector2f NarrowGpuUv2(const Vector2& value) noexcept {
    return Eigen::Vector2f{
            NarrowGpuCoordinate(value.x()),
            NarrowGpuCoordinate(value.y())};
}

namespace detail {

template <int Rows, int Cols>
[[nodiscard]] inline Eigen::Matrix<double, Rows, Cols> ScaleByMaxAbs(
        const Eigen::Matrix<double, Rows, Cols>& matrix,
        double max_abs) noexcept {
    Eigen::Matrix<double, Rows, Cols> scaled;
    for (int r = 0; r < Rows; ++r) {
        for (int c = 0; c < Cols; ++c) {
            scaled(r, c) = matrix(r, c) / max_abs;
        }
    }
    return scaled;
}

} // namespace detail

[[nodiscard]] inline Eigen::Vector3f NarrowGpuDirection3(
        const Vector3& value,
        const Eigen::Vector3f& fallback = Eigen::Vector3f{0.0f, 0.0f, 1.0f}) noexcept {
    const Vector3d d = value.template cast<double>();
    if (!d.allFinite()) {
        return fallback;
    }
    const double max_abs = d.cwiseAbs().maxCoeff();
    if (!(max_abs > 0.0) || !std::isfinite(max_abs)) {
        return fallback;
    }
    const Vector3d scaled = detail::ScaleByMaxAbs(d, max_abs);
    const double norm = scaled.norm();
    if (!(norm > 0.0) || !std::isfinite(norm)) {
        return fallback;
    }
    return detail::ScaleByMaxAbs(scaled, norm).template cast<float>();
}

// Preserves normal-range finite vertex normals verbatim (including zero normals
// that instruct shaders to fall back to geometric normals), rescales finite
// out-of-range normals in double to keep their direction, and zeros non-finite.
[[nodiscard]] inline Eigen::Vector3f NarrowGpuVertexNormal(const Vector3& value) noexcept {
    const Vector3d d = value.template cast<double>();
    if (!d.allFinite()) {
        return Eigen::Vector3f::Zero();
    }
    const double max_abs = d.cwiseAbs().maxCoeff();
    if (max_abs <= static_cast<double>(kMaxGpuCoordinate)) {
        return d.template cast<float>();
    }
    const Vector3d scaled = detail::ScaleByMaxAbs(d, max_abs);
    const double norm = scaled.norm();
    if (!(norm > 0.0) || !std::isfinite(norm)) {
        return Eigen::Vector3f::Zero();
    }
    return detail::ScaleByMaxAbs(scaled, norm).template cast<float>();
}

// Preserves normal-range finite vertex tangents verbatim (including zero
// tangents that explicitly disable tangent-space perturbation).
[[nodiscard]] inline Eigen::Vector4f NarrowGpuVertexTangent(const Vector4& value) noexcept {
    const Eigen::Vector3f xyz = NarrowGpuVertexNormal(value.template head<3>());
    const double w = static_cast<double>(value.w());
    float safe_w = 1.0f;
    if (std::isnan(w)) {
        safe_w = 1.0f;
    } else if (std::abs(w) <= static_cast<double>(kMaxGpuNormalScale)) {
        safe_w = static_cast<float>(w);
    } else {
        safe_w = w < 0.0 ? -1.0f : 1.0f;
    }
    return Eigen::Vector4f{xyz.x(), xyz.y(), xyz.z(), safe_w};
}

[[nodiscard]] inline std::pair<float, float> NarrowGpuSpotCosines(
        RealType inner_degrees,
        RealType outer_degrees) noexcept {
    double inner_d = static_cast<double>(inner_degrees);
    double outer_d = static_cast<double>(outer_degrees);
    if (!std::isfinite(outer_d)) {
        outer_d = 45.0;
    }
    outer_d = std::clamp(outer_d, 0.1, 89.9);
    if (!std::isfinite(inner_d)) {
        inner_d = 0.0;
    }
    inner_d = std::clamp(inner_d, 0.0, outer_d);
    const float inner_cos = std::clamp(
            static_cast<float>(std::cos(inner_d * (Math_PI / 180.0))), -1.0f, 1.0f);
    const float outer_cos = std::clamp(
            static_cast<float>(std::cos(outer_d * (Math_PI / 180.0))), -1.0f, inner_cos);
    return {inner_cos, outer_cos};
}

// Matrix3 used for direction/normal transformations (normal_matrix,
// environment_rotation). Uniform rescaling by max-abs preserves transformed
// directions after shader normalization and avoids both float32 overflow and
// float32 underflow to zero.
[[nodiscard]] inline Eigen::Matrix3f NarrowGpuDirectionMatrix3(const Matrix3& matrix) noexcept {
    const Matrix3d d = matrix.template cast<double>();
    if (!d.allFinite()) {
        return Eigen::Matrix3f::Identity();
    }
    const double max_abs = d.cwiseAbs().maxCoeff();
    if (max_abs == 0.0 ||
        (max_abs >= static_cast<double>(kMinGpuRescaleThreshold) &&
         max_abs <= static_cast<double>(kMaxGpuMatrixEntry))) {
        return d.template cast<float>();
    }
    return detail::ScaleByMaxAbs(d, max_abs).template cast<float>();
}

[[nodiscard]] inline Eigen::Matrix3f ComputeSafeNormalMatrix3(const Matrix4& model) noexcept {
    const Eigen::Matrix3d linear_d = model.template block<3, 3>(0, 0).template cast<double>();
    if (!linear_d.allFinite()) {
        return Eigen::Matrix3f::Identity();
    }
    // Fast path for rigid / uniformly scaled (including reflected) transforms
    // where A^T A = s^2 I with s in (1e-6, 1e6), well inside float32 normal
    // range [kMinGpuRescaleThreshold, kMaxGpuMatrixEntry]. Checking max_abs
    // first avoids squaring extreme scales (e.g. 1e200) and triggering FE_OVERFLOW.
    const double linear_max_abs = linear_d.cwiseAbs().maxCoeff();
    if (linear_max_abs > 1.0e-6 && linear_max_abs < 1.0e6) {
        const Eigen::Vector3d c0 = linear_d.col(0);
        const Eigen::Vector3d c1 = linear_d.col(1);
        const Eigen::Vector3d c2 = linear_d.col(2);
        const double n0 = c0.squaredNorm();
        const double n1 = c1.squaredNorm();
        const double n2 = c2.squaredNorm();
        if (n0 > 1.0e-12 && n0 < 1.0e12) {
            const double tol = 1.0e-12 * n0;
            if (std::abs(n1 - n0) <= tol && std::abs(n2 - n0) <= tol &&
                std::abs(c0.dot(c1)) <= tol && std::abs(c0.dot(c2)) <= tol &&
                std::abs(c1.dot(c2)) <= tol) {
                const Eigen::Matrix3d fast_inv_t = linear_d * (1.0 / n0);
                if (fast_inv_t.allFinite()) {
                    return fast_inv_t.cast<float>();
                }
            }
        }
    }
    // Column-equilibrate linear_d = equilibrated * diag(col_scales) so valid
    // non-uniform scales (e.g. (10000, 0.005, 0.005)) or extreme uniform scales
    // (1e100 / 1e-100) do not artificially collapse determinant/pivot checks.
    double col_scales[3];
    Eigen::Matrix3d equilibrated;
    for (int c = 0; c < 3; ++c) {
        const double col_max = linear_d.col(c).cwiseAbs().maxCoeff();
        if (!(col_max > 0.0) || !std::isfinite(col_max)) {
            return Eigen::Matrix3f::Identity();
        }
        col_scales[c] = col_max;
        for (int r = 0; r < 3; ++r) {
            equilibrated(r, c) = linear_d(r, c) / col_max;
        }
    }

    Eigen::FullPivLU<Eigen::Matrix3d> lu(equilibrated);
    lu.setThreshold(1.0e-12);
    if (!lu.isInvertible()) {
        return Eigen::Matrix3f::Identity();
    }
    const Eigen::Matrix3d inv_equilibrated = lu.inverse();
    if (!inv_equilibrated.allFinite()) {
        return Eigen::Matrix3f::Identity();
    }
    const double residual =
            (equilibrated * inv_equilibrated - Eigen::Matrix3d::Identity()).cwiseAbs().maxCoeff();
    if (!std::isfinite(residual) || residual > 1.0e-3) {
        return Eigen::Matrix3f::Identity();
    }

    // (linear_d^{-1})^T = (equilibrated^{-1})^T * diag(1 / col_scales).
    // Pre-multiplying by min_col > 0 keeps column weights in (0, 1] without
    // overflow and preserves exact sign (including reflections with det < 0).
    const double min_col = std::min(col_scales[0], std::min(col_scales[1], col_scales[2]));
    const double max_col = std::max(col_scales[0], std::max(col_scales[1], col_scales[2]));
    Eigen::Matrix3d scaled_inv_t;
    for (int c = 0; c < 3; ++c) {
        const double col_weight = min_col / col_scales[c];
        for (int r = 0; r < 3; ++r) {
            scaled_inv_t(r, c) = inv_equilibrated(c, r) * col_weight;
        }
    }
    if (!scaled_inv_t.allFinite()) {
        return Eigen::Matrix3f::Identity();
    }
    const double inv_max = scaled_inv_t.cwiseAbs().maxCoeff();
    if (!(inv_max > 0.0) || !std::isfinite(inv_max)) {
        return Eigen::Matrix3f::Identity();
    }

    if (min_col >= static_cast<double>(kMinGpuRescaleThreshold) &&
        max_col <= static_cast<double>(kMaxGpuMatrixEntry)) {
        const double unscaled_max = inv_max / min_col;
        if (unscaled_max >= static_cast<double>(kMinGpuRescaleThreshold) &&
            unscaled_max <= static_cast<double>(kMaxGpuMatrixEntry)) {
            const Eigen::Matrix3d unscaled_inv_t = detail::ScaleByMaxAbs(scaled_inv_t, min_col);
            if (unscaled_inv_t.allFinite()) {
                return unscaled_inv_t.cast<float>();
            }
        }
    }
    return detail::ScaleByMaxAbs(scaled_inv_t, inv_max).cast<float>();
}

// Affine Matrix4 (model, view): preserves linear 3x3 when representable and
// saturates only overflowing translations in double before casting to float32
// (avoiding intermediate float32 FE_OVERFLOW); falls back to identity if
// non-finite or if the linear/bottom block itself overflows float32 bounds.
[[nodiscard]] inline Eigen::Matrix4f NarrowGpuAffineMatrix4(const Matrix4& matrix) noexcept {
    const Matrix4d d = matrix.template cast<double>();
    if (!d.allFinite()) {
        return Eigen::Matrix4f::Identity();
    }
    const double limit = static_cast<double>(kMaxGpuMatrixEntry);
    if (d.cwiseAbs().maxCoeff() <= limit) {
        return d.template cast<float>();
    }
    const double linear_max = d.block<3, 3>(0, 0).cwiseAbs().maxCoeff();
    const double bottom_max = d.row(3).cwiseAbs().maxCoeff();
    if (linear_max <= limit && bottom_max <= limit) {
        const double coord_limit = static_cast<double>(kMaxGpuCoordinate);
        Matrix4d clamped = d;
        clamped(0, 3) = std::clamp(d(0, 3), -coord_limit, coord_limit);
        clamped(1, 3) = std::clamp(d(1, 3), -coord_limit, coord_limit);
        clamped(2, 3) = std::clamp(d(2, 3), -coord_limit, coord_limit);
        return clamped.template cast<float>();
    }
    return Eigen::Matrix4f::Identity();
}

// Projective Matrix4 (projection, view_projection, inverse_view_projection,
// light_view_projection): homogeneous coordinates clip.xyz / clip.w are
// invariant under non-zero scalar multiplication, so uniform rescaling in
// double preserves exact projection/unprojection when entries exceed float32.
[[nodiscard]] inline Eigen::Matrix4f NarrowGpuProjectiveMatrix4(const Matrix4& matrix) noexcept {
    const Matrix4d d = matrix.template cast<double>();
    if (!d.allFinite()) {
        return Eigen::Matrix4f::Identity();
    }
    const double max_abs = d.cwiseAbs().maxCoeff();
    if (max_abs == 0.0 ||
        (max_abs >= static_cast<double>(kMinGpuRescaleThreshold) &&
         max_abs <= static_cast<double>(kMaxGpuMatrixEntry))) {
        return d.template cast<float>();
    }
    return detail::ScaleByMaxAbs(d, max_abs).template cast<float>();
}

// Scale-invariant projective inverse of view_projection: normalizes overall
// matrix scale before determinant/inversion so equivalent scaled VP matrices
// (e.g. VP * 1e100 or VP * 1e-100) never spuriously fall back to Identity, and
// returns a unit-infinity-norm float32 matrix preserving exact homogeneous rays.
[[nodiscard]] inline Eigen::Matrix4f ComputeSafeInverseViewProjection(
        const Matrix4& view_projection) noexcept {
    const Matrix4d vp_d = view_projection.template cast<double>();
    if (!vp_d.allFinite()) {
        return Eigen::Matrix4f::Identity();
    }
    const double vp_max = vp_d.cwiseAbs().maxCoeff();
    if (!(vp_max > 0.0) || !std::isfinite(vp_max)) {
        return Eigen::Matrix4f::Identity();
    }
    const Matrix4d scaled_vp = detail::ScaleByMaxAbs(vp_d, vp_max);
    const double det = scaled_vp.determinant();
    if (!std::isfinite(det) || det == 0.0) {
        return Eigen::Matrix4f::Identity();
    }
    const Matrix4d inv_scaled = scaled_vp.inverse();
    if (!inv_scaled.allFinite()) {
        return Eigen::Matrix4f::Identity();
    }
    const double inv_max = inv_scaled.cwiseAbs().maxCoeff();
    if (!(inv_max > 0.0) || !std::isfinite(inv_max)) {
        return Eigen::Matrix4f::Identity();
    }
    return detail::ScaleByMaxAbs(inv_scaled, inv_max).template cast<float>();
}

// Reference float32 projective ray unprojection matching Luisa trace_kernel and
// product_kernel. Preserves exact ray directions across arbitrary non-zero
// homogeneous w (including ultra-far clip planes where |w| << 1e-6 and infinite
// far planes where w == 0) without dividing by small w or collapsing direction.
[[nodiscard]] inline Eigen::Vector3f UnprojectRayDirectionFloat32(
        const Eigen::Matrix4f& inverse_view_projection,
        const Eigen::Vector2f& ndc,
        const Eigen::Vector3f& fallback = Eigen::Vector3f{0.0f, 0.0f, -1.0f}) noexcept {
    const Eigen::Vector4f near_h =
            inverse_view_projection * Eigen::Vector4f{ndc.x(), ndc.y(), -1.0f, 1.0f};
    const Eigen::Vector4f far_h =
            inverse_view_projection * Eigen::Vector4f{ndc.x(), ndc.y(), 1.0f, 1.0f};
    if (!near_h.allFinite() || !far_h.allFinite()) {
        return fallback;
    }
    const float near_max = near_h.cwiseAbs().maxCoeff();
    const float far_max = far_h.cwiseAbs().maxCoeff();
    if (!(near_max > 0.0f) || !(far_max > 0.0f)) {
        return fallback;
    }
    const Eigen::Vector4f near_n = near_h / near_max;
    const Eigen::Vector4f far_n = far_h / far_max;
    Eigen::Vector3f dir = near_n.w() * far_n.head<3>() - far_n.w() * near_n.head<3>();
    const bool opposite_w_sign = ((near_n.w() > 0.0f) && (far_n.w() < 0.0f)) ||
                                 ((near_n.w() < 0.0f) && (far_n.w() > 0.0f));
    if (opposite_w_sign) {
        dir = -dir;
    }
    const float dir_max = dir.cwiseAbs().maxCoeff();
    if (!(dir_max > 0.0f) || !std::isfinite(dir_max)) {
        return fallback;
    }
    const Eigen::Vector3f scaled_dir = dir / dir_max;
    const float len2 = scaled_dir.squaredNorm();
    if (!(len2 > 0.0f) || !std::isfinite(len2)) {
        return fallback;
    }
    return scaled_dir / std::sqrt(len2);
}

// Reference float32 exposure + ACES helpers matching GLSL default_mesh.frag
// and Luisa luisa_shaders.cpp bit-for-bit.
[[nodiscard]] inline float SafeExposeForAcesFloat32(float radiance, float exposure) noexcept {
    if (std::isnan(radiance) || std::isnan(exposure) || radiance <= 0.0f || exposure <= 0.0f) {
        return 0.0f;
    }
    if (std::isinf(radiance) || std::isinf(exposure)) {
        return kGpuAcesInputMax;
    }
    const float max_radiance = kGpuAcesInputMax / exposure;
    if (radiance >= max_radiance) {
        return kGpuAcesInputMax;
    }
    return std::clamp(radiance * exposure, 0.0f, kGpuAcesInputMax);
}

[[nodiscard]] inline float AcesFilmChannelFloat32(float x) noexcept {
    if (std::isnan(x) || x <= 0.0f) {
        return 0.0f;
    }
    if (std::isinf(x) || x >= kGpuAcesInputMax) {
        return 1.0f;
    }
    return std::clamp((x * (2.51f * x + 0.03f)) /
                      (x * (2.43f * x + 0.59f) + 0.14f),
                      0.0f,
                      1.0f);
}

} // namespace gobot::rendering
