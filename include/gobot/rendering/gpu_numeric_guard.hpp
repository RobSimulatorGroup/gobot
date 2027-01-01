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

[[nodiscard]] inline Eigen::Vector3f NarrowGpuDirection3(
        const Vector3& value,
        const Eigen::Vector3f& fallback = Eigen::Vector3f{0.0f, 0.0f, 1.0f}) noexcept {
    const Vector3d d = value.template cast<double>();
    if (!d.allFinite()) {
        return fallback;
    }
    const double max_abs = d.cwiseAbs().maxCoeff();
    if (!(max_abs > 0.0)) {
        return fallback;
    }
    const Vector3d scaled = d / max_abs;
    const double norm = scaled.norm();
    if (!(norm > 0.0) || !std::isfinite(norm)) {
        return fallback;
    }
    return (scaled / norm).template cast<float>();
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
    const Vector3d scaled = d / max_abs;
    const double norm = scaled.norm();
    if (!(norm > 0.0) || !std::isfinite(norm)) {
        return Eigen::Vector3f::Zero();
    }
    return (scaled / norm).template cast<float>();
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
    return (d / max_abs).template cast<float>();
}

[[nodiscard]] inline Eigen::Matrix3f ComputeSafeNormalMatrix3(const Matrix4& model) noexcept {
    const Matrix3 linear = model.template block<3, 3>(0, 0);
    if (!linear.allFinite()) {
        return Eigen::Matrix3f::Identity();
    }
    const Matrix3d linear_d = linear.template cast<double>();
    const double det = linear_d.determinant();
    if (!std::isfinite(det) || std::abs(det) <= static_cast<double>(CMP_EPSILON)) {
        return Eigen::Matrix3f::Identity();
    }
    const Matrix3d inverse_transpose = linear_d.inverse().transpose();
    if (!inverse_transpose.allFinite()) {
        return Eigen::Matrix3f::Identity();
    }
    const double max_abs = inverse_transpose.cwiseAbs().maxCoeff();
    if (max_abs == 0.0) {
        return Eigen::Matrix3f::Identity();
    }
    if (max_abs >= static_cast<double>(kMinGpuRescaleThreshold) &&
        max_abs <= static_cast<double>(kMaxGpuMatrixEntry)) {
        return inverse_transpose.template cast<float>();
    }
    return (inverse_transpose / max_abs).template cast<float>();
}

// Affine Matrix4 (model, view): preserves linear 3x3 when representable and
// saturates only overflowing translations; falls back to identity if non-finite
// or if the linear block itself overflows float32 bounds.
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
        Eigen::Matrix4f result = d.template cast<float>();
        result(0, 3) = NarrowGpuCoordinate(static_cast<RealType>(d(0, 3)));
        result(1, 3) = NarrowGpuCoordinate(static_cast<RealType>(d(1, 3)));
        result(2, 3) = NarrowGpuCoordinate(static_cast<RealType>(d(2, 3)));
        return result;
    }
    return Eigen::Matrix4f::Identity();
}

// Projective Matrix4 (projection, view_projection, inverse_view_projection,
// light_view_projection): homogeneous coordinates clip.xyz / clip.w are
// invariant under positive scalar multiplication, so uniform rescaling in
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
    return (d / max_abs).template cast<float>();
}

[[nodiscard]] inline Eigen::Matrix4f ComputeSafeInverseViewProjection(
        const Matrix4& view_projection) noexcept {
    const Matrix4d vp_d = view_projection.template cast<double>();
    if (!vp_d.allFinite()) {
        return Eigen::Matrix4f::Identity();
    }
    const double det = vp_d.determinant();
    if (!std::isfinite(det) || std::abs(det) <= 0.0) {
        return Eigen::Matrix4f::Identity();
    }
    const Matrix4d inv_d = vp_d.inverse();
    if (!inv_d.allFinite()) {
        return Eigen::Matrix4f::Identity();
    }
    const double max_abs = inv_d.cwiseAbs().maxCoeff();
    if (max_abs == 0.0) {
        return Eigen::Matrix4f::Identity();
    }
    if (max_abs >= static_cast<double>(kMinGpuRescaleThreshold) &&
        max_abs <= static_cast<double>(kMaxGpuMatrixEntry)) {
        return inv_d.template cast<float>();
    }
    return (inv_d / max_abs).template cast<float>();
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
