/*
 * Gobot standalone control SDK core implementation (M1.1 foundation).
 *
 * Compiled with `-ffp-contract=off -fno-fast-math` and hidden default symbol
 * visibility (`-fvisibility=hidden`), pinned to curated vendored Eigen 3.4.0
 * with `EIGEN_MPL2_ONLY`.
 *
 * Copyright (c) 2021-2026, RobSimulatorGroup.
 * SPDX-License-Identifier: Apache-2.0
 */

#if defined(__FAST_MATH__)
#error "Gobot control SDK must not be compiled with -ffast-math or -Ofast"
#endif
#if defined(__FINITE_MATH_ONLY__) && (__FINITE_MATH_ONLY__ != 0)
#error "Gobot control SDK requires strict IEEE-754 NaN/Inf semantics (-fno-finite-math-only)"
#endif

#if defined(__clang__)
#pragma STDC FP_CONTRACT OFF
#endif

#include "gobot/control/c_api.h"

#include <cmath>
#include <cstddef>

#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-anon-enum-enum-conversion"
#endif
#include <Eigen/Cholesky>
#include <Eigen/Core>
#if defined(__clang__)
#pragma clang diagnostic pop
#endif

static_assert(sizeof(double) == 8, "Gobot control SDK requires IEEE-754 64-bit double");
static_assert(EIGEN_WORLD_VERSION == 3 && EIGEN_MAJOR_VERSION == 4 && EIGEN_MINOR_VERSION == 0,
              "Gobot control SDK requires pinned vendored Eigen 3.4.0");

#ifndef EIGEN_MPL2_ONLY
#error "Gobot control SDK must be compiled with EIGEN_MPL2_ONLY"
#endif

namespace {

constexpr double kSymmetryAbsTol = 1e-12;
constexpr double kSymmetryRelTol = 1e-12;
constexpr double kMinSpdPivot = 1e-14;

inline bool AllFinite(const double* values, std::size_t count) noexcept {
    for (std::size_t i = 0; i < count; ++i) {
        if (!std::isfinite(values[i])) {
            return false;
        }
    }
    return true;
}

}  // namespace

extern "C" {

uint32_t gobot_abi_version(void) {
    return GOBOT_CONTROL_ABI_VERSION;
}

uint64_t gobot_build_features_mask(void) {
    uint64_t mask = GOBOT_FEATURE_CONTROL_F64;
    /* GOBOT_FEATURE_ALLOC_CHECK intentionally remains 0 in M1.1 until real
     * C++/Eigen allocation instrumentation and positive-control probes land in M1.3. */
#if defined(GOBOT_CONTROL_SHARED)
    mask |= GOBOT_FEATURE_SHARED_LIB;
#endif
    return mask;
}

const char* gobot_version_string(void) {
#if defined(GOBOT_CONTROL_VERSION_STRING)
    return GOBOT_CONTROL_VERSION_STRING;
#else
    return "0.0.0";
#endif
}

gobot_status_t gobot_get_build_info(gobot_build_info_t* out_info) {
    if (out_info == nullptr) {
        return GOBOT_STATUS_INVALID_ARGUMENT;
    }
    out_info->abi_version = gobot_abi_version();
    out_info->version_major = static_cast<uint32_t>(GOBOT_CONTROL_VERSION_MAJOR);
    out_info->version_minor = static_cast<uint32_t>(GOBOT_CONTROL_VERSION_MINOR);
    out_info->version_patch = static_cast<uint32_t>(GOBOT_CONTROL_VERSION_PATCH);
    out_info->eigen_world_version = static_cast<uint32_t>(EIGEN_WORLD_VERSION);
    out_info->eigen_major_version = static_cast<uint32_t>(EIGEN_MAJOR_VERSION);
    out_info->eigen_minor_version = static_cast<uint32_t>(EIGEN_MINOR_VERSION);
    out_info->features_mask = gobot_build_features_mask();
    return GOBOT_STATUS_OK;
}

gobot_status_t gobot_control_solve_spd_3x3(
    const double a_col_major[9],
    const double b[3],
    double x_out[3]) {
    if (a_col_major == nullptr || b == nullptr || x_out == nullptr) {
        return GOBOT_STATUS_INVALID_ARGUMENT;
    }
    if (!AllFinite(a_col_major, 9) || !AllFinite(b, 3)) {
        return GOBOT_STATUS_NON_FINITE;
    }

    const Eigen::Map<const Eigen::Matrix3d> a_map(a_col_major);
    const Eigen::Map<const Eigen::Vector3d> b_map(b);

    const double max_abs = a_map.cwiseAbs().maxCoeff();
    const double sym_err = (a_map - a_map.transpose()).cwiseAbs().maxCoeff();
    if (sym_err > kSymmetryAbsTol + kSymmetryRelTol * max_abs) {
        return GOBOT_STATUS_INVALID_ARGUMENT;
    }

    const Eigen::Matrix3d a_sym = 0.5 * (a_map + a_map.transpose());
    const Eigen::LDLT<Eigen::Matrix3d> ldlt(a_sym);
    if (ldlt.info() != Eigen::Success || !ldlt.isPositive()) {
        return GOBOT_STATUS_NUMERICAL_ERROR;
    }
    const Eigen::Vector3d d = ldlt.vectorD();
    if (!d.allFinite() || d.minCoeff() <= kMinSpdPivot * (1.0 + max_abs)) {
        return GOBOT_STATUS_NUMERICAL_ERROR;
    }

    const Eigen::Vector3d x = ldlt.solve(b_map);
    if (!x.allFinite()) {
        return GOBOT_STATUS_NUMERICAL_ERROR;
    }

    x_out[0] = x(0);
    x_out[1] = x(1);
    x_out[2] = x(2);
    return GOBOT_STATUS_OK;
}

gobot_status_t gobot_control_fma_probe(
    double a,
    double b,
    double c,
    double* fma_out,
    double* separated_out) {
    if (fma_out == nullptr || separated_out == nullptr) {
        return GOBOT_STATUS_INVALID_ARGUMENT;
    }
    if (!std::isfinite(a) || !std::isfinite(b) || !std::isfinite(c)) {
        return GOBOT_STATUS_NON_FINITE;
    }

    const double fused = std::fma(a, b, c);
    const double product = a * b;
    const double separated = product + c;
    if (!std::isfinite(fused) || !std::isfinite(separated)) {
        return GOBOT_STATUS_NUMERICAL_ERROR;
    }

    *fma_out = fused;
    *separated_out = separated;
    return GOBOT_STATUS_OK;
}

}  // extern "C"
