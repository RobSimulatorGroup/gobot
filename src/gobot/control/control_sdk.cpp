/*
 * Gobot standalone control SDK core implementation (M1.2 C ABI v1.0).
 *
 * Compiled with `-ffp-contract=off -fno-fast-math` and hidden default symbol
 * visibility (`-fvisibility=hidden`), pinned to curated vendored Eigen 3.4.0
 * with `EIGEN_MPL2_ONLY`.
 *
 * Guarantees:
 * - Zero C++ exceptions escape any `extern "C"` entry point.
 * - Zero heap allocations in hot-loop numerical entry points or workspace init.
 * - Strict IEEE-754 f64 arithmetic with explicit `std::fma()` preserved.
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

#include <cfenv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
#include <xmmintrin.h>
#endif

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
static_assert(sizeof(gobot_status_t) == 4, "gobot_status_t must be 32-bit int32_t");
static_assert(sizeof(gobot_build_info_t) == 48, "gobot_build_info_t layout changed");
static_assert(offsetof(gobot_build_info_t, features_mask) == 40,
              "gobot_build_info_t features_mask offset changed");
static_assert(sizeof(gobot_handshake_requirements_t) == 32,
              "gobot_handshake_requirements_t layout changed");
static_assert(offsetof(gobot_handshake_requirements_t, required_features) == 16,
              "gobot_handshake_requirements_t required_features offset changed");
static_assert(sizeof(gobot_workspace_layout_t) == 24,
              "gobot_workspace_layout_t layout changed");
static_assert(sizeof(gobot_spd_solve_metrics_t) == 24,
              "gobot_spd_solve_metrics_t layout changed");
static_assert(sizeof(void*) != 8 || sizeof(gobot_workspace_t) == 24,
              "gobot_workspace_t 64-bit layout changed");
static_assert(sizeof(void*) != 8 || sizeof(gobot_spd_solve_desc_t) == 56,
              "gobot_spd_solve_desc_t 64-bit layout changed");
static_assert(EIGEN_WORLD_VERSION == 3 && EIGEN_MAJOR_VERSION == 4 && EIGEN_MINOR_VERSION == 0,
              "Gobot control SDK requires pinned vendored Eigen 3.4.0");

#ifndef EIGEN_MPL2_ONLY
#error "Gobot control SDK must be compiled with EIGEN_MPL2_ONLY"
#endif

namespace {

constexpr double kSymmetryAbsTol = 1e-12;
constexpr double kSymmetryRelTol = 1e-12;
constexpr double kMinSpdPivot = 1e-14;

constexpr std::uint64_t kWorkspaceAlignBytes = 64ULL;
constexpr std::uint64_t kSpdWorkspaceMagic = 0x474F424F54535044ULL; /* "GOBOTSPD" */

struct alignas(64) SpdWorkspaceHeader {
    std::uint64_t magic;
    std::uint32_t abi_major;
    std::uint32_t max_dim;
    std::uint64_t total_bytes;
    std::uint64_t matrix_offset;
    std::uint64_t vec_offset;
    std::uint64_t reserved[3];
};

static_assert(sizeof(SpdWorkspaceHeader) == 64, "SpdWorkspaceHeader must fit one 64B cache line");
static_assert(alignof(SpdWorkspaceHeader) == 64, "SpdWorkspaceHeader alignment mismatch");

constexpr std::uint64_t RoundUpAlign(std::uint64_t value, std::uint64_t align) noexcept {
    return (value + (align - 1ULL)) & ~(align - 1ULL);
}

inline bool ComputeSpdLayout(std::uint32_t max_dim,
                             std::uint64_t& matrix_offset,
                             std::uint64_t& vec_offset,
                             std::uint64_t& total_bytes) noexcept {
    if (max_dim == 0U || max_dim > GOBOT_CONTROL_MAX_SPD_DIM) {
        return false;
    }
    const std::uint64_t n = static_cast<std::uint64_t>(max_dim);
    const std::uint64_t matrix_bytes = n * n * static_cast<std::uint64_t>(sizeof(double));
    const std::uint64_t vec_bytes = n * static_cast<std::uint64_t>(sizeof(double));
    matrix_offset = sizeof(SpdWorkspaceHeader);
    vec_offset = matrix_offset + RoundUpAlign(matrix_bytes, kWorkspaceAlignBytes);
    total_bytes = vec_offset + RoundUpAlign(vec_bytes, kWorkspaceAlignBytes);
    return true;
}

inline bool AllFinite(const double* values, std::size_t count) noexcept {
    for (std::size_t i = 0; i < count; ++i) {
        if (!std::isfinite(values[i])) {
            return false;
        }
    }
    return true;
}

inline double DoubleFromBits(std::uint64_t bits) noexcept {
    double value = 0.0;
    std::memcpy(&value, &bits, sizeof(double));
    return value;
}

inline std::uint64_t DoubleToBits(double value) noexcept {
    std::uint64_t bits = 0ULL;
    std::memcpy(&bits, &value, sizeof(std::uint64_t));
    return bits;
}

/* Behavioral IEEE-754 f64 FP-environment check (zero heap allocations):
 * verifies round-to-nearest-even (FE_TONEAREST), ties-to-even, subnormal
 * output preservation (no FTZ), and subnormal input preservation (no DAZ). */
inline bool CheckThreadFpEnvBehavioral() noexcept {
    if (std::fegetround() != FE_TONEAREST) {
        return false;
    }

    const volatile double one = 1.0;
    const volatile double neg_one = -1.0;
    const volatile double tiny = DoubleFromBits(0x3C30000000000000ULL); /* 2^-60 */
    if ((one + tiny) != 1.0 || (one - tiny) != 1.0 ||
        (neg_one - tiny) != -1.0 || (neg_one + tiny) != -1.0) {
        return false;
    }

    const volatile double half_ulp = DoubleFromBits(0x3CA0000000000000ULL); /* 2^-53 */
    const volatile double one_plus_ulp = DoubleFromBits(0x3FF0000000000001ULL); /* 1 + 2^-52 */
    const double one_plus_two_ulp = DoubleFromBits(0x3FF0000000000002ULL); /* 1 + 2^-51 */
    if ((one + half_ulp) != 1.0 || (one_plus_ulp + half_ulp) != one_plus_two_ulp) {
        return false;
    }

    /* FTZ check: normal * normal -> exact subnormal 2^-1023. */
    constexpr std::uint64_t kSubnormalHalfMinBits = 0x0008000000000000ULL; /* 2^-1023 */
    const volatile double min_norm = std::numeric_limits<double>::min();
    const volatile double half = 0.5;
    const double sub_out = min_norm * half;
    if (DoubleToBits(sub_out) != kSubnormalHalfMinBits ||
        std::fpclassify(sub_out) != FP_SUBNORMAL) {
        return false;
    }

    /* DAZ check: subnormal input * 2.0 -> DBL_MIN (catches DAZ even when FTZ == 0). */
    const volatile double sub_in = DoubleFromBits(kSubnormalHalfMinBits);
    const volatile double two = 2.0;
    const double restored = sub_in * two;
    if (DoubleToBits(restored) != DoubleToBits(std::numeric_limits<double>::min())) {
        return false;
    }

    return true;
}

/* Ultra-fast per-call calling-thread FP control-register check (zero allocs,
 * zero FP status-flag mutation, no stale thread-local cache).
 * Rejects any non-FE_TONEAREST rounding mode, FTZ, or DAZ on the active thread. */
inline bool CheckThreadFpEnvFast() noexcept {
#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
    std::uint32_t mxcsr = 0U;
    std::uint16_t x87_cw = 0U;
    __asm__ __volatile__("stmxcsr %0" : "=m"(mxcsr));
    __asm__ __volatile__("fnstcw %0" : "=m"(x87_cw));
    /* MXCSR: bit 6 = DAZ (0x0040), bits 14:13 = RC (0x6000), bit 15 = FTZ (0x8000).
     * x87 CW: bits 11:10 = RC (0x0C00). All must be 0 for strict FE_TONEAREST. */
    constexpr std::uint32_t kMxcsrForbiddenMask = 0xE040U;
    constexpr std::uint16_t kX87RcMask = 0x0C00U;
    return ((mxcsr & kMxcsrForbiddenMask) == 0U) && ((x87_cw & kX87RcMask) == 0U);
#elif defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
    const unsigned int mxcsr = _mm_getcsr();
    constexpr unsigned int kMxcsrForbiddenMask = 0xE040U;
    return ((mxcsr & kMxcsrForbiddenMask) == 0U) && (std::fegetround() == FE_TONEAREST);
#elif (defined(__aarch64__) || defined(_M_ARM64)) && (defined(__GNUC__) || defined(__clang__))
    std::uint64_t fpcr = 0ULL;
    __asm__ __volatile__("mrs %0, fpcr" : "=r"(fpcr));
    /* FPCR: bits 23:22 = RMode, bit 24 = FZ, bit 2 = FIZ (FEAT_AFP), bit 1 = AH (FEAT_AFP). */
    constexpr std::uint64_t kFpcrForbiddenMask =
        (3ULL << 22) | (1ULL << 24) | (1ULL << 2) | (1ULL << 1);
    return (fpcr & kFpcrForbiddenMask) == 0ULL;
#else
    return CheckThreadFpEnvBehavioral();
#endif
}

inline bool IsAligned(const void* ptr, std::uint64_t align) noexcept {
    return (reinterpret_cast<std::uintptr_t>(ptr) % static_cast<std::uintptr_t>(align)) == 0U;
}

inline bool RangesOverlap(const void* a, std::size_t a_bytes,
                          const void* b, std::size_t b_bytes) noexcept {
    if (a_bytes == 0U || b_bytes == 0U || a == nullptr || b == nullptr) {
        return false;
    }
    const std::uintptr_t a_start = reinterpret_cast<std::uintptr_t>(a);
    const std::uintptr_t b_start = reinterpret_cast<std::uintptr_t>(b);
    if (a_start > std::numeric_limits<std::uintptr_t>::max() - a_bytes ||
        b_start > std::numeric_limits<std::uintptr_t>::max() - b_bytes) {
        return true;
    }
    const std::uintptr_t a_end = a_start + a_bytes;
    const std::uintptr_t b_end = b_start + b_bytes;
    return a_start < b_end && b_start < a_end;
}

inline gobot_status_t PopulateBuildInfo(gobot_build_info_t* out_info) noexcept {
    if (out_info == nullptr) {
        return GOBOT_STATUS_INVALID_ARGUMENT;
    }
    if (out_info->struct_size != static_cast<std::uint32_t>(sizeof(gobot_build_info_t))) {
        return GOBOT_STATUS_ABI_MISMATCH;
    }
    out_info->abi_major = gobot_abi_version();
    out_info->abi_minor = gobot_abi_minor_version();
    out_info->version_major = static_cast<std::uint32_t>(GOBOT_CONTROL_VERSION_MAJOR);
    out_info->version_minor = static_cast<std::uint32_t>(GOBOT_CONTROL_VERSION_MINOR);
    out_info->version_patch = static_cast<std::uint32_t>(GOBOT_CONTROL_VERSION_PATCH);
    out_info->eigen_world_version = static_cast<std::uint32_t>(EIGEN_WORLD_VERSION);
    out_info->eigen_major_version = static_cast<std::uint32_t>(EIGEN_MAJOR_VERSION);
    out_info->eigen_minor_version = static_cast<std::uint32_t>(EIGEN_MINOR_VERSION);
    out_info->reserved0 = 0U;
    out_info->features_mask = gobot_build_features_mask();
    return GOBOT_STATUS_OK;
}

inline gobot_status_t ValidateSpdWorkspace(const gobot_workspace_t* workspace,
                                           SpdWorkspaceHeader& out_header) noexcept {
    if (workspace == nullptr) {
        return GOBOT_STATUS_INVALID_ARGUMENT;
    }
    if (workspace->struct_size != static_cast<std::uint32_t>(sizeof(gobot_workspace_t))) {
        return GOBOT_STATUS_ABI_MISMATCH;
    }
    if (workspace->reserved0 != 0U || workspace->data == nullptr) {
        return GOBOT_STATUS_INVALID_ARGUMENT;
    }
    if (!IsAligned(workspace->data, kWorkspaceAlignBytes)) {
        return GOBOT_STATUS_MISALIGNED_BUFFER;
    }
    if (workspace->size_bytes < sizeof(SpdWorkspaceHeader)) {
        return GOBOT_STATUS_BUFFER_TOO_SMALL;
    }

    std::memcpy(&out_header, workspace->data, sizeof(SpdWorkspaceHeader));
    if (out_header.magic != kSpdWorkspaceMagic) {
        return GOBOT_STATUS_INVALID_ARGUMENT;
    }
    if (out_header.abi_major != GOBOT_CONTROL_ABI_MAJOR) {
        return GOBOT_STATUS_ABI_MISMATCH;
    }

    std::uint64_t expected_matrix_off = 0ULL;
    std::uint64_t expected_vec_off = 0ULL;
    std::uint64_t expected_total = 0ULL;
    if (!ComputeSpdLayout(out_header.max_dim, expected_matrix_off, expected_vec_off, expected_total)) {
        return GOBOT_STATUS_INVALID_ARGUMENT;
    }
    if (out_header.matrix_offset != expected_matrix_off ||
        out_header.vec_offset != expected_vec_off ||
        out_header.total_bytes != expected_total ||
        out_header.reserved[0] != 0ULL ||
        out_header.reserved[1] != 0ULL ||
        out_header.reserved[2] != 0ULL) {
        return GOBOT_STATUS_INVALID_ARGUMENT;
    }
    if (workspace->size_bytes < expected_total) {
        return GOBOT_STATUS_BUFFER_TOO_SMALL;
    }
    return GOBOT_STATUS_OK;
}

gobot_status_t SolveSpd3x3Impl(
    const double a_col_major[9],
    const double b[3],
    double x_out[3]) noexcept {
    if (!CheckThreadFpEnvFast()) {
        return GOBOT_STATUS_FP_ENV_ERROR;
    }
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

gobot_status_t SolveSpdWorkspaceImpl(
    gobot_workspace_t* workspace,
    const gobot_spd_solve_desc_t* desc,
    gobot_spd_solve_metrics_t* out_metrics) noexcept {
    if (!CheckThreadFpEnvFast()) {
        return GOBOT_STATUS_FP_ENV_ERROR;
    }
    SpdWorkspaceHeader header{};
    const gobot_status_t ws_status = ValidateSpdWorkspace(workspace, header);
    if (ws_status != GOBOT_STATUS_OK) {
        return ws_status;
    }

    if (desc == nullptr) {
        return GOBOT_STATUS_INVALID_ARGUMENT;
    }
    if (desc->struct_size != static_cast<std::uint32_t>(sizeof(gobot_spd_solve_desc_t))) {
        return GOBOT_STATUS_ABI_MISMATCH;
    }
    if (out_metrics != nullptr) {
        if (out_metrics->struct_size !=
            static_cast<std::uint32_t>(sizeof(gobot_spd_solve_metrics_t))) {
            return GOBOT_STATUS_ABI_MISMATCH;
        }
    }

    if (desc->dim == 0U) {
        return GOBOT_STATUS_INVALID_ARGUMENT;
    }
    if (desc->dim > header.max_dim) {
        return GOBOT_STATUS_CAPACITY_EXCEEDED;
    }

    const std::uint64_t n = static_cast<std::uint64_t>(desc->dim);
    const std::uint64_t n2 = n * n;
    if (desc->a_len != n2 || desc->b_len != n || desc->x_len != n) {
        return GOBOT_STATUS_DIMENSION_MISMATCH;
    }
    if (desc->a_col_major == nullptr || desc->b == nullptr || desc->x_out == nullptr) {
        return GOBOT_STATUS_INVALID_ARGUMENT;
    }

    const std::size_t a_bytes = static_cast<std::size_t>(n2) * sizeof(double);
    const std::size_t v_bytes = static_cast<std::size_t>(n) * sizeof(double);
    const std::size_t ws_bytes = static_cast<std::size_t>(header.total_bytes);

    if (RangesOverlap(workspace->data, ws_bytes, desc->a_col_major, a_bytes) ||
        RangesOverlap(workspace->data, ws_bytes, desc->b, v_bytes) ||
        RangesOverlap(workspace->data, ws_bytes, desc->x_out, v_bytes) ||
        RangesOverlap(desc->x_out, v_bytes, desc->a_col_major, a_bytes) ||
        RangesOverlap(desc->x_out, v_bytes, desc->b, v_bytes)) {
        return GOBOT_STATUS_INVALID_ARGUMENT;
    }
    if (out_metrics != nullptr &&
        (RangesOverlap(workspace->data, ws_bytes, out_metrics, sizeof(gobot_spd_solve_metrics_t)) ||
         RangesOverlap(desc->x_out, v_bytes, out_metrics, sizeof(gobot_spd_solve_metrics_t)))) {
        return GOBOT_STATUS_INVALID_ARGUMENT;
    }

    if (!AllFinite(desc->a_col_major, static_cast<std::size_t>(n2)) ||
        !AllFinite(desc->b, static_cast<std::size_t>(n))) {
        return GOBOT_STATUS_NON_FINITE;
    }

    const Eigen::Index dim = static_cast<Eigen::Index>(desc->dim);
    const Eigen::Map<const Eigen::MatrixXd> a_map(desc->a_col_major, dim, dim);

    double max_abs = 0.0;
    for (Eigen::Index col = 0; col < dim; ++col) {
        for (Eigen::Index row = 0; row < dim; ++row) {
            const double v = std::abs(a_map(row, col));
            if (v > max_abs) {
                max_abs = v;
            }
        }
    }

    const double sym_tol = kSymmetryAbsTol + kSymmetryRelTol * max_abs;
    for (Eigen::Index col = 0; col < dim; ++col) {
        for (Eigen::Index row = col + 1; row < dim; ++row) {
            const double diff = std::abs(a_map(row, col) - a_map(col, row));
            if (!std::isfinite(diff) || diff > sym_tol) {
                return GOBOT_STATUS_INVALID_ARGUMENT;
            }
        }
    }

    auto* ws_bytes_ptr = static_cast<std::uint8_t*>(workspace->data);
    auto* mat_buf = reinterpret_cast<double*>(ws_bytes_ptr + header.matrix_offset);
    auto* vec_buf = reinterpret_cast<double*>(ws_bytes_ptr + header.vec_offset);

    Eigen::Map<Eigen::MatrixXd> l_mat(mat_buf, dim, dim);
    Eigen::Map<Eigen::VectorXd> x_vec(vec_buf, dim);

    /* Symmetrize into caller-owned workspace buffer (zero heap allocation). */
    for (Eigen::Index col = 0; col < dim; ++col) {
        l_mat(col, col) = a_map(col, col);
        for (Eigen::Index row = col + 1; row < dim; ++row) {
            const double sym = 0.5 * a_map(row, col) + 0.5 * a_map(col, row);
            if (!std::isfinite(sym)) {
                return GOBOT_STATUS_NUMERICAL_ERROR;
            }
            l_mat(row, col) = sym;
            l_mat(col, row) = 0.0;
        }
    }

    /* Deterministic in-place unblocked Cholesky A = L * L^T (strictly zero heap/alloca). */
    const double pivot_threshold = kMinSpdPivot * (1.0 + max_abs);
    double min_pivot = std::numeric_limits<double>::infinity();
    for (Eigen::Index k = 0; k < dim; ++k) {
        double pivot = l_mat(k, k);
        for (Eigen::Index j = 0; j < k; ++j) {
            const double l_kj = l_mat(k, j);
            pivot -= l_kj * l_kj;
        }
        if (!std::isfinite(pivot) || pivot <= pivot_threshold) {
            return GOBOT_STATUS_NUMERICAL_ERROR;
        }
        if (pivot < min_pivot) {
            min_pivot = pivot;
        }
        const double l_kk = std::sqrt(pivot);
        if (!std::isfinite(l_kk) || l_kk <= 0.0) {
            return GOBOT_STATUS_NUMERICAL_ERROR;
        }
        l_mat(k, k) = l_kk;

        for (Eigen::Index i = k + 1; i < dim; ++i) {
            double sum = l_mat(i, k);
            for (Eigen::Index j = 0; j < k; ++j) {
                sum -= l_mat(i, j) * l_mat(k, j);
            }
            const double l_ik = sum / l_kk;
            if (!std::isfinite(l_ik)) {
                return GOBOT_STATUS_NUMERICAL_ERROR;
            }
            l_mat(i, k) = l_ik;
        }
    }

    /* Copy RHS into scratch vector and solve L * y = b, L^T * x = y in-place via Eigen. */
    std::memcpy(vec_buf, desc->b, v_bytes);
    l_mat.triangularView<Eigen::Lower>().solveInPlace(x_vec);
    l_mat.transpose().triangularView<Eigen::Upper>().solveInPlace(x_vec);

    if (!AllFinite(vec_buf, static_cast<std::size_t>(n))) {
        return GOBOT_STATUS_NUMERICAL_ERROR;
    }

    /* Compute max-abs residual ||A_sym * x - b||_inf without temporary allocations. */
    double max_abs_residual = 0.0;
    for (Eigen::Index row = 0; row < dim; ++row) {
        double ax_i = 0.0;
        for (Eigen::Index col = 0; col < dim; ++col) {
            const double a_rc = 0.5 * a_map(row, col) + 0.5 * a_map(col, row);
            ax_i += a_rc * x_vec(col);
        }
        const double r_i = std::abs(ax_i - desc->b[row]);
        if (!std::isfinite(r_i)) {
            return GOBOT_STATUS_NUMERICAL_ERROR;
        }
        if (r_i > max_abs_residual) {
            max_abs_residual = r_i;
        }
    }

    /* Commit outputs only after all checks succeed. */
    std::memcpy(desc->x_out, vec_buf, v_bytes);
    if (out_metrics != nullptr) {
        out_metrics->reserved0 = 0U;
        out_metrics->min_pivot = min_pivot;
        out_metrics->max_abs_residual = max_abs_residual;
    }
    return GOBOT_STATUS_OK;
}

}  // namespace

extern "C" {

uint32_t gobot_abi_version(void) {
    return GOBOT_CONTROL_ABI_MAJOR;
}

uint32_t gobot_abi_minor_version(void) {
    return GOBOT_CONTROL_ABI_MINOR;
}

uint64_t gobot_build_features_mask(void) {
    uint64_t mask = GOBOT_FEATURE_CONTROL_F64;
    /* GOBOT_FEATURE_ALLOC_CHECK intentionally remains 0 until real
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

const char* gobot_status_string(gobot_status_t status) {
    switch (status) {
        case GOBOT_STATUS_OK:
            return "OK";
        case GOBOT_STATUS_INVALID_ARGUMENT:
            return "INVALID_ARGUMENT";
        case GOBOT_STATUS_NON_FINITE:
            return "NON_FINITE";
        case GOBOT_STATUS_NUMERICAL_ERROR:
            return "NUMERICAL_ERROR";
        case GOBOT_STATUS_UNSUPPORTED:
            return "UNSUPPORTED";
        case GOBOT_STATUS_ABI_MISMATCH:
            return "ABI_MISMATCH";
        case GOBOT_STATUS_FEATURE_MISMATCH:
            return "FEATURE_MISMATCH";
        case GOBOT_STATUS_BUFFER_TOO_SMALL:
            return "BUFFER_TOO_SMALL";
        case GOBOT_STATUS_MISALIGNED_BUFFER:
            return "MISALIGNED_BUFFER";
        case GOBOT_STATUS_CAPACITY_EXCEEDED:
            return "CAPACITY_EXCEEDED";
        case GOBOT_STATUS_DIMENSION_MISMATCH:
            return "DIMENSION_MISMATCH";
        case GOBOT_STATUS_INTERNAL_ERROR:
            return "INTERNAL_ERROR";
        case GOBOT_STATUS_FP_ENV_ERROR:
            return "FP_ENV_ERROR";
        default:
            return "UNKNOWN";
    }
}

gobot_status_t gobot_get_build_info(gobot_build_info_t* out_info) {
    return PopulateBuildInfo(out_info);
}

gobot_status_t gobot_verify_handshake(
    const gobot_handshake_requirements_t* req,
    gobot_build_info_t* out_info) {
    if (req == nullptr) {
        return GOBOT_STATUS_INVALID_ARGUMENT;
    }
    if (req->struct_size !=
        static_cast<std::uint32_t>(sizeof(gobot_handshake_requirements_t))) {
        return GOBOT_STATUS_ABI_MISMATCH;
    }
    if (req->reserved0 != 0U) {
        return GOBOT_STATUS_INVALID_ARGUMENT;
    }
    if ((req->required_features & req->forbidden_features) != 0ULL) {
        return GOBOT_STATUS_INVALID_ARGUMENT;
    }

    if (out_info != nullptr) {
        const gobot_status_t info_status = PopulateBuildInfo(out_info);
        if (info_status != GOBOT_STATUS_OK) {
            return info_status;
        }
    }

    const uint32_t actual_major = gobot_abi_version();
    const uint32_t actual_minor = gobot_abi_minor_version();
    if (actual_major != req->expected_abi_major || actual_minor < req->min_abi_minor) {
        return GOBOT_STATUS_ABI_MISMATCH;
    }

    const uint64_t actual_features = gobot_build_features_mask();
    if ((actual_features & req->required_features) != req->required_features ||
        (actual_features & req->forbidden_features) != 0ULL) {
        return GOBOT_STATUS_FEATURE_MISMATCH;
    }

    return GOBOT_STATUS_OK;
}

gobot_status_t gobot_verify_fp_environment(void) {
    if (!CheckThreadFpEnvFast()) {
        return GOBOT_STATUS_FP_ENV_ERROR;
    }
    if (!CheckThreadFpEnvBehavioral()) {
        return GOBOT_STATUS_FP_ENV_ERROR;
    }

    /* Verify explicit std::fma() preserves exact -2^-54 while uncontracted (a*b)+c
     * rounds the intermediate product (-ffp-contract=off active). */
    const volatile double eps = DoubleFromBits(0x3E40000000000000ULL); /* 2^-27 */
    const volatile double a = 1.0 + eps;
    const volatile double b = 1.0 - eps;
    const volatile double c = -1.0;
    const std::uint64_t expected_fma_bits = 0xBC90000000000000ULL; /* -2^-54 */
    double fma_out = 0.0;
    double sep_out = 0.0;
    if (gobot_control_fma_probe(a, b, c, &fma_out, &sep_out) != GOBOT_STATUS_OK ||
        DoubleToBits(fma_out) != expected_fma_bits ||
        DoubleToBits(sep_out) != 0ULL) {
        return GOBOT_STATUS_FP_ENV_ERROR;
    }

    /* Verify native std::fma and uncontracted multiply-add preserve subnormals. */
    constexpr std::uint64_t kSubnormalHalfMinBits = 0x0008000000000000ULL; /* 2^-1023 */
    const double min_norm = std::numeric_limits<double>::min();
    double sub_fma = 0.0;
    double sub_sep = 0.0;
    if (gobot_control_fma_probe(min_norm, 0.5, 0.0, &sub_fma, &sub_sep) != GOBOT_STATUS_OK ||
        DoubleToBits(sub_fma) != kSubnormalHalfMinBits ||
        DoubleToBits(sub_sep) != kSubnormalHalfMinBits) {
        return GOBOT_STATUS_FP_ENV_ERROR;
    }

    return GOBOT_STATUS_OK;
}

gobot_status_t gobot_control_solve_spd_3x3(
    const double a_col_major[9],
    const double b[3],
    double x_out[3]) {
    return SolveSpd3x3Impl(a_col_major, b, x_out);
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

gobot_status_t gobot_spd_workspace_layout(
    uint32_t max_dim,
    gobot_workspace_layout_t* out_layout) {
    if (out_layout == nullptr) {
        return GOBOT_STATUS_INVALID_ARGUMENT;
    }
    if (out_layout->struct_size !=
        static_cast<std::uint32_t>(sizeof(gobot_workspace_layout_t))) {
        return GOBOT_STATUS_ABI_MISMATCH;
    }
    if (max_dim == 0U) {
        return GOBOT_STATUS_INVALID_ARGUMENT;
    }
    if (max_dim > GOBOT_CONTROL_MAX_SPD_DIM) {
        return GOBOT_STATUS_CAPACITY_EXCEEDED;
    }

    std::uint64_t matrix_offset = 0ULL;
    std::uint64_t vec_offset = 0ULL;
    std::uint64_t total_bytes = 0ULL;
    if (!ComputeSpdLayout(max_dim, matrix_offset, vec_offset, total_bytes)) {
        return GOBOT_STATUS_INTERNAL_ERROR;
    }

    out_layout->reserved0 = 0U;
    out_layout->size_bytes = total_bytes;
    out_layout->align_bytes = kWorkspaceAlignBytes;
    return GOBOT_STATUS_OK;
}

gobot_status_t gobot_spd_workspace_init(
    uint32_t max_dim,
    gobot_workspace_t workspace) {
    if (!CheckThreadFpEnvFast()) {
        return GOBOT_STATUS_FP_ENV_ERROR;
    }
    if (workspace.struct_size != static_cast<std::uint32_t>(sizeof(gobot_workspace_t))) {
        return GOBOT_STATUS_ABI_MISMATCH;
    }
    if (workspace.reserved0 != 0U || workspace.data == nullptr) {
        return GOBOT_STATUS_INVALID_ARGUMENT;
    }
    if (max_dim == 0U) {
        return GOBOT_STATUS_INVALID_ARGUMENT;
    }
    if (max_dim > GOBOT_CONTROL_MAX_SPD_DIM) {
        return GOBOT_STATUS_CAPACITY_EXCEEDED;
    }
    if (!IsAligned(workspace.data, kWorkspaceAlignBytes)) {
        return GOBOT_STATUS_MISALIGNED_BUFFER;
    }

    std::uint64_t matrix_offset = 0ULL;
    std::uint64_t vec_offset = 0ULL;
    std::uint64_t total_bytes = 0ULL;
    if (!ComputeSpdLayout(max_dim, matrix_offset, vec_offset, total_bytes)) {
        return GOBOT_STATUS_INTERNAL_ERROR;
    }
    if (workspace.size_bytes < total_bytes) {
        return GOBOT_STATUS_BUFFER_TOO_SMALL;
    }

    std::memset(workspace.data, 0, static_cast<std::size_t>(total_bytes));
    SpdWorkspaceHeader header{};
    header.magic = kSpdWorkspaceMagic;
    header.abi_major = GOBOT_CONTROL_ABI_MAJOR;
    header.max_dim = max_dim;
    header.total_bytes = total_bytes;
    header.matrix_offset = matrix_offset;
    header.vec_offset = vec_offset;
    std::memcpy(workspace.data, &header, sizeof(SpdWorkspaceHeader));
    return GOBOT_STATUS_OK;
}

gobot_status_t gobot_spd_workspace_capacity(
    const gobot_workspace_t* workspace,
    uint32_t* out_max_dim) {
    if (out_max_dim == nullptr) {
        return GOBOT_STATUS_INVALID_ARGUMENT;
    }
    SpdWorkspaceHeader header{};
    const gobot_status_t status = ValidateSpdWorkspace(workspace, header);
    if (status != GOBOT_STATUS_OK) {
        return status;
    }
    *out_max_dim = header.max_dim;
    return GOBOT_STATUS_OK;
}

gobot_status_t gobot_spd_solve(
    gobot_workspace_t* workspace,
    const gobot_spd_solve_desc_t* desc,
    gobot_spd_solve_metrics_t* out_metrics) {
    return SolveSpdWorkspaceImpl(workspace, desc, out_metrics);
}

}  // extern "C"
