/*
 * Gobot standalone control SDK dense QP validation, independent unscaled KKT
 * evaluation, and exact Shewchuk expansion Farkas primal-infeasibility
 * certification (v1.1 / M1.3).
 *
 * Compiled with `-fno-exceptions -ffp-contract=off -fno-fast-math
 * -fno-unsafe-math-optimizations` and hidden symbol visibility.
 *
 * Exact arithmetic discipline:
 * - Implicit FMA contraction is disabled (`-ffp-contract=off` and Clang
 *   `STDC FP_CONTRACT OFF`).
 * - `ExactTwoProd` explicitly uses `std::fma(a, b, -p)` (Boldo & Muller 2011)
 *   with strict normal-range, overflow, and underflow guards.
 * - Every public entry point checks the active calling thread's IEEE-754 FP
 *   control state (`FE_TONEAREST`, zero FTZ/DAZ) before computing.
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

#include "alloc_check.hpp"
#include "fp_env_check.hpp"
#include "gobot/control/c_api.h"
#include "qp_internal.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>

static_assert(sizeof(double) == 8, "Gobot QP certifier requires IEEE-754 64-bit double");
static_assert(sizeof(gobot_qp_status_t) == 4, "gobot_qp_status_t must be 4 bytes");
static_assert(sizeof(gobot_qp_backend_status_t) == 4,
              "gobot_qp_backend_status_t must be 4 bytes");
static_assert(sizeof(gobot_qp_settings_t) == 72, "gobot_qp_settings_t layout changed");
static_assert(offsetof(gobot_qp_settings_t, eps_abs) == 16,
              "gobot_qp_settings_t eps_abs offset changed");
static_assert(sizeof(gobot_qp_kkt_metrics_t) == 56, "gobot_qp_kkt_metrics_t layout changed");
static_assert(offsetof(gobot_qp_kkt_metrics_t, primal_eq_residual) == 8,
              "gobot_qp_kkt_metrics_t primal_eq_residual offset changed");
static_assert(sizeof(gobot_qp_solution_t) == 1528, "gobot_qp_solution_t layout changed");
static_assert(offsetof(gobot_qp_solution_t, iterations) == 24,
              "gobot_qp_solution_t iterations offset changed");
static_assert(offsetof(gobot_qp_solution_t, kkt) == 32,
              "gobot_qp_solution_t kkt offset changed");
static_assert(offsetof(gobot_qp_solution_t, x) == 88, "gobot_qp_solution_t x offset changed");
static_assert(sizeof(gobot_alloc_counts_t) == 32, "gobot_alloc_counts_t layout changed");
static_assert(sizeof(void*) != 8 || sizeof(gobot_qp_problem_t) == 144,
              "gobot_qp_problem_t 64-bit layout changed");
static_assert(sizeof(void*) != 8 || sizeof(gobot_qp_dual_view_t) == 72,
              "gobot_qp_dual_view_t 64-bit layout changed");

namespace gobot::control::qp_detail {

namespace {

using gobot::control::detail::CheckThreadFpEnvFast;
using gobot::control::detail::DoubleFromBits;
using gobot::control::detail::DoubleToBits;

inline constexpr std::size_t kMaxVars = static_cast<std::size_t>(GOBOT_QP_MAX_VARS);
inline constexpr std::size_t kMaxEq = static_cast<std::size_t>(GOBOT_QP_MAX_EQ);
inline constexpr std::size_t kMaxIneq = static_cast<std::size_t>(GOBOT_QP_MAX_INEQ);

/* Exact error-free arithmetic constants (Boldo & Muller 2011; Knuth 1969; Shewchuk 1997).
 * kExactTwoProdMinAbs = 2^-960 (8 binary orders above the 2^-969 subnormal boundary).
 * kExactTwoProdUnderflowBound = 2^-959 strict upper magnitude bound for underflowing products.
 * kExactTwoSumMaxAbs = DBL_MAX * 0.25 prevents intermediate overflow in exact_two_sum. */
inline constexpr std::uint64_t kExactTwoProdMinBits = (1023ULL - 960ULL) << 52;
inline constexpr std::uint64_t kExactTwoProdUnderflowBits = (1023ULL - 959ULL) << 52;
inline constexpr double kExactTwoSumMaxAbs = std::numeric_limits<double>::max() * 0.25;
inline constexpr std::size_t kExactExpCap = 256U;

[[nodiscard]] inline bool IsNormalDouble(double v) noexcept {
    return std::fpclassify(v) == FP_NORMAL;
}

[[nodiscard]] inline double MaxPropagateNan(double a, double b) noexcept {
    if (std::isnan(a) || std::isnan(b)) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    return (a >= b) ? a : b;
}

[[nodiscard]] inline bool AllFinite(const double* values, std::size_t count) noexcept {
    for (std::size_t i = 0; i < count; ++i) {
        if (!std::isfinite(values[i])) {
            return false;
        }
    }
    return true;
}

[[nodiscard]] inline double Dot(const double* a, const double* b, std::size_t len) noexcept {
    double sum = 0.0;
    for (std::size_t i = 0; i < len; ++i) {
        sum += a[i] * b[i];
    }
    return sum;
}

[[nodiscard]] inline bool ProblemAndDualsFinite(const gobot_qp_problem_t& problem,
                                                const double* dual_eq,
                                                const double* dual_ineq,
                                                const double* dual_lb,
                                                const double* dual_ub) noexcept {
    const std::size_t n = problem.n;
    const std::size_t m_eq = problem.m_eq;
    const std::size_t m_ineq = problem.m_ineq;
    if (!AllFinite(problem.h_row_major, n * n) ||
        !AllFinite(problem.g, n) ||
        (m_eq > 0U && (!AllFinite(problem.a_eq_row_major, m_eq * n) ||
                       !AllFinite(problem.b_eq, m_eq) ||
                       !AllFinite(dual_eq, m_eq))) ||
        (m_ineq > 0U && (!AllFinite(problem.a_ineq_row_major, m_ineq * n) ||
                         !AllFinite(problem.u_ineq, m_ineq) ||
                         !AllFinite(dual_ineq, m_ineq))) ||
        !AllFinite(dual_lb, n) ||
        !AllFinite(dual_ub, n)) {
        return false;
    }
    if (problem.lb != nullptr) {
        for (std::size_t j = 0; j < n; ++j) {
            const double v = problem.lb[j];
            if (std::isnan(v) || v == std::numeric_limits<double>::infinity()) {
                return false;
            }
        }
    }
    if (problem.ub != nullptr) {
        for (std::size_t j = 0; j < n; ++j) {
            const double v = problem.ub[j];
            if (std::isnan(v) || v == -std::numeric_limits<double>::infinity()) {
                return false;
            }
        }
    }
    return true;
}

[[nodiscard]] inline bool ExactTwoProd(double a, double b, double& p_out, double& e_out) noexcept {
    if (a == 0.0 || b == 0.0) {
        p_out = 0.0;
        e_out = 0.0;
        return true;
    }
    if (!IsNormalDouble(a) || !IsNormalDouble(b)) {
        return false;
    }
    const double min_abs = DoubleFromBits(kExactTwoProdMinBits);
    const double p = a * b;
    const double abs_p = std::abs(p);
    if (!std::isfinite(p) || abs_p < min_abs || abs_p >= kExactTwoSumMaxAbs) {
        return false;
    }
    const double e = std::fma(a, b, -p);
    if (!std::isfinite(e)) {
        return false;
    }
    p_out = p;
    e_out = e;
    return true;
}

[[nodiscard]] inline bool ExactTwoSum(double a, double b, double& s_out, double& e_out) noexcept {
    if (!std::isfinite(a) || !std::isfinite(b) ||
        std::abs(a) >= kExactTwoSumMaxAbs || std::abs(b) >= kExactTwoSumMaxAbs) {
        return false;
    }
    const double s = a + b;
    if (!std::isfinite(s) || std::abs(s) >= kExactTwoSumMaxAbs) {
        return false;
    }
    const double v = s - a;
    const double e = (a - (s - v)) + (b - v);
    if (!std::isfinite(e)) {
        return false;
    }
    s_out = s;
    e_out = e;
    return true;
}

/* Exact Shewchuk Grow-Expansion (Theorem 12): adds `q` into non-overlapping
 * expansion `e[0..len]` with zero rounding error. */
[[nodiscard]] bool GrowExpansion(std::array<double, kExactExpCap>& e,
                                 std::size_t& len,
                                 double q) noexcept {
    if (q == 0.0) {
        return true;
    }
    if (!std::isfinite(q) || std::abs(q) >= kExactTwoSumMaxAbs) {
        return false;
    }
    std::size_t out = 0U;
    for (std::size_t i = 0; i < len; ++i) {
        double q_new = 0.0;
        double h = 0.0;
        if (!ExactTwoSum(q, e[i], q_new, h)) {
            return false;
        }
        q = q_new;
        if (h != 0.0) {
            e[out] = h;
            ++out;
        }
    }
    if (q != 0.0) {
        if (out >= kExactExpCap) {
            return false;
        }
        e[out] = q;
        ++out;
    }
    len = out;
    return true;
}

/* Exact Shewchuk Compress (Theorem 23): reduces `e[0..len]` to a strongly
 * non-overlapping expansion representing the exact same real value. */
[[nodiscard]] bool CompressExpansion(std::array<double, kExactExpCap>& e,
                                     std::size_t& len) noexcept {
    if (len <= 1U) {
        if (len == 1U && e[0] == 0.0) {
            len = 0U;
        }
        return true;
    }
    std::size_t bottom = len - 1U;
    double q = e[bottom];
    for (std::size_t i = len - 1U; i > 0U; --i) {
        const std::size_t idx = i - 1U;
        double q_new = 0.0;
        double h = 0.0;
        if (!ExactTwoSum(q, e[idx], q_new, h)) {
            return false;
        }
        if (h != 0.0) {
            e[bottom] = q_new;
            --bottom;
            q = h;
        } else {
            q = q_new;
        }
    }
    e[bottom] = q;

    std::size_t top = 0U;
    for (std::size_t i = bottom + 1U; i < len; ++i) {
        double q_new = 0.0;
        double h = 0.0;
        if (!ExactTwoSum(e[i], q, q_new, h)) {
            return false;
        }
        if (h != 0.0) {
            e[top] = h;
            ++top;
        }
        q = q_new;
    }
    if (q != 0.0) {
        e[top] = q;
        ++top;
    }
    len = top;
    return true;
}

[[nodiscard]] inline bool AddExactProdStrict(std::array<double, kExactExpCap>& e,
                                             std::size_t& len,
                                             double a,
                                             double b) noexcept {
    if (a == 0.0 || b == 0.0) {
        return true;
    }
    if (len + 2U >= 200U && !CompressExpansion(e, len)) {
        return false;
    }
    double p = 0.0;
    double err = 0.0;
    if (!ExactTwoProd(a, b, p, err)) {
        return false;
    }
    return GrowExpansion(e, len, p) && GrowExpansion(e, len, err);
}

[[nodiscard]] inline bool AddExactProdLowerBound(std::array<double, kExactExpCap>& e,
                                                 std::size_t& len,
                                                 double a,
                                                 double b) noexcept {
    if (a == 0.0 || b == 0.0) {
        return true;
    }
    if (!std::isfinite(a) || !std::isfinite(b)) {
        return false;
    }
    if (len + 2U >= 200U && !CompressExpansion(e, len)) {
        return false;
    }
    double p = 0.0;
    double err = 0.0;
    if (ExactTwoProd(a, b, p, err)) {
        return GrowExpansion(e, len, p) && GrowExpansion(e, len, err);
    }
    const double mag = std::abs(a) * std::abs(b);
    const double min_abs = DoubleFromBits(kExactTwoProdMinBits);
    const double underflow_bound = DoubleFromBits(kExactTwoProdUnderflowBits);
    if (std::isfinite(mag) && mag <= min_abs) {
        return GrowExpansion(e, len, -underflow_bound);
    }
    return false;
}

}  // namespace

bool RangesOverlap(const void* a,
                   std::size_t a_bytes,
                   const void* b,
                   std::size_t b_bytes) noexcept {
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

gobot_status_t ValidateProblemEnvelope(const gobot_qp_problem_t* problem) noexcept {
    if (problem == nullptr) {
        return GOBOT_STATUS_INVALID_ARGUMENT;
    }
    if (problem->struct_size != static_cast<std::uint32_t>(sizeof(gobot_qp_problem_t))) {
        return GOBOT_STATUS_ABI_MISMATCH;
    }
    if (problem->n == 0U) {
        return GOBOT_STATUS_INVALID_ARGUMENT;
    }
    if (problem->n > GOBOT_QP_MAX_VARS ||
        problem->m_eq > GOBOT_QP_MAX_EQ ||
        problem->m_ineq > GOBOT_QP_MAX_INEQ) {
        return GOBOT_STATUS_CAPACITY_EXCEEDED;
    }

    const std::uint64_t n = static_cast<std::uint64_t>(problem->n);
    const std::uint64_t m_eq = static_cast<std::uint64_t>(problem->m_eq);
    const std::uint64_t m_ineq = static_cast<std::uint64_t>(problem->m_ineq);

    if (problem->h_row_major == nullptr || problem->g == nullptr) {
        return GOBOT_STATUS_INVALID_ARGUMENT;
    }
    if (problem->h_len != n * n || problem->g_len != n) {
        return GOBOT_STATUS_DIMENSION_MISMATCH;
    }

    if (m_eq == 0ULL) {
        if (problem->a_eq_row_major == nullptr && problem->a_eq_len != 0ULL) {
            return GOBOT_STATUS_INVALID_ARGUMENT;
        }
        if (problem->b_eq == nullptr && problem->b_eq_len != 0ULL) {
            return GOBOT_STATUS_INVALID_ARGUMENT;
        }
        if (problem->a_eq_len != 0ULL || problem->b_eq_len != 0ULL) {
            return GOBOT_STATUS_DIMENSION_MISMATCH;
        }
    } else {
        if (problem->a_eq_row_major == nullptr || problem->b_eq == nullptr) {
            return GOBOT_STATUS_INVALID_ARGUMENT;
        }
        if (problem->a_eq_len != m_eq * n || problem->b_eq_len != m_eq) {
            return GOBOT_STATUS_DIMENSION_MISMATCH;
        }
    }

    if (m_ineq == 0ULL) {
        if (problem->a_ineq_row_major == nullptr && problem->a_ineq_len != 0ULL) {
            return GOBOT_STATUS_INVALID_ARGUMENT;
        }
        if (problem->u_ineq == nullptr && problem->u_ineq_len != 0ULL) {
            return GOBOT_STATUS_INVALID_ARGUMENT;
        }
        if (problem->a_ineq_len != 0ULL || problem->u_ineq_len != 0ULL) {
            return GOBOT_STATUS_DIMENSION_MISMATCH;
        }
    } else {
        if (problem->a_ineq_row_major == nullptr || problem->u_ineq == nullptr) {
            return GOBOT_STATUS_INVALID_ARGUMENT;
        }
        if (problem->a_ineq_len != m_ineq * n || problem->u_ineq_len != m_ineq) {
            return GOBOT_STATUS_DIMENSION_MISMATCH;
        }
    }

    if (problem->lb == nullptr) {
        if (problem->lb_len != 0ULL) {
            return GOBOT_STATUS_INVALID_ARGUMENT;
        }
    } else if (problem->lb_len != n) {
        return GOBOT_STATUS_DIMENSION_MISMATCH;
    }

    if (problem->ub == nullptr) {
        if (problem->ub_len != 0ULL) {
            return GOBOT_STATUS_INVALID_ARGUMENT;
        }
    } else if (problem->ub_len != n) {
        return GOBOT_STATUS_DIMENSION_MISMATCH;
    }

    return GOBOT_STATUS_OK;
}

gobot_status_t ValidateSettingsEnvelope(const gobot_qp_settings_t* settings) noexcept {
    if (settings == nullptr) {
        return GOBOT_STATUS_INVALID_ARGUMENT;
    }
    if (settings->struct_size != static_cast<std::uint32_t>(sizeof(gobot_qp_settings_t))) {
        return GOBOT_STATUS_ABI_MISMATCH;
    }
    if (settings->reserved0 != 0U || settings->check_duality_gap > 1U) {
        return GOBOT_STATUS_INVALID_ARGUMENT;
    }
    return GOBOT_STATUS_OK;
}

gobot_status_t ValidateDualViewEnvelope(const gobot_qp_problem_t* problem,
                                        const gobot_qp_dual_view_t* duals) noexcept {
    if (problem == nullptr || duals == nullptr) {
        return GOBOT_STATUS_INVALID_ARGUMENT;
    }
    if (duals->struct_size != static_cast<std::uint32_t>(sizeof(gobot_qp_dual_view_t))) {
        return GOBOT_STATUS_ABI_MISMATCH;
    }
    if (duals->reserved0 != 0U) {
        return GOBOT_STATUS_INVALID_ARGUMENT;
    }
    const std::uint64_t n = static_cast<std::uint64_t>(problem->n);
    const std::uint64_t m_eq = static_cast<std::uint64_t>(problem->m_eq);
    const std::uint64_t m_ineq = static_cast<std::uint64_t>(problem->m_ineq);

    if (m_eq == 0ULL) {
        if (duals->dual_eq == nullptr && duals->dual_eq_len != 0ULL) {
            return GOBOT_STATUS_INVALID_ARGUMENT;
        }
        if (duals->dual_eq_len != 0ULL) {
            return GOBOT_STATUS_DIMENSION_MISMATCH;
        }
    } else {
        if (duals->dual_eq == nullptr) {
            return GOBOT_STATUS_INVALID_ARGUMENT;
        }
        if (duals->dual_eq_len != m_eq) {
            return GOBOT_STATUS_DIMENSION_MISMATCH;
        }
    }

    if (m_ineq == 0ULL) {
        if (duals->dual_ineq == nullptr && duals->dual_ineq_len != 0ULL) {
            return GOBOT_STATUS_INVALID_ARGUMENT;
        }
        if (duals->dual_ineq_len != 0ULL) {
            return GOBOT_STATUS_DIMENSION_MISMATCH;
        }
    } else {
        if (duals->dual_ineq == nullptr) {
            return GOBOT_STATUS_INVALID_ARGUMENT;
        }
        if (duals->dual_ineq_len != m_ineq) {
            return GOBOT_STATUS_DIMENSION_MISMATCH;
        }
    }

    if (duals->dual_lb == nullptr || duals->dual_ub == nullptr) {
        return GOBOT_STATUS_INVALID_ARGUMENT;
    }
    if (duals->dual_lb_len != n || duals->dual_ub_len != n) {
        return GOBOT_STATUS_DIMENSION_MISMATCH;
    }
    return GOBOT_STATUS_OK;
}

gobot_qp_kkt_metrics_t MakeInvalidKktMetrics() noexcept {
    constexpr double kInf = std::numeric_limits<double>::infinity();
    gobot_qp_kkt_metrics_t m{};
    m.struct_size = static_cast<std::uint32_t>(sizeof(gobot_qp_kkt_metrics_t));
    m.reserved0 = 0U;
    m.primal_eq_residual = kInf;
    m.primal_ineq_violation = kInf;
    m.dual_stationarity_residual = kInf;
    m.dual_sign_violation = kInf;
    m.complementarity_residual = kInf;
    m.objective_value = kInf;
    return m;
}

bool ValidateProblemMath(const gobot_qp_problem_t& problem,
                         const gobot_qp_settings_t& settings,
                         gobot_qp_status_t& out_reject) noexcept {
    const std::size_t n = problem.n;
    const std::size_t m_eq = problem.m_eq;
    const std::size_t m_ineq = problem.m_ineq;

    if (!std::isfinite(settings.eps_abs) || settings.eps_abs <= 0.0 ||
        !std::isfinite(settings.eps_rel) || settings.eps_rel < 0.0 ||
        !std::isfinite(settings.eq_tol) || settings.eq_tol <= 0.0 ||
        !std::isfinite(settings.ineq_tol) || settings.ineq_tol <= 0.0 ||
        !std::isfinite(settings.dual_tol) || settings.dual_tol <= 0.0 ||
        !std::isfinite(settings.sym_tol) || settings.sym_tol < 0.0 ||
        !std::isfinite(settings.spd_tol) || settings.spd_tol <= 0.0) {
        out_reject = GOBOT_QP_STATUS_NUMERICAL_ERROR;
        return false;
    }

    if (!AllFinite(problem.h_row_major, n * n) ||
        !AllFinite(problem.g, n) ||
        (m_eq > 0U && (!AllFinite(problem.a_eq_row_major, m_eq * n) ||
                       !AllFinite(problem.b_eq, m_eq))) ||
        (m_ineq > 0U && (!AllFinite(problem.a_ineq_row_major, m_ineq * n) ||
                         !AllFinite(problem.u_ineq, m_ineq)))) {
        out_reject = GOBOT_QP_STATUS_NUMERICAL_ERROR;
        return false;
    }

    if (problem.lb != nullptr) {
        for (std::size_t j = 0; j < n; ++j) {
            const double v = problem.lb[j];
            if (std::isnan(v) || v == std::numeric_limits<double>::infinity()) {
                out_reject = GOBOT_QP_STATUS_NUMERICAL_ERROR;
                return false;
            }
        }
    }
    if (problem.ub != nullptr) {
        for (std::size_t j = 0; j < n; ++j) {
            const double v = problem.ub[j];
            if (std::isnan(v) || v == -std::numeric_limits<double>::infinity()) {
                out_reject = GOBOT_QP_STATUS_NUMERICAL_ERROR;
                return false;
            }
        }
    }

    /* Check symmetry and strict positive definiteness via zero-allocation stack Cholesky. */
    double h_inf = 0.0;
    for (std::size_t idx = 0; idx < n * n; ++idx) {
        h_inf = std::max(h_inf, std::abs(problem.h_row_major[idx]));
    }
    const double sym_bound = settings.sym_tol * std::max(h_inf, 1.0);
    double h_sym[kMaxVars][kMaxVars]{};
    double max_diag = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t k = i; k < n; ++k) {
            const double a = problem.h_row_major[i * n + k];
            const double b = problem.h_row_major[k * n + i];
            if (std::abs(a - b) > sym_bound) {
                out_reject = GOBOT_QP_STATUS_NUMERICAL_ERROR;
                return false;
            }
            const double mid = 0.5 * (a + b);
            if (!std::isfinite(mid)) {
                out_reject = GOBOT_QP_STATUS_NUMERICAL_ERROR;
                return false;
            }
            h_sym[i][k] = mid;
            h_sym[k][i] = mid;
        }
        if (h_sym[i][i] <= 0.0) {
            out_reject = GOBOT_QP_STATUS_NUMERICAL_ERROR;
            return false;
        }
        max_diag = std::max(max_diag, h_sym[i][i]);
    }

    const double min_pivot = settings.spd_tol * max_diag;
    double l[kMaxVars][kMaxVars]{};
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j <= i; ++j) {
            double sum = h_sym[i][j];
            for (std::size_t k = 0; k < j; ++k) {
                sum -= l[i][k] * l[j][k];
            }
            if (i == j) {
                if (!std::isfinite(sum) || sum <= min_pivot) {
                    out_reject = GOBOT_QP_STATUS_NUMERICAL_ERROR;
                    return false;
                }
                l[i][i] = std::sqrt(sum);
                if (!std::isfinite(l[i][i]) || l[i][i] <= 0.0) {
                    out_reject = GOBOT_QP_STATUS_NUMERICAL_ERROR;
                    return false;
                }
            } else {
                const double val = sum / l[j][j];
                if (!std::isfinite(val)) {
                    out_reject = GOBOT_QP_STATUS_NUMERICAL_ERROR;
                    return false;
                }
                l[i][j] = val;
            }
        }
    }

    /* Detect trivial box contradictions before invoking solver. */
    if (problem.lb != nullptr && problem.ub != nullptr) {
        for (std::size_t j = 0; j < n; ++j) {
            if (problem.lb[j] > problem.ub[j] + settings.ineq_tol) {
                out_reject = GOBOT_QP_STATUS_INFEASIBLE;
                return false;
            }
        }
    }

    /* Detect trivial strictly-zero-row contradictions (`0 = b_eq` or `0 <= u_ineq`).
     * Non-zero tiny rows (e.g. `1e-14 * x <= 0`) are never dropped as zero rows. */
    for (std::size_t i = 0; i < m_eq; ++i) {
        const double* row = problem.a_eq_row_major + i * n;
        bool all_zero = true;
        for (std::size_t j = 0; j < n; ++j) {
            if (row[j] != 0.0) {
                all_zero = false;
                break;
            }
        }
        if (all_zero && std::abs(problem.b_eq[i]) > settings.eq_tol) {
            out_reject = GOBOT_QP_STATUS_INFEASIBLE;
            return false;
        }
    }
    for (std::size_t i = 0; i < m_ineq; ++i) {
        const double* row = problem.a_ineq_row_major + i * n;
        bool all_zero = true;
        for (std::size_t j = 0; j < n; ++j) {
            if (row[j] != 0.0) {
                all_zero = false;
                break;
            }
        }
        if (all_zero && problem.u_ineq[i] < -settings.ineq_tol) {
            out_reject = GOBOT_QP_STATUS_INFEASIBLE;
            return false;
        }
    }

    return true;
}

gobot_qp_kkt_metrics_t EvaluateKktUnchecked(const gobot_qp_problem_t& problem,
                                            const double* x,
                                            const double* dual_eq,
                                            const double* dual_ineq,
                                            const double* dual_lb,
                                            const double* dual_ub) noexcept {
    const std::size_t n = problem.n;
    const std::size_t m_eq = problem.m_eq;
    const std::size_t m_ineq = problem.m_ineq;

    if (!AllFinite(x, n) || !ProblemAndDualsFinite(problem, dual_eq, dual_ineq, dual_lb, dual_ub)) {
        return MakeInvalidKktMetrics();
    }

    double primal_eq_residual = 0.0;
    for (std::size_t i = 0; i < m_eq; ++i) {
        const double* row = problem.a_eq_row_major + i * n;
        double row_norm = 0.0;
        for (std::size_t j = 0; j < n; ++j) {
            row_norm = MaxPropagateNan(row_norm, std::abs(row[j]));
        }
        double eff_res = 0.0;
        if (row_norm > 0.0 && row_norm < 1.0) {
            /* Pre-normalize row BEFORE multiplying by `x` so subnormal / tiny
             * coefficients (e.g. `DBL_MIN * x = 0`) cannot underflow `a_i * x`. */
            double norm_ax = 0.0;
            for (std::size_t j = 0; j < n; ++j) {
                norm_ax += (row[j] / row_norm) * x[j];
            }
            const double norm_rhs = problem.b_eq[i] / row_norm;
            if (std::isfinite(norm_rhs)) {
                eff_res = std::abs(norm_ax - norm_rhs);
            } else {
                eff_res = std::numeric_limits<double>::infinity();
            }
        } else {
            eff_res = std::abs(Dot(row, x, n) - problem.b_eq[i]);
        }
        primal_eq_residual = MaxPropagateNan(primal_eq_residual, eff_res);
    }

    double primal_ineq_violation = 0.0;
    double dual_sign_violation = 0.0;
    double complementarity_residual = 0.0;

    for (std::size_t i = 0; i < m_ineq; ++i) {
        const double* row = problem.a_ineq_row_major + i * n;
        double row_norm = 0.0;
        for (std::size_t j = 0; j < n; ++j) {
            row_norm = MaxPropagateNan(row_norm, std::abs(row[j]));
        }
        const double ax = Dot(row, x, n);
        const double slack = ax - problem.u_ineq[i];
        double eff_viol = 0.0;
        if (row_norm > 0.0 && row_norm < 1.0) {
            double norm_ax = 0.0;
            for (std::size_t j = 0; j < n; ++j) {
                norm_ax += (row[j] / row_norm) * x[j];
            }
            const double norm_u = problem.u_ineq[i] / row_norm;
            eff_viol = MaxPropagateNan(norm_ax - norm_u, 0.0);
        } else {
            eff_viol = MaxPropagateNan(slack, 0.0);
        }
        primal_ineq_violation = MaxPropagateNan(primal_ineq_violation, eff_viol);
        const double lam = dual_ineq[i];
        const double sign_scale = (row_norm > 0.0) ? row_norm : 1.0;
        dual_sign_violation = MaxPropagateNan(
            dual_sign_violation, MaxPropagateNan(-lam, 0.0) * sign_scale);
        complementarity_residual =
            MaxPropagateNan(complementarity_residual, std::abs(lam * slack));
    }

    for (std::size_t j = 0; j < n; ++j) {
        const double lam_lb = dual_lb[j];
        dual_sign_violation =
            MaxPropagateNan(dual_sign_violation, MaxPropagateNan(-lam_lb, 0.0));
        if (problem.lb != nullptr && std::isfinite(problem.lb[j])) {
            const double lb_j = problem.lb[j];
            const double viol = MaxPropagateNan(lb_j - x[j], 0.0);
            primal_ineq_violation = MaxPropagateNan(primal_ineq_violation, viol);
            complementarity_residual =
                MaxPropagateNan(complementarity_residual, std::abs(lam_lb * (x[j] - lb_j)));
        } else if (lam_lb != 0.0) {
            complementarity_residual = std::numeric_limits<double>::infinity();
        }

        const double lam_ub = dual_ub[j];
        dual_sign_violation =
            MaxPropagateNan(dual_sign_violation, MaxPropagateNan(-lam_ub, 0.0));
        if (problem.ub != nullptr && std::isfinite(problem.ub[j])) {
            const double ub_j = problem.ub[j];
            const double viol = MaxPropagateNan(x[j] - ub_j, 0.0);
            primal_ineq_violation = MaxPropagateNan(primal_ineq_violation, viol);
            complementarity_residual =
                MaxPropagateNan(complementarity_residual, std::abs(lam_ub * (ub_j - x[j])));
        } else if (lam_ub != 0.0) {
            complementarity_residual = std::numeric_limits<double>::infinity();
        }
    }

    double dual_stationarity_residual = 0.0;
    double quad = 0.0;
    double lin = 0.0;
    for (std::size_t j = 0; j < n; ++j) {
        double hx_j = 0.0;
        for (std::size_t k = 0; k < n; ++k) {
            hx_j += problem.h_row_major[j * n + k] * x[k];
        }
        quad += x[j] * hx_j;
        lin += problem.g[j] * x[j];

        double grad = hx_j + problem.g[j];
        for (std::size_t i = 0; i < m_eq; ++i) {
            grad += problem.a_eq_row_major[i * n + j] * dual_eq[i];
        }
        for (std::size_t i = 0; i < m_ineq; ++i) {
            grad += problem.a_ineq_row_major[i * n + j] * dual_ineq[i];
        }
        grad -= dual_lb[j];
        grad += dual_ub[j];
        dual_stationarity_residual = MaxPropagateNan(dual_stationarity_residual, std::abs(grad));
    }

    gobot_qp_kkt_metrics_t out{};
    out.struct_size = static_cast<std::uint32_t>(sizeof(gobot_qp_kkt_metrics_t));
    out.reserved0 = 0U;
    out.primal_eq_residual = primal_eq_residual;
    out.primal_ineq_violation = primal_ineq_violation;
    out.dual_stationarity_residual = dual_stationarity_residual;
    out.dual_sign_violation = dual_sign_violation;
    out.complementarity_residual = complementarity_residual;
    out.objective_value = 0.5 * quad + lin;
    return out;
}

bool KktSatisfiesOptimalUnchecked(const gobot_qp_kkt_metrics_t& kkt,
                                  const gobot_qp_problem_t& problem,
                                  const double* x,
                                  const gobot_qp_settings_t& settings) noexcept {
    const std::size_t n = problem.n;
    if (!AllFinite(x, n) ||
        !AllFinite(problem.h_row_major, n * n) ||
        !AllFinite(problem.g, n) ||
        !std::isfinite(settings.eq_tol) || settings.eq_tol <= 0.0 ||
        !std::isfinite(settings.ineq_tol) || settings.ineq_tol <= 0.0 ||
        !std::isfinite(settings.dual_tol) || settings.dual_tol <= 0.0) {
        return false;
    }

    if (!std::isfinite(kkt.primal_eq_residual) ||
        !std::isfinite(kkt.primal_ineq_violation) ||
        !std::isfinite(kkt.dual_stationarity_residual) ||
        !std::isfinite(kkt.dual_sign_violation) ||
        !std::isfinite(kkt.complementarity_residual) ||
        !std::isfinite(kkt.objective_value)) {
        return false;
    }

    double g_inf = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        g_inf = MaxPropagateNan(g_inf, std::abs(problem.g[i]));
    }
    double hx_inf = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        double sum = 0.0;
        for (std::size_t k = 0; k < n; ++k) {
            sum += problem.h_row_major[i * n + k] * x[k];
        }
        hx_inf = MaxPropagateNan(hx_inf, std::abs(sum));
    }
    const double dual_scale = MaxPropagateNan(MaxPropagateNan(g_inf, hx_inf), 1.0);
    if (!std::isfinite(dual_scale)) {
        return false;
    }
    return kkt.primal_eq_residual <= settings.eq_tol &&
           kkt.primal_ineq_violation <= settings.ineq_tol &&
           kkt.dual_stationarity_residual <= settings.dual_tol * dual_scale &&
           kkt.dual_sign_violation <= settings.dual_tol * dual_scale &&
           kkt.complementarity_residual <= settings.dual_tol * dual_scale;
}

bool VerifyFarkasUnchecked(const gobot_qp_problem_t& problem,
                           const double* dual_eq,
                           const double* dual_ineq,
                           const double* dual_lb,
                           const double* dual_ub) noexcept {
    if (!ProblemAndDualsFinite(problem, dual_eq, dual_ineq, dual_lb, dual_ub)) {
        return false;
    }
    const std::size_t n = problem.n;
    const std::size_t m_eq = problem.m_eq;
    const std::size_t m_ineq = problem.m_ineq;

    /* Validate signs, missing box-bound multipliers, and find max dual magnitude
     * so we can apply an exact power-of-2 exponent shift without mantissa rounding. */
    double max_dual = 0.0;
    for (std::size_t i = 0; i < m_eq; ++i) {
        max_dual = MaxPropagateNan(max_dual, std::abs(dual_eq[i]));
    }
    for (std::size_t i = 0; i < m_ineq; ++i) {
        const double zi = dual_ineq[i];
        if (zi < 0.0) {
            return false;
        }
        max_dual = MaxPropagateNan(max_dual, zi);
    }
    for (std::size_t j = 0; j < n; ++j) {
        const double zlb = dual_lb[j];
        const double zub = dual_ub[j];
        if (zlb < 0.0 || zub < 0.0) {
            return false;
        }
        const bool has_lb = (problem.lb != nullptr && std::isfinite(problem.lb[j]));
        const bool has_ub = (problem.ub != nullptr && std::isfinite(problem.ub[j]));
        if (!has_lb && zlb != 0.0) {
            return false;
        }
        if (!has_ub && zub != 0.0) {
            return false;
        }
        max_dual = MaxPropagateNan(max_dual, zlb);
        max_dual = MaxPropagateNan(max_dual, zub);
    }
    if (!IsNormalDouble(max_dual) || max_dual <= 0.0) {
        return false;
    }

    const int max_exp =
        static_cast<int>((DoubleToBits(max_dual) >> 52) & 0x7FFULL) - 1023;
    const int shift = std::clamp(-max_exp, -1020, 1020);
    const double pow2 = DoubleFromBits(static_cast<std::uint64_t>(1023 + shift) << 52);
    if (!IsNormalDouble(pow2) || pow2 <= 0.0) {
        return false;
    }

    std::array<double, kMaxEq> y_s{};
    for (std::size_t i = 0; i < m_eq; ++i) {
        const double d = dual_eq[i];
        if (d != 0.0) {
            const double scaled = d * pow2;
            if (!IsNormalDouble(d) || !IsNormalDouble(scaled)) {
                return false;
            }
            y_s[i] = scaled;
        }
    }
    std::array<double, kMaxIneq> z_in_s{};
    for (std::size_t i = 0; i < m_ineq; ++i) {
        const double d = dual_ineq[i];
        if (d != 0.0) {
            const double scaled = d * pow2;
            if (!IsNormalDouble(d) || !IsNormalDouble(scaled)) {
                return false;
            }
            z_in_s[i] = scaled;
        }
    }
    std::array<double, kMaxVars> z_lb_s{};
    std::array<double, kMaxVars> z_ub_s{};
    for (std::size_t j = 0; j < n; ++j) {
        if (dual_lb[j] != 0.0) {
            const double scaled = dual_lb[j] * pow2;
            if (!IsNormalDouble(dual_lb[j]) || !IsNormalDouble(scaled)) {
                return false;
            }
            z_lb_s[j] = scaled;
        }
        if (dual_ub[j] != 0.0) {
            const double scaled = dual_ub[j] * pow2;
            if (!IsNormalDouble(dual_ub[j]) || !IsNormalDouble(scaled)) {
                return false;
            }
            z_ub_s[j] = scaled;
        }
    }

    std::array<double, kExactExpCap> e_gap{};
    std::size_t len_gap = 0U;

    /* 1. Exact per-coordinate residual r_j and exact inf_{lb_j <= x_j <= ub_j} r_j * x_j. */
    std::array<double, kExactExpCap> e_r{};
    for (std::size_t j = 0; j < n; ++j) {
        std::size_t len_r = 0U;
        for (std::size_t i = 0; i < m_eq; ++i) {
            if (!AddExactProdStrict(e_r, len_r, problem.a_eq_row_major[i * n + j], y_s[i])) {
                return false;
            }
        }
        for (std::size_t i = 0; i < m_ineq; ++i) {
            if (!AddExactProdStrict(
                    e_r, len_r, problem.a_ineq_row_major[i * n + j], z_in_s[i])) {
                return false;
            }
        }
        if (z_ub_s[j] != 0.0) {
            if (len_r + 1U >= 200U && !CompressExpansion(e_r, len_r)) {
                return false;
            }
            if (!GrowExpansion(e_r, len_r, z_ub_s[j])) {
                return false;
            }
        }
        if (z_lb_s[j] != 0.0) {
            if (len_r + 1U >= 200U && !CompressExpansion(e_r, len_r)) {
                return false;
            }
            if (!GrowExpansion(e_r, len_r, -z_lb_s[j])) {
                return false;
            }
        }
        if (!CompressExpansion(e_r, len_r)) {
            return false;
        }
        if (len_r == 0U) {
            /* Exact real residual r_j == 0: contributes 0 even if x_j is unbounded. */
            continue;
        }
        const double top = e_r[len_r - 1U];
        if (top > 0.0) {
            if (problem.lb == nullptr || !std::isfinite(problem.lb[j])) {
                /* Exact r_j > 0 along coordinate unbounded below: inf r_j x_j = -inf. */
                return false;
            }
            const double lb_j = problem.lb[j];
            for (std::size_t t = 0; t < len_r; ++t) {
                if (!AddExactProdLowerBound(e_gap, len_gap, e_r[t], lb_j)) {
                    return false;
                }
            }
        } else {
            if (problem.ub == nullptr || !std::isfinite(problem.ub[j])) {
                /* Exact r_j < 0 along coordinate unbounded above: inf r_j x_j = -inf. */
                return false;
            }
            const double ub_j = problem.ub[j];
            for (std::size_t t = 0; t < len_r; ++t) {
                if (!AddExactProdLowerBound(e_gap, len_gap, e_r[t], ub_j)) {
                    return false;
                }
            }
        }
    }

    /* 2. Subtract v = b_eq^T y + u_ineq^T z_ineq + ub^T z_ub - lb^T z_lb from e_gap. */
    for (std::size_t i = 0; i < m_eq; ++i) {
        if (!AddExactProdLowerBound(e_gap, len_gap, -problem.b_eq[i], y_s[i])) {
            return false;
        }
    }
    for (std::size_t i = 0; i < m_ineq; ++i) {
        if (!AddExactProdLowerBound(e_gap, len_gap, -problem.u_ineq[i], z_in_s[i])) {
            return false;
        }
    }
    for (std::size_t j = 0; j < n; ++j) {
        if (z_ub_s[j] != 0.0) {
            if (!AddExactProdLowerBound(e_gap, len_gap, -problem.ub[j], z_ub_s[j])) {
                return false;
            }
        }
        if (z_lb_s[j] != 0.0) {
            if (!AddExactProdLowerBound(e_gap, len_gap, problem.lb[j], z_lb_s[j])) {
                return false;
            }
        }
    }

    if (!CompressExpansion(e_gap, len_gap)) {
        return false;
    }
    return len_gap > 0U && e_gap[len_gap - 1U] > 0.0;
}

}  // namespace gobot::control::qp_detail

extern "C" {

const char* gobot_qp_status_string(gobot_qp_status_t status) {
    switch (status) {
        case GOBOT_QP_STATUS_OPTIMAL:
            return "OPTIMAL";
        case GOBOT_QP_STATUS_INFEASIBLE:
            return "INFEASIBLE";
        case GOBOT_QP_STATUS_MAX_ITER:
            return "MAX_ITER";
        case GOBOT_QP_STATUS_NUMERICAL_ERROR:
            return "NUMERICAL_ERROR";
        default:
            return "UNKNOWN";
    }
}

const char* gobot_qp_backend_status_string(gobot_qp_backend_status_t status) {
    switch (status) {
        case GOBOT_QP_BACKEND_SOLVED:
            return "SOLVED";
        case GOBOT_QP_BACKEND_MAX_ITER_REACHED:
            return "MAX_ITER_REACHED";
        case GOBOT_QP_BACKEND_PRIMAL_INFEASIBLE:
            return "PRIMAL_INFEASIBLE";
        case GOBOT_QP_BACKEND_SOLVED_CLOSEST_PRIMAL_FEASIBLE:
            return "SOLVED_CLOSEST_PRIMAL_FEASIBLE";
        case GOBOT_QP_BACKEND_DUAL_INFEASIBLE:
            return "DUAL_INFEASIBLE";
        case GOBOT_QP_BACKEND_NOT_RUN:
            return "NOT_RUN";
        case GOBOT_QP_BACKEND_UNKNOWN:
        default:
            return "UNKNOWN";
    }
}

gobot_status_t gobot_qp_validate(const gobot_qp_problem_t* problem,
                                 const gobot_qp_settings_t* settings,
                                 uint32_t* out_is_valid,
                                 gobot_qp_status_t* out_reject_status) {
    if (!gobot::control::detail::CheckThreadFpEnvFast()) {
        return GOBOT_STATUS_FP_ENV_ERROR;
    }
    gobot::control::alloc_detail::SolveAllocScope alloc_scope;
    if (out_is_valid == nullptr) {
        return GOBOT_STATUS_INVALID_ARGUMENT;
    }
    const gobot_status_t prob_st = gobot::control::qp_detail::ValidateProblemEnvelope(problem);
    if (prob_st != GOBOT_STATUS_OK) {
        return prob_st;
    }
    const gobot_status_t set_st = gobot::control::qp_detail::ValidateSettingsEnvelope(settings);
    if (set_st != GOBOT_STATUS_OK) {
        return set_st;
    }

    gobot_qp_status_t reject = GOBOT_QP_STATUS_OPTIMAL;
    const bool valid = gobot::control::qp_detail::ValidateProblemMath(*problem, *settings, reject);
    *out_is_valid = valid ? 1U : 0U;
    if (out_reject_status != nullptr) {
        *out_reject_status = valid ? GOBOT_QP_STATUS_OPTIMAL : reject;
    }
    return GOBOT_STATUS_OK;
}

gobot_status_t gobot_qp_evaluate_kkt(const gobot_qp_problem_t* problem,
                                     const double* x,
                                     uint64_t x_len,
                                     const gobot_qp_dual_view_t* duals,
                                     gobot_qp_kkt_metrics_t* out_kkt) {
    if (!gobot::control::detail::CheckThreadFpEnvFast()) {
        return GOBOT_STATUS_FP_ENV_ERROR;
    }
    gobot::control::alloc_detail::SolveAllocScope alloc_scope;
    if (out_kkt == nullptr) {
        return GOBOT_STATUS_INVALID_ARGUMENT;
    }
    if (out_kkt->struct_size != static_cast<std::uint32_t>(sizeof(gobot_qp_kkt_metrics_t))) {
        return GOBOT_STATUS_ABI_MISMATCH;
    }
    const gobot_status_t prob_st = gobot::control::qp_detail::ValidateProblemEnvelope(problem);
    if (prob_st != GOBOT_STATUS_OK) {
        return prob_st;
    }
    if (x == nullptr) {
        return GOBOT_STATUS_INVALID_ARGUMENT;
    }
    if (x_len != static_cast<std::uint64_t>(problem->n)) {
        return GOBOT_STATUS_DIMENSION_MISMATCH;
    }
    const gobot_status_t dual_st =
        gobot::control::qp_detail::ValidateDualViewEnvelope(problem, duals);
    if (dual_st != GOBOT_STATUS_OK) {
        return dual_st;
    }

    *out_kkt = gobot::control::qp_detail::EvaluateKktUnchecked(
        *problem, x, duals->dual_eq, duals->dual_ineq, duals->dual_lb, duals->dual_ub);
    return GOBOT_STATUS_OK;
}

gobot_status_t gobot_qp_kkt_satisfies_optimal(const gobot_qp_kkt_metrics_t* kkt,
                                              const gobot_qp_problem_t* problem,
                                              const double* x,
                                              uint64_t x_len,
                                              const gobot_qp_settings_t* settings,
                                              uint32_t* out_satisfies) {
    if (!gobot::control::detail::CheckThreadFpEnvFast()) {
        return GOBOT_STATUS_FP_ENV_ERROR;
    }
    gobot::control::alloc_detail::SolveAllocScope alloc_scope;
    if (kkt == nullptr || out_satisfies == nullptr) {
        return GOBOT_STATUS_INVALID_ARGUMENT;
    }
    if (kkt->struct_size != static_cast<std::uint32_t>(sizeof(gobot_qp_kkt_metrics_t))) {
        return GOBOT_STATUS_ABI_MISMATCH;
    }
    if (kkt->reserved0 != 0U) {
        return GOBOT_STATUS_INVALID_ARGUMENT;
    }
    const gobot_status_t prob_st = gobot::control::qp_detail::ValidateProblemEnvelope(problem);
    if (prob_st != GOBOT_STATUS_OK) {
        return prob_st;
    }
    if (x == nullptr) {
        return GOBOT_STATUS_INVALID_ARGUMENT;
    }
    if (x_len != static_cast<std::uint64_t>(problem->n)) {
        return GOBOT_STATUS_DIMENSION_MISMATCH;
    }
    const gobot_status_t set_st = gobot::control::qp_detail::ValidateSettingsEnvelope(settings);
    if (set_st != GOBOT_STATUS_OK) {
        return set_st;
    }

    *out_satisfies =
        gobot::control::qp_detail::KktSatisfiesOptimalUnchecked(*kkt, *problem, x, *settings)
            ? 1U
            : 0U;
    return GOBOT_STATUS_OK;
}

gobot_status_t gobot_qp_verify_farkas(const gobot_qp_problem_t* problem,
                                      const gobot_qp_dual_view_t* duals,
                                      uint32_t* out_certified) {
    if (!gobot::control::detail::CheckThreadFpEnvFast()) {
        return GOBOT_STATUS_FP_ENV_ERROR;
    }
    gobot::control::alloc_detail::SolveAllocScope alloc_scope;
    if (out_certified == nullptr) {
        return GOBOT_STATUS_INVALID_ARGUMENT;
    }
    const gobot_status_t prob_st = gobot::control::qp_detail::ValidateProblemEnvelope(problem);
    if (prob_st != GOBOT_STATUS_OK) {
        return prob_st;
    }
    const gobot_status_t dual_st =
        gobot::control::qp_detail::ValidateDualViewEnvelope(problem, duals);
    if (dual_st != GOBOT_STATUS_OK) {
        return dual_st;
    }

    *out_certified = gobot::control::qp_detail::VerifyFarkasUnchecked(
                         *problem,
                         duals->dual_eq,
                         duals->dual_ineq,
                         duals->dual_lb,
                         duals->dual_ub)
                         ? 1U
                         : 0U;
    return GOBOT_STATUS_OK;
}

}  // extern "C"
