/*
 * Internal declarations shared between `qp_certifier.cpp` and `qp_proxqp.cpp`.
 *
 * Copyright (c) 2021-2026, RobSimulatorGroup.
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef GOBOT_CONTROL_QP_INTERNAL_HPP
#define GOBOT_CONTROL_QP_INTERNAL_HPP

#include <cstddef>
#include <cstdint>

#include "gobot/control/c_api.h"

namespace gobot::control::qp_detail {

[[nodiscard]] bool RangesOverlap(const void* a,
                                 std::size_t a_bytes,
                                 const void* b,
                                 std::size_t b_bytes) noexcept;

[[nodiscard]] gobot_status_t ValidateProblemEnvelope(
    const gobot_qp_problem_t* problem) noexcept;

[[nodiscard]] gobot_status_t ValidateSettingsEnvelope(
    const gobot_qp_settings_t* settings) noexcept;

[[nodiscard]] gobot_status_t ValidateDualViewEnvelope(
    const gobot_qp_problem_t* problem,
    const gobot_qp_dual_view_t* duals) noexcept;

[[nodiscard]] gobot_qp_kkt_metrics_t MakeInvalidKktMetrics() noexcept;

/* Validates mathematical well-posedness (finiteness, settings positivity,
 * Hessian symmetry + stack Cholesky SPD, trivial box/zero-row contradictions).
 * Returns true if valid; otherwise returns false and writes `out_reject`
 * (`GOBOT_QP_STATUS_INFEASIBLE` or `GOBOT_QP_STATUS_NUMERICAL_ERROR`). */
[[nodiscard]] bool ValidateProblemMath(const gobot_qp_problem_t& problem,
                                       const gobot_qp_settings_t& settings,
                                       gobot_qp_status_t& out_reject) noexcept;

/* Evaluates unscaled KKT metrics directly from the original QP definition. */
[[nodiscard]] gobot_qp_kkt_metrics_t EvaluateKktUnchecked(
    const gobot_qp_problem_t& problem,
    const double* x,
    const double* dual_eq,
    const double* dual_ineq,
    const double* dual_lb,
    const double* dual_ub) noexcept;

[[nodiscard]] bool KktSatisfiesOptimalUnchecked(
    const gobot_qp_kkt_metrics_t& kkt,
    const gobot_qp_problem_t& problem,
    const double* x,
    const gobot_qp_settings_t& settings) noexcept;

/* Exact zero-allocation Shewchuk floating-point expansion Farkas certifier. */
[[nodiscard]] bool VerifyFarkasUnchecked(const gobot_qp_problem_t& problem,
                                         const double* dual_eq,
                                         const double* dual_ineq,
                                         const double* dual_lb,
                                         const double* dual_ub) noexcept;

}  // namespace gobot::control::qp_detail

#endif  // GOBOT_CONTROL_QP_INTERNAL_HPP
