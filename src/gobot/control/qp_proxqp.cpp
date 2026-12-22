/*
 * Gobot standalone control SDK pre-allocated dense ProxQP v0.8.4 backend
 * (v1.1 / M1.3).
 *
 * Compiled with `-fexceptions` ONLY for ProxSuite's internal C++ constructors,
 * while strictly enforcing `-ffp-contract=off -fno-fast-math
 * -fno-unsafe-math-optimizations`, hidden visibility, and `try/catch(...)`
 * barriers on every `extern "C"` entry point so zero C++ exceptions ever cross
 * the C ABI boundary.
 *
 * Safety & numerical invariants:
 * - Per-call calling-thread IEEE-754 FP environment check (`FE_TONEAREST`,
 *   zero FTZ/DAZ) before any solve or solver creation.
 * - Pre-allocated solver and staging buffers (`0` Rust/C++/Eigen/libc heap
 *   allocations in hot-loop `gobot_qp_solver_solve`).
 * - Exact row inf-norm scaling for every non-zero constraint row (never drops
 *   tiny rows like `1e-14 * x <= 0`).
 * - Mandatory independent unscaled KKT verification before returning `OPTIMAL`
 *   and exact zero-tolerance Shewchuk Farkas certification before returning
 *   `INFEASIBLE` (uncertified exits downgrade to `NUMERICAL_ERROR`).
 * - Unconditional `reset_state()` on every non-`OPTIMAL` outcome so stale
 *   warm-start history cannot contaminate subsequent solves.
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
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>

#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-anon-enum-enum-conversion"
#pragma clang diagnostic ignored "-Wunused-parameter"
#pragma clang diagnostic ignored "-Wsign-compare"
#pragma clang diagnostic ignored "-Wpedantic"
#pragma clang diagnostic ignored "-Wshadow"
#pragma clang diagnostic ignored "-Wignored-qualifiers"
#pragma clang diagnostic ignored "-Wdeprecated-copy"
#elif defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-parameter"
#pragma GCC diagnostic ignored "-Wsign-compare"
#pragma GCC diagnostic ignored "-Wpedantic"
#pragma GCC diagnostic ignored "-Wignored-qualifiers"
#pragma GCC diagnostic ignored "-Wdeprecated-copy"
#pragma GCC diagnostic ignored "-Wconversion"
#pragma GCC diagnostic ignored "-Wunused-but-set-variable"
#pragma GCC diagnostic ignored "-Wunused-variable"
#endif
#include <Eigen/Core>
#include <proxsuite/proxqp/dense/dense.hpp>
#if defined(__clang__)
#pragma clang diagnostic pop
#elif defined(__GNUC__)
#pragma GCC diagnostic pop
#endif

static_assert(EIGEN_WORLD_VERSION == 3 && EIGEN_MAJOR_VERSION == 4 && EIGEN_MINOR_VERSION == 0,
              "Gobot control SDK requires pinned vendored Eigen 3.4.0");
static_assert(PROXSUITE_MAJOR_VERSION == 0 && PROXSUITE_MINOR_VERSION == 8 &&
                  PROXSUITE_PATCH_VERSION == 4,
              "Gobot control SDK requires pinned vendored ProxSuite 0.8.4");
#ifndef EIGEN_MPL2_ONLY
#error "Gobot control SDK must be compiled with EIGEN_MPL2_ONLY"
#endif

struct gobot_qp_solver_t {
    proxsuite::proxqp::isize cap_n;
    proxsuite::proxqp::isize cap_eq;
    proxsuite::proxqp::isize cap_ineq;
    proxsuite::proxqp::isize last_m_eq;
    proxsuite::proxqp::isize last_m_ineq;
    bool warm_start_enabled;
    bool initialized;
    bool can_warm_start;
    double inf_bound;

    std::unique_ptr<proxsuite::proxqp::dense::QP<double>> qp;

    /* Pre-allocated staging buffers so hot-loop solve() never allocates on the heap. */
    proxsuite::proxqp::dense::Mat<double> h_buf;
    proxsuite::proxqp::dense::Vec<double> g_buf;
    proxsuite::proxqp::dense::Mat<double> a_eq_buf;
    proxsuite::proxqp::dense::Vec<double> b_eq_buf;
    proxsuite::proxqp::dense::Vec<double> eq_scale_buf;
    proxsuite::proxqp::dense::Mat<double> c_ineq_buf;
    proxsuite::proxqp::dense::Vec<double> l_ineq_buf;
    proxsuite::proxqp::dense::Vec<double> u_ineq_buf;
    proxsuite::proxqp::dense::Vec<double> ineq_scale_buf;
    proxsuite::proxqp::dense::Vec<double> l_box_buf;
    proxsuite::proxqp::dense::Vec<double> u_box_buf;

    gobot_qp_solver_t(proxsuite::proxqp::isize n,
                      proxsuite::proxqp::isize n_eq,
                      proxsuite::proxqp::isize n_in,
                      bool warm_start)
        : cap_n(n),
          cap_eq(n_eq),
          cap_ineq(n_in),
          last_m_eq(-1),
          last_m_ineq(-1),
          warm_start_enabled(warm_start),
          initialized(false),
          can_warm_start(false),
          inf_bound(proxsuite::helpers::infinite_bound<double>::value()),
          qp(std::make_unique<proxsuite::proxqp::dense::QP<double>>(
              n,
              n_eq,
              n_in,
              /*box_constraints=*/true,
              proxsuite::proxqp::DenseBackend::PrimalDualLDLT)),
          h_buf(n, n),
          g_buf(n),
          a_eq_buf(n_eq, n),
          b_eq_buf(n_eq),
          eq_scale_buf(n_eq),
          c_ineq_buf(n_in, n),
          l_ineq_buf(n_in),
          u_ineq_buf(n_in),
          ineq_scale_buf(n_in),
          l_box_buf(n),
          u_box_buf(n) {
        qp->settings.verbose = false;
        qp->settings.compute_timings = false;
        qp->settings.primal_infeasibility_solving = false;
        qp->settings.compute_preconditioner = true;
        qp->settings.update_preconditioner = true;
        h_buf.setZero();
        g_buf.setZero();
        a_eq_buf.setZero();
        b_eq_buf.setZero();
        eq_scale_buf.setZero();
        c_ineq_buf.setZero();
        l_ineq_buf.fill(-inf_bound);
        u_ineq_buf.fill(+inf_bound);
        ineq_scale_buf.setZero();
        l_box_buf.fill(-inf_bound);
        u_box_buf.fill(+inf_bound);
    }

    void reset_state() noexcept {
        can_warm_start = false;
        last_m_eq = -1;
        last_m_ineq = -1;
        if (qp) {
            qp->cleanup();
            qp->results.x.setZero();
            qp->results.y.setZero();
            qp->results.z.setZero();
        }
    }
};

namespace {

using proxsuite::proxqp::InitialGuessStatus;
using proxsuite::proxqp::QPSolverOutput;
using proxsuite::proxqp::isize;
using proxsuite::proxqp::dense::MatRef;
using proxsuite::proxqp::dense::VecRef;

[[nodiscard]] gobot_qp_backend_status_t EncodeRawBackendStatus(QPSolverOutput s) noexcept {
    switch (s) {
        case QPSolverOutput::PROXQP_SOLVED:
            return GOBOT_QP_BACKEND_SOLVED;
        case QPSolverOutput::PROXQP_MAX_ITER_REACHED:
            return GOBOT_QP_BACKEND_MAX_ITER_REACHED;
        case QPSolverOutput::PROXQP_PRIMAL_INFEASIBLE:
            return GOBOT_QP_BACKEND_PRIMAL_INFEASIBLE;
        case QPSolverOutput::PROXQP_SOLVED_CLOSEST_PRIMAL_FEASIBLE:
            return GOBOT_QP_BACKEND_SOLVED_CLOSEST_PRIMAL_FEASIBLE;
        case QPSolverOutput::PROXQP_DUAL_INFEASIBLE:
            return GOBOT_QP_BACKEND_DUAL_INFEASIBLE;
        case QPSolverOutput::PROXQP_NOT_RUN:
            return GOBOT_QP_BACKEND_NOT_RUN;
        default:
            return GOBOT_QP_BACKEND_UNKNOWN;
    }
}

void ScrubPrimal(gobot_qp_solution_t* out_solution) noexcept {
    std::memset(out_solution->x, 0, sizeof(out_solution->x));
}

void ScrubDuals(gobot_qp_solution_t* out_solution) noexcept {
    std::memset(out_solution->dual_eq, 0, sizeof(out_solution->dual_eq));
    std::memset(out_solution->dual_ineq, 0, sizeof(out_solution->dual_ineq));
    std::memset(out_solution->dual_lb, 0, sizeof(out_solution->dual_lb));
    std::memset(out_solution->dual_ub, 0, sizeof(out_solution->dual_ub));
}

void ScrubSolutionFresh(gobot_qp_solution_t* out_solution,
                        std::uint32_t n,
                        std::uint32_t m_eq,
                        std::uint32_t m_ineq) noexcept {
    std::memset(out_solution, 0, sizeof(gobot_qp_solution_t));
    out_solution->struct_size = static_cast<std::uint32_t>(sizeof(gobot_qp_solution_t));
    out_solution->qp_status = GOBOT_QP_STATUS_NUMERICAL_ERROR;
    out_solution->raw_backend_status = GOBOT_QP_BACKEND_NOT_RUN;
    out_solution->n = n;
    out_solution->m_eq = m_eq;
    out_solution->m_ineq = m_ineq;
    out_solution->iterations = 0ULL;
    out_solution->kkt = gobot::control::qp_detail::MakeInvalidKktMetrics();
}

[[nodiscard]] bool SolutionOverlapsInputs(const gobot_qp_solution_t* out_solution,
                                          const gobot_qp_problem_t* problem,
                                          const gobot_qp_settings_t* settings) noexcept {
    using gobot::control::qp_detail::RangesOverlap;
    const std::size_t sol_bytes = sizeof(gobot_qp_solution_t);
    if (RangesOverlap(out_solution, sol_bytes, problem, sizeof(gobot_qp_problem_t)) ||
        RangesOverlap(out_solution, sol_bytes, settings, sizeof(gobot_qp_settings_t))) {
        return true;
    }
    const std::size_t h_bytes = static_cast<std::size_t>(problem->h_len) * sizeof(double);
    const std::size_t g_bytes = static_cast<std::size_t>(problem->g_len) * sizeof(double);
    const std::size_t a_eq_bytes = static_cast<std::size_t>(problem->a_eq_len) * sizeof(double);
    const std::size_t b_eq_bytes = static_cast<std::size_t>(problem->b_eq_len) * sizeof(double);
    const std::size_t a_ineq_bytes =
        static_cast<std::size_t>(problem->a_ineq_len) * sizeof(double);
    const std::size_t u_ineq_bytes =
        static_cast<std::size_t>(problem->u_ineq_len) * sizeof(double);
    const std::size_t lb_bytes = static_cast<std::size_t>(problem->lb_len) * sizeof(double);
    const std::size_t ub_bytes = static_cast<std::size_t>(problem->ub_len) * sizeof(double);
    return RangesOverlap(out_solution, sol_bytes, problem->h_row_major, h_bytes) ||
           RangesOverlap(out_solution, sol_bytes, problem->g, g_bytes) ||
           RangesOverlap(out_solution, sol_bytes, problem->a_eq_row_major, a_eq_bytes) ||
           RangesOverlap(out_solution, sol_bytes, problem->b_eq, b_eq_bytes) ||
           RangesOverlap(out_solution, sol_bytes, problem->a_ineq_row_major, a_ineq_bytes) ||
           RangesOverlap(out_solution, sol_bytes, problem->u_ineq, u_ineq_bytes) ||
           RangesOverlap(out_solution, sol_bytes, problem->lb, lb_bytes) ||
           RangesOverlap(out_solution, sol_bytes, problem->ub, ub_bytes);
}

}  // namespace

extern "C" {

gobot_status_t gobot_qp_solver_create(uint32_t cap_n,
                                      uint32_t cap_eq,
                                      uint32_t cap_ineq,
                                      uint32_t warm_start,
                                      gobot_qp_solver_t** out_solver) {
    if (!gobot::control::detail::CheckThreadFpEnvFast()) {
        return GOBOT_STATUS_FP_ENV_ERROR;
    }
    if (out_solver == nullptr || warm_start > 1U || cap_n == 0U) {
        return GOBOT_STATUS_INVALID_ARGUMENT;
    }
    if (cap_n > GOBOT_QP_MAX_VARS || cap_eq > GOBOT_QP_MAX_EQ || cap_ineq > GOBOT_QP_MAX_INEQ) {
        return GOBOT_STATUS_CAPACITY_EXCEEDED;
    }
    try {
        auto* solver = new gobot_qp_solver_t(static_cast<isize>(cap_n),
                                             static_cast<isize>(cap_eq),
                                             static_cast<isize>(cap_ineq),
                                             warm_start != 0U);
        *out_solver = solver;
        return GOBOT_STATUS_OK;
    } catch (...) {
        return GOBOT_STATUS_INTERNAL_ERROR;
    }
}

void gobot_qp_solver_destroy(gobot_qp_solver_t* solver) {
    delete solver;
}

gobot_status_t gobot_qp_solver_reset(gobot_qp_solver_t* solver) {
    if (solver == nullptr) {
        return GOBOT_STATUS_INVALID_ARGUMENT;
    }
    solver->reset_state();
    return GOBOT_STATUS_OK;
}

gobot_status_t gobot_qp_solver_capacity(const gobot_qp_solver_t* solver,
                                        uint32_t* out_cap_n,
                                        uint32_t* out_cap_eq,
                                        uint32_t* out_cap_ineq,
                                        uint32_t* out_warm_start) {
    if (solver == nullptr) {
        return GOBOT_STATUS_INVALID_ARGUMENT;
    }
    if (out_cap_n != nullptr) {
        *out_cap_n = static_cast<uint32_t>(solver->cap_n);
    }
    if (out_cap_eq != nullptr) {
        *out_cap_eq = static_cast<uint32_t>(solver->cap_eq);
    }
    if (out_cap_ineq != nullptr) {
        *out_cap_ineq = static_cast<uint32_t>(solver->cap_ineq);
    }
    if (out_warm_start != nullptr) {
        *out_warm_start = solver->warm_start_enabled ? 1U : 0U;
    }
    return GOBOT_STATUS_OK;
}

gobot_status_t gobot_qp_solver_solve(gobot_qp_solver_t* solver,
                                     const gobot_qp_problem_t* problem,
                                     const gobot_qp_settings_t* settings,
                                     gobot_qp_solution_t* out_solution) {
    /* 1. Calling-thread IEEE-754 FP guard (fails closed without mutating out_solution). */
    if (!gobot::control::detail::CheckThreadFpEnvFast()) {
        return GOBOT_STATUS_FP_ENV_ERROR;
    }

    /* 2. ABI & pointer envelope checks (fail closed without mutating out_solution). */
    if (solver == nullptr || !solver->qp || out_solution == nullptr) {
        return GOBOT_STATUS_INVALID_ARGUMENT;
    }
    if (out_solution->struct_size != static_cast<std::uint32_t>(sizeof(gobot_qp_solution_t))) {
        return GOBOT_STATUS_ABI_MISMATCH;
    }
    const gobot_status_t prob_st = gobot::control::qp_detail::ValidateProblemEnvelope(problem);
    if (prob_st != GOBOT_STATUS_OK) {
        return prob_st;
    }
    const gobot_status_t set_st = gobot::control::qp_detail::ValidateSettingsEnvelope(settings);
    if (set_st != GOBOT_STATUS_OK) {
        return set_st;
    }
    if (SolutionOverlapsInputs(out_solution, problem, settings)) {
        return GOBOT_STATUS_INVALID_ARGUMENT;
    }

    /* 3. Capacity & fixed primal-dimension checks (fail closed without mutating out_solution). */
    const isize n = static_cast<isize>(problem->n);
    const isize m_eq = static_cast<isize>(problem->m_eq);
    const isize m_ineq = static_cast<isize>(problem->m_ineq);
    if (n > solver->cap_n || m_eq > solver->cap_eq || m_ineq > solver->cap_ineq) {
        return GOBOT_STATUS_CAPACITY_EXCEEDED;
    }
    if (n != solver->cap_n) {
        return GOBOT_STATUS_DIMENSION_MISMATCH;
    }

    /* 4. Scrub out_solution completely fresh before any mathematical work so a
     *    previous optimal solution can never survive a failed solve. */
    ScrubSolutionFresh(out_solution, problem->n, problem->m_eq, problem->m_ineq);

    try {
        gobot::control::alloc_detail::SolveAllocScope alloc_scope;

        /* 5. Independent mathematical pre-validation (finiteness, SPD, trivial contradictions). */
        gobot_qp_status_t reject_status = GOBOT_QP_STATUS_NUMERICAL_ERROR;
        if (!gobot::control::qp_detail::ValidateProblemMath(*problem, *settings, reject_status)) {
            solver->reset_state();
            out_solution->qp_status = reject_status;
            return GOBOT_STATUS_OK;
        }

        const isize dim = solver->cap_n;
        const isize eq_cap = solver->cap_eq;
        const isize in_cap = solver->cap_ineq;
        const double inf = solver->inf_bound;

        /* Populate symmetrized row-major H and g. */
        for (isize i = 0; i < dim; ++i) {
            solver->g_buf(i) = problem->g[i];
            for (isize j = i; j < dim; ++j) {
                const double mid =
                    0.5 * (problem->h_row_major[i * dim + j] + problem->h_row_major[j * dim + i]);
                solver->h_buf(i, j) = mid;
                solver->h_buf(j, i) = mid;
            }
        }

        /* Populate equalities with exact row inf-norm scaling for every non-zero row.
         * Only strictly zero rows (`row_max == 0.0`) are treated as trivial. */
        for (isize i = 0; i < m_eq; ++i) {
            double row_max = 0.0;
            for (isize j = 0; j < dim; ++j) {
                row_max = std::max(row_max, std::abs(problem->a_eq_row_major[i * dim + j]));
            }
            if (row_max == 0.0) {
                solver->eq_scale_buf(i) = 0.0;
                solver->b_eq_buf(i) = 0.0;
                solver->a_eq_buf.row(i).setZero();
            } else {
                const double b_scaled = problem->b_eq[i] / row_max;
                if (!std::isfinite(b_scaled)) {
                    solver->reset_state();
                    out_solution->qp_status = GOBOT_QP_STATUS_NUMERICAL_ERROR;
                    return GOBOT_STATUS_OK;
                }
                solver->eq_scale_buf(i) = row_max;
                solver->b_eq_buf(i) = b_scaled;
                for (isize j = 0; j < dim; ++j) {
                    solver->a_eq_buf(i, j) = problem->a_eq_row_major[i * dim + j] / row_max;
                }
            }
        }
        for (isize i = m_eq; i < eq_cap; ++i) {
            solver->eq_scale_buf(i) = 0.0;
            solver->b_eq_buf(i) = 0.0;
            solver->a_eq_buf.row(i).setZero();
        }

        /* Populate inequalities (-inf <= A_ineq x <= u_ineq) with exact row inf-norm scaling. */
        bool any_nonzero_ineq = false;
        for (isize i = 0; i < m_ineq; ++i) {
            double row_max = 0.0;
            for (isize j = 0; j < dim; ++j) {
                row_max = std::max(row_max, std::abs(problem->a_ineq_row_major[i * dim + j]));
            }
            if (row_max == 0.0) {
                solver->ineq_scale_buf(i) = 0.0;
                solver->c_ineq_buf.row(i).setZero();
                solver->l_ineq_buf(i) = -1.0;
                solver->u_ineq_buf(i) = +1.0;
            } else {
                any_nonzero_ineq = true;
                solver->ineq_scale_buf(i) = row_max;
                for (isize j = 0; j < dim; ++j) {
                    solver->c_ineq_buf(i, j) = problem->a_ineq_row_major[i * dim + j] / row_max;
                }
                const double u_scaled = problem->u_ineq[i] / row_max;
                solver->l_ineq_buf(i) = -inf;
                if (!std::isfinite(u_scaled)) {
                    solver->u_ineq_buf(i) = (problem->u_ineq[i] >= 0.0) ? +inf : -inf;
                } else {
                    solver->u_ineq_buf(i) = std::clamp(u_scaled, -inf, +inf);
                }
            }
        }
        for (isize i = m_ineq; i < in_cap; ++i) {
            solver->ineq_scale_buf(i) = 0.0;
            solver->l_ineq_buf(i) = -1.0;
            solver->u_ineq_buf(i) = +1.0;
            solver->c_ineq_buf.row(i).setZero();
        }
        /* ProxSuite's `Model::is_valid()` (active under `-UNDEBUG` / `ALLOC_CHECK`)
         * requires `!C.isZero()` whenever `n_in > 0`. Place a non-binding unbounded
         * dummy row in the last slot when all active inequality rows are zero/absent. */
        if (in_cap > 0 && !any_nonzero_ineq) {
            const isize slot = in_cap - 1;
            solver->c_ineq_buf(slot, 0) = 1.0;
            solver->l_ineq_buf(slot) = -inf;
            solver->u_ineq_buf(slot) = +inf;
        }

        /* Populate box bounds (`infinite_bound` denotes unbounded). */
        for (isize j = 0; j < dim; ++j) {
            if (problem->lb != nullptr && std::isfinite(problem->lb[j])) {
                solver->l_box_buf(j) = std::max(problem->lb[j], -inf);
            } else {
                solver->l_box_buf(j) = -inf;
            }
            if (problem->ub != nullptr && std::isfinite(problem->ub[j])) {
                solver->u_box_buf(j) = std::min(problem->ub[j], +inf);
            } else {
                solver->u_box_buf(j) = +inf;
            }
        }

        auto& qp = *solver->qp;
        qp.settings.max_iter = static_cast<isize>(settings->max_iter);
        qp.settings.eps_abs = settings->eps_abs;
        qp.settings.eps_rel = settings->eps_rel;
        qp.settings.check_duality_gap = (settings->check_duality_gap != 0U);
        qp.settings.eps_duality_gap_abs = settings->eps_abs;
        qp.settings.eps_duality_gap_rel = settings->eps_rel;
        qp.settings.eps_primal_inf = 1e-6;
        qp.settings.eps_dual_inf = 0.0;
        qp.settings.verbose = false;
        qp.settings.compute_timings = false;
        qp.settings.primal_infeasibility_solving = false;
        qp.settings.default_rho = 1e-6;
        qp.settings.default_mu_eq = 1e-3;
        qp.settings.default_mu_in = 1e-1;

        const bool structure_changed = (solver->last_m_eq != m_eq);
        const bool use_warm = solver->initialized && solver->warm_start_enabled &&
                              solver->can_warm_start && !structure_changed;
        if (use_warm) {
            for (isize i = m_ineq; i < in_cap; ++i) {
                qp.results.z(i) = 0.0;
                qp.work.z_prev(i) = 0.0;
                qp.work.active_set_up(i) = false;
                qp.work.active_set_low(i) = false;
                qp.work.active_inequalities(i) = false;
            }
            qp.settings.initial_guess = InitialGuessStatus::COLD_START_WITH_PREVIOUS_RESULT;
        } else {
            qp.cleanup();
            qp.results.x.setZero();
            qp.results.y.setZero();
            qp.results.z.setZero();
            qp.settings.initial_guess = InitialGuessStatus::EQUALITY_CONSTRAINED_INITIAL_GUESS;
        }

        proxsuite::optional<MatRef<double>> h_opt(solver->h_buf);
        proxsuite::optional<VecRef<double>> g_opt(solver->g_buf);
        proxsuite::optional<MatRef<double>> a_opt =
            eq_cap > 0 ? proxsuite::optional<MatRef<double>>(solver->a_eq_buf)
                       : proxsuite::nullopt;
        proxsuite::optional<VecRef<double>> b_opt =
            eq_cap > 0 ? proxsuite::optional<VecRef<double>>(solver->b_eq_buf)
                       : proxsuite::nullopt;
        proxsuite::optional<MatRef<double>> c_opt =
            in_cap > 0 ? proxsuite::optional<MatRef<double>>(solver->c_ineq_buf)
                       : proxsuite::nullopt;
        proxsuite::optional<VecRef<double>> l_opt =
            in_cap > 0 ? proxsuite::optional<VecRef<double>>(solver->l_ineq_buf)
                       : proxsuite::nullopt;
        proxsuite::optional<VecRef<double>> u_opt =
            in_cap > 0 ? proxsuite::optional<VecRef<double>>(solver->u_ineq_buf)
                       : proxsuite::nullopt;
        proxsuite::optional<VecRef<double>> l_box_opt(solver->l_box_buf);
        proxsuite::optional<VecRef<double>> u_box_opt(solver->u_box_buf);

        if (!solver->initialized) {
            qp.init(h_opt,
                    g_opt,
                    a_opt,
                    b_opt,
                    c_opt,
                    l_opt,
                    u_opt,
                    l_box_opt,
                    u_box_opt,
                    /*compute_preconditioner=*/true);
            solver->initialized = true;
        } else {
            qp.update(h_opt,
                      g_opt,
                      a_opt,
                      b_opt,
                      c_opt,
                      l_opt,
                      u_opt,
                      l_box_opt,
                      u_box_opt,
                      /*update_preconditioner=*/true);
        }

        qp.solve();

        out_solution->iterations =
            qp.results.info.iter > 0 ? static_cast<std::uint64_t>(qp.results.info.iter) : 0ULL;
        out_solution->raw_backend_status = EncodeRawBackendStatus(qp.results.info.status);

        gobot_qp_status_t raw_mapped = GOBOT_QP_STATUS_NUMERICAL_ERROR;
        switch (qp.results.info.status) {
            case QPSolverOutput::PROXQP_SOLVED:
                raw_mapped = GOBOT_QP_STATUS_OPTIMAL;
                break;
            case QPSolverOutput::PROXQP_PRIMAL_INFEASIBLE:
                raw_mapped = GOBOT_QP_STATUS_INFEASIBLE;
                break;
            case QPSolverOutput::PROXQP_MAX_ITER_REACHED:
                raw_mapped = GOBOT_QP_STATUS_MAX_ITER;
                break;
            case QPSolverOutput::PROXQP_DUAL_INFEASIBLE:
            case QPSolverOutput::PROXQP_SOLVED_CLOSEST_PRIMAL_FEASIBLE:
            case QPSolverOutput::PROXQP_NOT_RUN:
            default:
                raw_mapped = GOBOT_QP_STATUS_NUMERICAL_ERROR;
                break;
        }

        for (isize j = 0; j < dim; ++j) {
            out_solution->x[j] = qp.results.x(j);
        }

        if (raw_mapped == GOBOT_QP_STATUS_INFEASIBLE) {
            /* Extract single-unscaled Farkas certificate from `qp.work.dw_aug`. */
            for (isize i = 0; i < m_eq; ++i) {
                const double s = solver->eq_scale_buf(i);
                out_solution->dual_eq[i] =
                    (s > 0.0) ? (qp.work.dw_aug(dim + i) / s) : 0.0;
            }
            for (isize i = 0; i < m_ineq; ++i) {
                const double s = solver->ineq_scale_buf(i);
                out_solution->dual_ineq[i] =
                    (s > 0.0) ? (qp.work.dw_aug(dim + eq_cap + i) / s) : 0.0;
            }
            for (isize j = 0; j < dim; ++j) {
                const double zb = qp.work.dw_aug(dim + eq_cap + in_cap + j);
                out_solution->dual_ub[j] = zb > 0.0 ? zb : 0.0;
                out_solution->dual_lb[j] = zb < 0.0 ? -zb : 0.0;
            }
        } else {
            for (isize i = 0; i < m_eq; ++i) {
                const double s = solver->eq_scale_buf(i);
                out_solution->dual_eq[i] = (s > 0.0) ? (qp.results.y(i) / s) : 0.0;
            }
            for (isize i = 0; i < m_ineq; ++i) {
                const double s = solver->ineq_scale_buf(i);
                out_solution->dual_ineq[i] = (s > 0.0) ? (qp.results.z(i) / s) : 0.0;
            }
            for (isize j = 0; j < dim; ++j) {
                const double zb = qp.results.z(in_cap + j);
                out_solution->dual_ub[j] = zb > 0.0 ? zb : 0.0;
                out_solution->dual_lb[j] = zb < 0.0 ? -zb : 0.0;
            }
        }

        /* 6. Independent unscaled KKT / exact Shewchuk Farkas certification. */
        out_solution->kkt = gobot::control::qp_detail::EvaluateKktUnchecked(
            *problem,
            out_solution->x,
            out_solution->dual_eq,
            out_solution->dual_ineq,
            out_solution->dual_lb,
            out_solution->dual_ub);

        if (raw_mapped == GOBOT_QP_STATUS_OPTIMAL) {
            if (gobot::control::qp_detail::KktSatisfiesOptimalUnchecked(
                    out_solution->kkt, *problem, out_solution->x, *settings)) {
                out_solution->qp_status = GOBOT_QP_STATUS_OPTIMAL;
                solver->can_warm_start = true;
                solver->last_m_eq = m_eq;
                solver->last_m_ineq = m_ineq;
            } else {
                solver->reset_state();
                ScrubPrimal(out_solution);
                ScrubDuals(out_solution);
                out_solution->qp_status = GOBOT_QP_STATUS_NUMERICAL_ERROR;
            }
        } else if (raw_mapped == GOBOT_QP_STATUS_INFEASIBLE) {
            solver->reset_state();
            if (gobot::control::qp_detail::VerifyFarkasUnchecked(*problem,
                                                                 out_solution->dual_eq,
                                                                 out_solution->dual_ineq,
                                                                 out_solution->dual_lb,
                                                                 out_solution->dual_ub)) {
                ScrubPrimal(out_solution);
                out_solution->qp_status = GOBOT_QP_STATUS_INFEASIBLE;
            } else {
                ScrubPrimal(out_solution);
                ScrubDuals(out_solution);
                out_solution->qp_status = GOBOT_QP_STATUS_NUMERICAL_ERROR;
            }
        } else if (raw_mapped == GOBOT_QP_STATUS_MAX_ITER) {
            solver->reset_state();
            ScrubPrimal(out_solution);
            ScrubDuals(out_solution);
            out_solution->qp_status = GOBOT_QP_STATUS_MAX_ITER;
        } else {
            solver->reset_state();
            ScrubPrimal(out_solution);
            ScrubDuals(out_solution);
            out_solution->qp_status = GOBOT_QP_STATUS_NUMERICAL_ERROR;
        }

        return GOBOT_STATUS_OK;
    } catch (...) {
        solver->reset_state();
        ScrubSolutionFresh(out_solution, problem->n, problem->m_eq, problem->m_ineq);
        out_solution->raw_backend_status = GOBOT_QP_BACKEND_UNKNOWN;
        return GOBOT_STATUS_OK;
    }
}

}  // extern "C"
