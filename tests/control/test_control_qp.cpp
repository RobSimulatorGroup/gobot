/*
 * Comprehensive C++20 verification suite for Gobot M1.3 dense QP solver,
 * independent unscaled KKT evaluator, and exact Shewchuk Farkas certifier.
 *
 * Covers:
 * - Row-major non-square rectangular constraint matrices (A_eq, A_ineq).
 * - Zero-row, one-sided unbounded, and two-sided unbounded contracts.
 * - ABI, buffer-length, capacity, pointer-overlap, and failure output hygiene
 *   (ABI/FP-env errors leave out_solution untouched; math failures scrub prior
 *   optimal solutions and reset warm-start state).
 * - Independent KKT & exact Shewchuk Farkas adversarial cases (NaN, forged
 *   missing box bounds, 1e-14 tiny rows, subnormals, 2^-46 / 2^-52 1-ULP
 *   unbounded perturbations, 1e16+1-1e16 absorption, half-bounded feasible).
 * - Completely synthetic 15-DOF / 64-ineq near-contradictory edge QP triggering
 *   ProxQP PRIMAL_INFEASIBLE with strict Shewchuk rejection -> NUMERICAL_ERROR.
 * - Cross-thread solver ownership transfer and executing-thread FP-env guards.
 *
 * Copyright (c) 2021-2026, RobSimulatorGroup.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <array>
#include <cfenv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <thread>
#include <vector>

#include "gobot/control/sdk.hpp"

namespace {

#define CHECK(cond, msg)                                                            \
    do {                                                                            \
        if (!(cond)) {                                                              \
            std::fprintf(stderr, "FAIL (%s:%d): %s\n", __FILE__, __LINE__, (msg));  \
            return 1;                                                               \
        }                                                                           \
    } while (false)

inline double DoubleFromBits(std::uint64_t bits) noexcept {
    double v = 0.0;
    std::memcpy(&v, &bits, sizeof(double));
    return v;
}

#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
inline std::uint32_t GetMxcsr() noexcept {
    std::uint32_t val = 0U;
    __asm__ __volatile__("stmxcsr %0" : "=m"(val));
    return val;
}
inline void SetMxcsr(std::uint32_t val) noexcept {
    __asm__ __volatile__("ldmxcsr %0" : : "m"(val));
}
#endif

int TestRectangularRowMajorLayout() {
    using namespace gobot::control;

    /* Rectangular equality matrix A_eq (m_eq = 2, n = 4) and rectangular
     * inequality matrix A_ineq (m_ineq = 5, n = 4) with strongly asymmetric
     * entries so any row-major vs col-major transposition bug fails immediately.
     *
     * min 0.5 * ||x||^2 + g^T x
     * s.t. 1*x0 + 2*x1 + 3*x2 + 4*x3 = 10
     *      5*x0 - 1*x1 + 0*x2 + 2*x3 = 3
     *      0*x0 + 0*x1 + 1*x2 + 0*x3 <= 0.5
     *      1*x0 + 0*x1 + 0*x2 + 0*x3 <= 2.0
     *      -1*x0 + 0*x1 + 0*x2 + 0*x3 <= 2.0
     *      0*x0 + 1*x1 - 2*x2 + 1*x3 <= 5.0
     *      0*x0 + 0*x1 + 0*x2 + 1*x3 <= 3.0
     */
    const std::array<double, 16> h = {
        2.0, 0.2, 0.0, 0.0,
        0.2, 3.0, 0.1, 0.0,
        0.0, 0.1, 4.0, 0.3,
        0.0, 0.0, 0.3, 2.5,
    };
    const std::array<double, 4> g = {-1.0, 0.5, -6.0, -2.0};
    const std::array<double, 8> a_eq = {
        1.0,  2.0, 3.0, 4.0,
        5.0, -1.0, 0.0, 2.0,
    };
    const std::array<double, 2> b_eq = {10.0, 3.0};
    const std::array<double, 20> a_ineq = {
        0.0, 0.0,  1.0, 0.0,
        1.0, 0.0,  0.0, 0.0,
       -1.0, 0.0,  0.0, 0.0,
        0.0, 1.0, -2.0, 1.0,
        0.0, 0.0,  0.0, 1.0,
    };
    const std::array<double, 5> u_ineq = {0.5, 2.0, 2.0, 5.0, 3.0};
    const std::array<double, 4> lb = {-5.0, -5.0, -5.0, -5.0};
    const std::array<double, 4> ub = {5.0, 5.0, 5.0, 5.0};

    QpProblem prob = GOBOT_QP_PROBLEM_INIT;
    prob.n = 4U;
    prob.m_eq = 2U;
    prob.m_ineq = 5U;
    prob.h_row_major = h.data();
    prob.h_len = h.size();
    prob.g = g.data();
    prob.g_len = g.size();
    prob.a_eq_row_major = a_eq.data();
    prob.a_eq_len = a_eq.size();
    prob.b_eq = b_eq.data();
    prob.b_eq_len = b_eq.size();
    prob.a_ineq_row_major = a_ineq.data();
    prob.a_ineq_len = a_ineq.size();
    prob.u_ineq = u_ineq.data();
    prob.u_ineq_len = u_ineq.size();
    prob.lb = lb.data();
    prob.lb_len = lb.size();
    prob.ub = ub.data();
    prob.ub_len = ub.size();

    ProxQpSolver solver;
    CHECK(ProxQpSolver::Create(4U, 4U, 8U, true, solver) == GOBOT_STATUS_OK,
          "create 4D solver");
    QpSolution sol = GOBOT_QP_SOLUTION_INIT;
    const QpSettings settings = DefaultQpSettings();
    CHECK(solver.Solve(prob, settings, sol) == GOBOT_STATUS_OK, "solve rectangular QP");
    CHECK(sol.qp_status == GOBOT_QP_STATUS_OPTIMAL, "rectangular QP must be OPTIMAL");
    CHECK(sol.raw_backend_status == GOBOT_QP_BACKEND_SOLVED, "backend SOLVED");

    /* Verify exact row-major equality satisfaction directly. */
    const double eq0 = 1.0 * sol.x[0] + 2.0 * sol.x[1] + 3.0 * sol.x[2] + 4.0 * sol.x[3];
    const double eq1 = 5.0 * sol.x[0] - 1.0 * sol.x[1] + 0.0 * sol.x[2] + 2.0 * sol.x[3];
    CHECK(std::abs(eq0 - 10.0) < 1e-6, "row-major eq0 mismatch");
    CHECK(std::abs(eq1 - 3.0) < 1e-6, "row-major eq1 mismatch");
    CHECK(sol.x[2] <= 0.5 + 1e-6, "row-major ineq0 active upper bound x2 <= 0.5");
    CHECK(sol.kkt.primal_eq_residual <= 1e-6, "KKT primal_eq");
    CHECK(sol.kkt.primal_ineq_violation <= 1e-6, "KKT primal_ineq");
    CHECK(sol.kkt.dual_stationarity_residual <= 1e-5, "KKT stationarity");
    CHECK(sol.kkt.complementarity_residual <= 1e-5, "KKT complementarity");
    return 0;
}

int TestZeroRowUnboundedAndFailureHygiene() {
    using namespace gobot::control;

    const std::array<double, 4> h = {2.0, 0.0, 0.0, 4.0};
    const std::array<double, 2> g = {-4.0, -8.0};

    /* 1) Zero-row constraints (m_eq = 0, m_ineq = 0) + completely unbounded (lb=ub=NULL).
     * Analytical optimum: x = (2, 2). */
    QpProblem prob = GOBOT_QP_PROBLEM_INIT;
    prob.n = 2U;
    prob.h_row_major = h.data();
    prob.h_len = h.size();
    prob.g = g.data();
    prob.g_len = g.size();
    /* Deliberately supply non-null pointers with len=0 to match Rust empty slice semantics. */
    const double dummy = 0.0;
    prob.a_eq_row_major = &dummy;
    prob.b_eq = &dummy;
    prob.a_ineq_row_major = &dummy;
    prob.u_ineq = &dummy;

    ProxQpSolver solver;
    CHECK(ProxQpSolver::Create(2U, 2U, 4U, true, solver) == GOBOT_STATUS_OK, "create 2D solver");
    const QpSettings settings = DefaultQpSettings();
    QpSolution sol = GOBOT_QP_SOLUTION_INIT;
    CHECK(solver.Solve(prob, settings, sol) == GOBOT_STATUS_OK, "solve unbounded 2D");
    CHECK(sol.qp_status == GOBOT_QP_STATUS_OPTIMAL, "unbounded 2D OPTIMAL");
    CHECK(std::abs(sol.x[0] - 2.0) < 1e-7 && std::abs(sol.x[1] - 2.0) < 1e-7,
          "unbounded 2D optimum (2, 2)");

    /* 2) One-sided unbounded: lb = {-inf, 3.0}, ub = NULL -> optimum (2, 3). */
    const std::array<double, 2> lb_half = {-std::numeric_limits<double>::infinity(), 3.0};
    prob.lb = lb_half.data();
    prob.lb_len = lb_half.size();
    CHECK(solver.Solve(prob, settings, sol) == GOBOT_STATUS_OK, "solve half-bounded 2D");
    CHECK(sol.qp_status == GOBOT_QP_STATUS_OPTIMAL, "half-bounded 2D OPTIMAL");
    CHECK(std::abs(sol.x[0] - 2.0) < 1e-7 && std::abs(sol.x[1] - 3.0) < 1e-7,
          "half-bounded 2D optimum (2, 3)");

    /* 3) ABI/capacity/dimension errors MUST leave caller's `sol` untouched! */
    const double saved_x0 = sol.x[0];
    const double saved_x1 = sol.x[1];
    QpProblem bad_len = prob;
    bad_len.h_len = 3U;
    CHECK(solver.Solve(bad_len, settings, sol) == GOBOT_STATUS_DIMENSION_MISMATCH,
          "wrong h_len must return DIMENSION_MISMATCH");
    CHECK(sol.x[0] == saved_x0 && sol.x[1] == saved_x1 &&
              sol.qp_status == GOBOT_QP_STATUS_OPTIMAL,
          "DIMENSION_MISMATCH must not mutate out_solution");

    QpProblem bad_null_len = prob;
    bad_null_len.ub = nullptr;
    bad_null_len.ub_len = 2U;
    CHECK(solver.Solve(bad_null_len, settings, sol) == GOBOT_STATUS_INVALID_ARGUMENT,
          "ub==NULL with ub_len!=0 must return INVALID_ARGUMENT");
    CHECK(sol.x[0] == saved_x0 && sol.x[1] == saved_x1,
          "INVALID_ARGUMENT must not mutate out_solution");

    QpProblem too_many_ineq = prob;
    std::array<double, 10> a5{};
    std::array<double, 5> u5{};
    too_many_ineq.m_ineq = 5U;
    too_many_ineq.a_ineq_row_major = a5.data();
    too_many_ineq.a_ineq_len = a5.size();
    too_many_ineq.u_ineq = u5.data();
    too_many_ineq.u_ineq_len = u5.size();
    CHECK(solver.Solve(too_many_ineq, settings, sol) == GOBOT_STATUS_CAPACITY_EXCEEDED,
          "m_ineq > cap_ineq must return CAPACITY_EXCEEDED");
    CHECK(sol.x[0] == saved_x0 && sol.x[1] == saved_x1,
          "CAPACITY_EXCEEDED must not mutate out_solution");

    /* 4) Mathematical failure (non-SPD Hessian) MUST wipe previous optimal solution
     *    inside reused `sol` AND reset warm-start state cleanly! */
    const std::array<double, 4> h_indef = {1.0, 2.0, 2.0, 1.0};
    QpProblem bad_math = prob;
    bad_math.h_row_major = h_indef.data();
    CHECK(solver.Solve(bad_math, settings, sol) == GOBOT_STATUS_OK,
          "non-SPD returns ABI OK + NUMERICAL_ERROR");
    CHECK(sol.qp_status == GOBOT_QP_STATUS_NUMERICAL_ERROR, "non-SPD -> NUMERICAL_ERROR");
    CHECK(sol.raw_backend_status == GOBOT_QP_BACKEND_NOT_RUN, "rejected before backend");
    CHECK(sol.x[0] == 0.0 && sol.x[1] == 0.0,
          "math failure must wipe previous optimal solution from out_solution");
    CHECK(!std::isfinite(sol.kkt.primal_eq_residual), "math failure sets invalid KKT");

    /* 5) Trivial box contradiction -> INFEASIBLE, wipes sol, recovers cleanly afterwards. */
    const std::array<double, 2> lb_bad = {4.0, 0.0};
    const std::array<double, 2> ub_bad = {1.0, 5.0};
    QpProblem contra = prob;
    contra.lb = lb_bad.data();
    contra.lb_len = 2U;
    contra.ub = ub_bad.data();
    contra.ub_len = 2U;
    CHECK(solver.Solve(contra, settings, sol) == GOBOT_STATUS_OK, "trivial contra ABI OK");
    CHECK(sol.qp_status == GOBOT_QP_STATUS_INFEASIBLE, "trivial box contra -> INFEASIBLE");
    CHECK(sol.x[0] == 0.0 && sol.x[1] == 0.0, "contra wipes x");

    /* 6) Recovery after failures must converge accurately with zero contamination. */
    CHECK(solver.Solve(prob, settings, sol) == GOBOT_STATUS_OK, "recovery solve");
    CHECK(sol.qp_status == GOBOT_QP_STATUS_OPTIMAL, "recovery OPTIMAL");
    CHECK(std::abs(sol.x[0] - 2.0) < 1e-7 && std::abs(sol.x[1] - 3.0) < 1e-7,
          "recovery matches exact optimum (2, 3)");
    return 0;
}

int TestKktAndExactShewchukFarkas() {
    using namespace gobot::control;

    const QpSettings settings = DefaultQpSettings();

    /* Closed-form KKT: min 0.5*(x0^2 + x1^2) - 2*x0 - 2*x1 s.t. x0+x1=1, x0<=0.25, x>=0. */
    const std::array<double, 4> h = {1.0, 0.0, 0.0, 1.0};
    const std::array<double, 2> g = {-2.0, -2.0};
    const std::array<double, 2> a_eq = {1.0, 1.0};
    const std::array<double, 1> b_eq = {1.0};
    const std::array<double, 2> a_ineq = {1.0, 0.0};
    const std::array<double, 1> u_ineq = {0.25};
    const std::array<double, 2> lb = {0.0, 0.0};

    QpProblem prob = GOBOT_QP_PROBLEM_INIT;
    prob.n = 2U;
    prob.m_eq = 1U;
    prob.m_ineq = 1U;
    prob.h_row_major = h.data();
    prob.h_len = 4U;
    prob.g = g.data();
    prob.g_len = 2U;
    prob.a_eq_row_major = a_eq.data();
    prob.a_eq_len = 2U;
    prob.b_eq = b_eq.data();
    prob.b_eq_len = 1U;
    prob.a_ineq_row_major = a_ineq.data();
    prob.a_ineq_len = 2U;
    prob.u_ineq = u_ineq.data();
    prob.u_ineq_len = 1U;
    prob.lb = lb.data();
    prob.lb_len = 2U;

    const std::array<double, 2> x = {0.25, 0.75};
    const std::array<double, 1> d_eq = {1.25};
    const std::array<double, 1> d_in = {0.5};
    const std::array<double, 2> d_zero = {0.0, 0.0};
    QpDualView duals = GOBOT_QP_DUAL_VIEW_INIT;
    duals.dual_eq = d_eq.data();
    duals.dual_eq_len = 1U;
    duals.dual_ineq = d_in.data();
    duals.dual_ineq_len = 1U;
    duals.dual_lb = d_zero.data();
    duals.dual_lb_len = 2U;
    duals.dual_ub = d_zero.data();
    duals.dual_ub_len = 2U;

    QpKktMetrics kkt{};
    CHECK(QpEvaluateKkt(prob, x, duals, kkt) == GOBOT_STATUS_OK, "evaluate KKT closed form");
    CHECK(kkt.primal_eq_residual < 1e-15 && kkt.primal_ineq_violation < 1e-15 &&
              kkt.dual_stationarity_residual < 1e-15 && kkt.dual_sign_violation < 1e-15 &&
              kkt.complementarity_residual < 1e-15,
          "closed-form KKT residuals must be < 1e-15");
    bool ok = false;
    CHECK(QpKktSatisfiesOptimal(kkt, prob, x, settings, ok) == GOBOT_STATUS_OK && ok,
          "closed-form KKT satisfies_optimal");

    /* Forged dual_ub on missing ub must fail KKT! */
    const std::array<double, 2> d_forged = {1.0, 0.0};
    QpDualView bad_duals = duals;
    bad_duals.dual_ub = d_forged.data();
    CHECK(QpEvaluateKkt(prob, x, bad_duals, kkt) == GOBOT_STATUS_OK, "eval forged dual_ub");
    CHECK(QpKktSatisfiesOptimal(kkt, prob, x, settings, ok) == GOBOT_STATUS_OK && !ok,
          "forged dual_ub on NULL ub must fail KKT");

    /* Subnormal row pre-normalization check: smallest positive subnormal & DBL_MIN. */
    const std::array<double, 1> h1 = {1.0};
    const std::array<double, 1> g1 = {-1.0};
    const std::array<double, 1> u0 = {0.0};
    const std::array<double, 1> x04 = {0.4};
    const std::array<double, 1> z1 = {0.0};
    for (const double coeff : {DoubleFromBits(1ULL), std::numeric_limits<double>::min()}) {
        const std::array<double, 1> a_sub = {coeff};
        QpProblem p_sub = GOBOT_QP_PROBLEM_INIT;
        p_sub.n = 1U;
        p_sub.m_ineq = 1U;
        p_sub.h_row_major = h1.data();
        p_sub.h_len = 1U;
        p_sub.g = g1.data();
        p_sub.g_len = 1U;
        p_sub.a_ineq_row_major = a_sub.data();
        p_sub.a_ineq_len = 1U;
        p_sub.u_ineq = u0.data();
        p_sub.u_ineq_len = 1U;
        QpDualView d1 = GOBOT_QP_DUAL_VIEW_INIT;
        d1.dual_ineq = z1.data();
        d1.dual_ineq_len = 1U;
        d1.dual_lb = z1.data();
        d1.dual_lb_len = 1U;
        d1.dual_ub = z1.data();
        d1.dual_ub_len = 1U;
        CHECK(QpEvaluateKkt(p_sub, x04, d1, kkt) == GOBOT_STATUS_OK, "eval subnormal row");
        CHECK(std::abs(kkt.primal_ineq_violation - 0.4) < 1e-12,
              "subnormal row pre-normalization prevented underflow");
        CHECK(QpKktSatisfiesOptimal(kkt, p_sub, x04, settings, ok) == GOBOT_STATUS_OK && !ok,
              "violated subnormal row must fail KKT");
    }

    /* Exact Shewchuk Farkas checks: 2^-46 and 2^-52 (1 ULP) unbounded perturbations
     * MUST be rejected; bounded siblings on [-2, 2]^2 MUST be accepted. */
    const std::array<double, 4> h2 = {1.0, 0.0, 0.0, 1.0};
    const std::array<double, 2> g2 = {0.0, 0.0};
    const std::array<double, 2> b_pert = {0.0, 1.0};
    const std::array<double, 2> lb2 = {-2.0, -2.0};
    const std::array<double, 2> ub2 = {2.0, 2.0};
    const std::array<double, 2> y_ray = {1.0, -1.0};

    for (const double eps : {std::ldexp(1.0, -46), std::ldexp(1.0, -52)}) {
        const std::array<double, 4> a_pert = {1.0, 1.0, 1.0, 1.0 + eps};
        QpProblem p_unb = GOBOT_QP_PROBLEM_INIT;
        p_unb.n = 2U;
        p_unb.m_eq = 2U;
        p_unb.h_row_major = h2.data();
        p_unb.h_len = 4U;
        p_unb.g = g2.data();
        p_unb.g_len = 2U;
        p_unb.a_eq_row_major = a_pert.data();
        p_unb.a_eq_len = 4U;
        p_unb.b_eq = b_pert.data();
        p_unb.b_eq_len = 2U;

        QpDualView d_ray = GOBOT_QP_DUAL_VIEW_INIT;
        d_ray.dual_eq = y_ray.data();
        d_ray.dual_eq_len = 2U;
        d_ray.dual_lb = d_zero.data();
        d_ray.dual_lb_len = 2U;
        d_ray.dual_ub = d_zero.data();
        d_ray.dual_ub_len = 2U;

        bool cert = true;
        CHECK(QpVerifyFarkas(p_unb, d_ray, cert) == GOBOT_STATUS_OK && !cert,
              "unbounded 2^-46 / 2^-52 feasible perturbation must reject Farkas");

        QpProblem p_bnd = p_unb;
        p_bnd.lb = lb2.data();
        p_bnd.lb_len = 2U;
        p_bnd.ub = ub2.data();
        p_bnd.ub_len = 2U;
        CHECK(QpVerifyFarkas(p_bnd, d_ray, cert) == GOBOT_STATUS_OK && cert,
              "bounded [-2,2]^2 sibling must certify Farkas");
    }

    /* Floating-point absorption attack: 1e16 + 1.0 - 1e16 == 0 in naive f64,
     * but exact Shewchuk sees r0 = +1.0 != 0 along unbounded x0 and rejects. */
    const std::array<double, 3> a_abs = {1e16, 1.0, -1e16};
    const std::array<double, 3> b_abs = {0.0, -1.0, 0.0};
    const std::array<double, 3> y_abs = {1.0, 1.0, 1.0};
    QpProblem p_abs = GOBOT_QP_PROBLEM_INIT;
    p_abs.n = 1U;
    p_abs.m_eq = 3U;
    p_abs.h_row_major = h1.data();
    p_abs.h_len = 1U;
    p_abs.g = z1.data();
    p_abs.g_len = 1U;
    p_abs.a_eq_row_major = a_abs.data();
    p_abs.a_eq_len = 3U;
    p_abs.b_eq = b_abs.data();
    p_abs.b_eq_len = 3U;
    QpDualView d_abs = GOBOT_QP_DUAL_VIEW_INIT;
    d_abs.dual_eq = y_abs.data();
    d_abs.dual_eq_len = 3U;
    d_abs.dual_lb = z1.data();
    d_abs.dual_lb_len = 1U;
    d_abs.dual_ub = z1.data();
    d_abs.dual_ub_len = 1U;
    bool cert = true;
    CHECK(QpVerifyFarkas(p_abs, d_abs, cert) == GOBOT_STATUS_OK && !cert,
          "1e16 + 1 - 1e16 absorption attack must be rejected by exact Shewchuk Farkas");
    return 0;
}

int TestSynthetic15Dof64IneqUncertifiedFarkasEdge() {
    using namespace gobot::control;

    /* Completely synthetic, anonymized 15-DOF / 2-eq / 64-inequality ill-conditioned
     * near-contradictory QP (zero real robot parameters):
     *   x0 + x1 = 0
     *   x0 + (1 + 2^-52) * x1 = 1   (unbounded x0, x1 -> exact feasible at (-2^52, +2^52))
     * plus 64 generic multi-DOF half-spaces on bounded x2..x14.
     * ProxQP's float infeasibility screen fires PRIMAL_INFEASIBLE, and strict
     * zero-tolerance Shewchuk Farkas rejects the non-canceling 1-ULP unbounded
     * residual -> fail-closed GOBOT_QP_STATUS_NUMERICAL_ERROR, followed by clean
     * recovery on a healthy 15-DOF QP. */
    constexpr std::size_t kN = 15U;
    constexpr std::size_t kEq = 2U;
    constexpr std::size_t kM = 64U;
    std::array<double, kN * kN> h{};
    std::array<double, kN> g{};
    for (std::size_t i = 0; i < kN; ++i) {
        h[i * kN + i] = 1.0 + 0.05 * static_cast<double>(i);
        g[i] = 0.25 * static_cast<double>(i) - 1.5;
    }

    const double eps = std::ldexp(1.0, -52);
    std::array<double, kEq * kN> a_eq{};
    std::array<double, kEq> b_eq = {0.0, 1.0};
    a_eq[0 * kN + 0] = 1.0;
    a_eq[0 * kN + 1] = 1.0;
    a_eq[1 * kN + 0] = 1.0;
    a_eq[1 * kN + 1] = 1.0 + eps;

    std::array<double, kM * kN> a_ineq{};
    std::array<double, kM> u_ineq{};
    for (std::size_t r = 0; r < kM; ++r) {
        const std::size_t c1 = 2U + (r % (kN - 2U));
        const std::size_t c2 = 2U + ((r * 3U + 1U) % (kN - 2U));
        const double sgn = (r % 2U == 0U) ? 1.0 : -1.0;
        a_ineq[r * kN + c1] = sgn * (0.6 + 0.01 * static_cast<double>(r));
        if (c2 != c1) {
            a_ineq[r * kN + c2] = -0.35 * sgn;
        }
        u_ineq[r] = 2.0 + 0.05 * static_cast<double>(r);
    }

    std::array<double, kN> lb{};
    std::array<double, kN> ub{};
    lb.fill(-1.0);
    ub.fill(1.0);
    lb[0] = -std::numeric_limits<double>::infinity();
    ub[0] = std::numeric_limits<double>::infinity();
    lb[1] = -std::numeric_limits<double>::infinity();
    ub[1] = std::numeric_limits<double>::infinity();

    QpProblem edge_prob = GOBOT_QP_PROBLEM_INIT;
    edge_prob.n = static_cast<std::uint32_t>(kN);
    edge_prob.m_eq = static_cast<std::uint32_t>(kEq);
    edge_prob.m_ineq = static_cast<std::uint32_t>(kM);
    edge_prob.h_row_major = h.data();
    edge_prob.h_len = h.size();
    edge_prob.g = g.data();
    edge_prob.g_len = g.size();
    edge_prob.a_eq_row_major = a_eq.data();
    edge_prob.a_eq_len = a_eq.size();
    edge_prob.b_eq = b_eq.data();
    edge_prob.b_eq_len = b_eq.size();
    edge_prob.a_ineq_row_major = a_ineq.data();
    edge_prob.a_ineq_len = a_ineq.size();
    edge_prob.u_ineq = u_ineq.data();
    edge_prob.u_ineq_len = u_ineq.size();
    edge_prob.lb = lb.data();
    edge_prob.lb_len = lb.size();
    edge_prob.ub = ub.data();
    edge_prob.ub_len = ub.size();

    ProxQpSolver solver;
    CHECK(ProxQpSolver::Create(kN, 6U, 96U, true, solver) == GOBOT_STATUS_OK,
          "create 15-DOF solver");
    const QpSettings settings = DefaultQpSettings();
    QpSolution sol = GOBOT_QP_SOLUTION_INIT;

    /* Warm-start the 15-DOF solver with an OPTIMAL solve first so internal
     * `qp.results` holds non-zero primal/duals before the uncertified Farkas edge. */
    QpProblem warmup_prob = edge_prob;
    warmup_prob.m_eq = 0U;
    warmup_prob.a_eq_row_major = nullptr;
    warmup_prob.a_eq_len = 0U;
    warmup_prob.b_eq = nullptr;
    warmup_prob.b_eq_len = 0U;
    std::array<double, kN> lb_warm{};
    std::array<double, kN> ub_warm{};
    lb_warm.fill(-1.0);
    ub_warm.fill(1.0);
    warmup_prob.lb = lb_warm.data();
    warmup_prob.ub = ub_warm.data();
    CHECK(solver.Solve(warmup_prob, settings, sol) == GOBOT_STATUS_OK &&
              sol.qp_status == GOBOT_QP_STATUS_OPTIMAL,
          "15-DOF warmup OPTIMAL before uncertified Farkas edge");

    CHECK(solver.Solve(edge_prob, settings, sol) == GOBOT_STATUS_OK, "solve synthetic 15x64 edge");
    CHECK(sol.qp_status != GOBOT_QP_STATUS_INFEASIBLE,
          "strict Shewchuk must never falsely certify feasible 2^-52 15x64 edge as INFEASIBLE");
    CHECK(sol.qp_status == GOBOT_QP_STATUS_NUMERICAL_ERROR,
          "synthetic 15x64 edge must fail closed as NUMERICAL_ERROR");
    CHECK(sol.raw_backend_status == GOBOT_QP_BACKEND_PRIMAL_INFEASIBLE,
          "synthetic 15x64 edge reproduces ProxQP PRIMAL_INFEASIBLE downgraded by Shewchuk");
    for (std::size_t i = 0; i < kN; ++i) {
        CHECK(sol.x[i] == 0.0 && sol.dual_lb[i] == 0.0 && sol.dual_ub[i] == 0.0,
              "uncertified Farkas NUMERICAL_ERROR must zero primal and box duals");
    }
    for (std::size_t i = 0; i < kEq; ++i) {
        CHECK(sol.dual_eq[i] == 0.0, "uncertified Farkas NUMERICAL_ERROR must zero dual_eq");
    }
    for (std::size_t i = 0; i < kM; ++i) {
        CHECK(sol.dual_ineq[i] == 0.0, "uncertified Farkas NUMERICAL_ERROR must zero dual_ineq");
    }

    /* Bounding x0, x1 to [-1, 1] makes the exact same system provably infeasible
     * (requires x1 = 2^52 > 1) -> certified INFEASIBLE! */
    lb[0] = -1.0;
    ub[0] = 1.0;
    lb[1] = -1.0;
    ub[1] = 1.0;
    CHECK(solver.Solve(edge_prob, settings, sol) == GOBOT_STATUS_OK, "bounded 15x64 solve");
    CHECK(sol.qp_status == GOBOT_QP_STATUS_INFEASIBLE,
          "bounded 15x64 sibling must be certified INFEASIBLE");
    for (std::size_t i = 0; i < kN; ++i) {
        CHECK(sol.x[i] == 0.0, "certified INFEASIBLE must zero primal x");
    }
    {
        QpDualView dv = GOBOT_QP_DUAL_VIEW_INIT;
        dv.dual_eq = sol.dual_eq;
        dv.dual_eq_len = kEq;
        dv.dual_ineq = sol.dual_ineq;
        dv.dual_ineq_len = kM;
        dv.dual_lb = sol.dual_lb;
        dv.dual_lb_len = kN;
        dv.dual_ub = sol.dual_ub;
        dv.dual_ub_len = kN;
        bool cert = false;
        CHECK(QpVerifyFarkas(edge_prob, dv, cert) == GOBOT_STATUS_OK && cert,
              "certified INFEASIBLE must retain verifiable Farkas duals");
    }

    /* Subsequent healthy 15-DOF solve must recover cleanly with OPTIMAL. */
    edge_prob.m_eq = 0U;
    edge_prob.a_eq_row_major = nullptr;
    edge_prob.a_eq_len = 0U;
    edge_prob.b_eq = nullptr;
    edge_prob.b_eq_len = 0U;
    CHECK(solver.Solve(edge_prob, settings, sol) == GOBOT_STATUS_OK, "recovery 15x64 solve");
    CHECK(sol.qp_status == GOBOT_QP_STATUS_OPTIMAL, "recovery 15x64 must be OPTIMAL");
    return 0;
}

int TestWarmStartFailureOutputHygiene() {
    using namespace gobot::control;

    /* 1) Direct consecutive Optimal -> MaxIter(0) -> Optimal on warm-started 1D QP.
     *    Call 1: min 0.5*x^2 - 2*x, s.t. x <= 1 -> OPTIMAL (x = 1, dual_ineq = 1).
     *    Call 2: min 0.5*x^2 + 3*x, s.t. x <= 1, max_iter = 0 -> MAX_ITER; MUST zero
     *            both primal x AND dual_ineq (never leak Call 1 warm-start iterate!).
     *    Call 3: min 0.5*x^2 + 3*x, s.t. x <= 1, max_iter = 100 -> OPTIMAL (x = -3, dual = 0). */
    const std::array<double, 1> h = {1.0};
    const std::array<double, 1> g1 = {-2.0};
    const std::array<double, 1> g2 = {3.0};
    const std::array<double, 1> a_in = {1.0};
    const std::array<double, 1> u_in = {1.0};

    QpProblem p1 = GOBOT_QP_PROBLEM_INIT;
    p1.n = 1U;
    p1.m_ineq = 1U;
    p1.h_row_major = h.data();
    p1.h_len = 1U;
    p1.g = g1.data();
    p1.g_len = 1U;
    p1.a_ineq_row_major = a_in.data();
    p1.a_ineq_len = 1U;
    p1.u_ineq = u_in.data();
    p1.u_ineq_len = 1U;

    QpProblem p2 = p1;
    p2.g = g2.data();

    ProxQpSolver solver;
    CHECK(ProxQpSolver::Create(1U, 0U, 2U, true, solver) == GOBOT_STATUS_OK, "create 1D solver");
    const QpSettings s_normal = DefaultQpSettings();
    QpSettings s_zero_iter = s_normal;
    s_zero_iter.max_iter = 0U;

    QpSolution sol = GOBOT_QP_SOLUTION_INIT;
    CHECK(solver.Solve(p1, s_normal, sol) == GOBOT_STATUS_OK, "1D call 1 ABI OK");
    CHECK(sol.qp_status == GOBOT_QP_STATUS_OPTIMAL, "1D call 1 OPTIMAL");
    CHECK(std::abs(sol.x[0] - 1.0) < 1e-7 && std::abs(sol.dual_ineq[0] - 1.0) < 1e-6,
          "1D call 1 reaches active optimum x=1, dual=1");

    CHECK(solver.Solve(p2, s_zero_iter, sol) == GOBOT_STATUS_OK, "1D call 2 ABI OK");
    CHECK(sol.qp_status == GOBOT_QP_STATUS_MAX_ITER, "1D call 2 MAX_ITER");
    CHECK(sol.raw_backend_status == GOBOT_QP_BACKEND_MAX_ITER_REACHED,
          "1D call 2 preserves backend status diagnostic");
    CHECK(sol.x[0] == 0.0 && sol.dual_ineq[0] == 0.0 && sol.dual_lb[0] == 0.0 &&
              sol.dual_ub[0] == 0.0,
          "warm-start MAX_ITER(0) must zero primal and dual outputs (no Call 1 leak)");

    CHECK(solver.Solve(p2, s_normal, sol) == GOBOT_STATUS_OK, "1D call 3 ABI OK");
    CHECK(sol.qp_status == GOBOT_QP_STATUS_OPTIMAL, "1D call 3 OPTIMAL");
    CHECK(std::abs(sol.x[0] - (-3.0)) < 1e-7 && std::abs(sol.dual_ineq[0]) < 1e-6,
          "1D call 3 recovers cold-started optimum x=-3");

    /* 2) Direct consecutive Optimal -> KKT-rejected NumericalError -> Optimal on warm start:
     *    tighten tolerances to 0.0 while keeping eps_abs coarse so ProxQP reports SOLVED
     *    but our independent KKT certifier rejects it -> NUMERICAL_ERROR with zeroed x/duals. */
    CHECK(solver.Solve(p1, s_normal, sol) == GOBOT_STATUS_OK &&
              sol.qp_status == GOBOT_QP_STATUS_OPTIMAL,
          "re-warm solver to x=1");
    QpSettings s_impossible_kkt = s_normal;
    s_impossible_kkt.eps_abs = 1e-1;
    s_impossible_kkt.dual_tol = 1e-15;
    s_impossible_kkt.ineq_tol = 1e-15;
    CHECK(solver.Solve(p2, s_impossible_kkt, sol) == GOBOT_STATUS_OK,
          "KKT-rejected solve ABI OK");
    CHECK(sol.qp_status == GOBOT_QP_STATUS_NUMERICAL_ERROR,
          "coarse ProxQP solution failing strict KKT must return NUMERICAL_ERROR");
    CHECK(sol.x[0] == 0.0 && sol.dual_ineq[0] == 0.0 && sol.dual_lb[0] == 0.0 &&
              sol.dual_ub[0] == 0.0,
          "KKT-rejected NUMERICAL_ERROR must zero primal and dual outputs");
    CHECK(std::isfinite(sol.kkt.dual_stationarity_residual),
          "KKT-rejected NUMERICAL_ERROR preserves diagnostic KKT metrics");

    CHECK(solver.Solve(p2, s_normal, sol) == GOBOT_STATUS_OK &&
              sol.qp_status == GOBOT_QP_STATUS_OPTIMAL && std::abs(sol.x[0] - (-3.0)) < 1e-7,
          "recovery after KKT-rejected NUMERICAL_ERROR succeeds");

    /* 3) Direct consecutive Optimal -> certified Infeasible -> Optimal on warm start:
     *    primal x MUST be zeroed while certified Farkas duals remain verifiable. */
    CHECK(solver.Solve(p1, s_normal, sol) == GOBOT_STATUS_OK &&
              sol.qp_status == GOBOT_QP_STATUS_OPTIMAL,
          "re-warm solver before Infeasible");
    const std::array<double, 2> a_contra = {1.0, -1.0};
    const std::array<double, 2> u_contra = {-1.0, -1.0};
    const std::array<double, 1> lb_box = {-10.0};
    const std::array<double, 1> ub_box = {10.0};
    QpProblem p_infeas = p1;
    p_infeas.m_ineq = 2U;
    p_infeas.a_ineq_row_major = a_contra.data();
    p_infeas.a_ineq_len = 2U;
    p_infeas.u_ineq = u_contra.data();
    p_infeas.u_ineq_len = 2U;
    p_infeas.lb = lb_box.data();
    p_infeas.lb_len = 1U;
    p_infeas.ub = ub_box.data();
    p_infeas.ub_len = 1U;
    CHECK(solver.Solve(p_infeas, s_normal, sol) == GOBOT_STATUS_OK &&
              sol.qp_status == GOBOT_QP_STATUS_INFEASIBLE,
          "contradictory 1D QP -> certified INFEASIBLE");
    CHECK(sol.x[0] == 0.0, "warm-start INFEASIBLE must zero primal x");
    {
        QpDualView dv = GOBOT_QP_DUAL_VIEW_INIT;
        dv.dual_ineq = sol.dual_ineq;
        dv.dual_ineq_len = 2U;
        dv.dual_lb = sol.dual_lb;
        dv.dual_lb_len = 1U;
        dv.dual_ub = sol.dual_ub;
        dv.dual_ub_len = 1U;
        bool cert = false;
        CHECK(QpVerifyFarkas(p_infeas, dv, cert) == GOBOT_STATUS_OK && cert,
              "warm-start INFEASIBLE preserves certified Farkas duals");
    }
    CHECK(solver.Solve(p2, s_normal, sol) == GOBOT_STATUS_OK &&
              sol.qp_status == GOBOT_QP_STATUS_OPTIMAL && std::abs(sol.x[0] - (-3.0)) < 1e-7,
          "recovery after warm-start INFEASIBLE succeeds");
    return 0;
}

int TestCrossThreadOwnershipAndFpEnvGuard() {
    using namespace gobot::control;

    ProxQpSolver solver;
    CHECK(ProxQpSolver::Create(2U, 0U, 1U, true, solver) == GOBOT_STATUS_OK,
          "host creates solver");

    int worker_rc = 1;
    std::thread worker([s = std::move(solver), &worker_rc]() mutable {
        const std::array<double, 4> h = {2.0, 0.0, 0.0, 2.0};
        const std::array<double, 2> g = {-2.0, -4.0};
        const std::array<double, 2> a_in = {1.0, 1.0};
        const std::array<double, 1> u_in = {2.0};
        QpProblem prob = GOBOT_QP_PROBLEM_INIT;
        prob.n = 2U;
        prob.m_ineq = 1U;
        prob.h_row_major = h.data();
        prob.h_len = 4U;
        prob.g = g.data();
        prob.g_len = 2U;
        prob.a_ineq_row_major = a_in.data();
        prob.a_ineq_len = 2U;
        prob.u_ineq = u_in.data();
        prob.u_ineq_len = 1U;
        const QpSettings settings = DefaultQpSettings();
        QpSolution sol = GOBOT_QP_SOLUTION_INIT;

        if (s.Solve(prob, settings, sol) != GOBOT_STATUS_OK ||
            sol.qp_status != GOBOT_QP_STATUS_OPTIMAL) {
            worker_rc = 10;
            return;
        }
        const double saved_x0 = sol.x[0];

        /* Corrupt rounding mode on worker thread: every QP entry point must fail closed. */
        const int orig_round = std::fegetround();
        if (std::fesetround(FE_UPWARD) != 0) {
            worker_rc = 11;
            return;
        }
        bool ok = true;
        if (s.Solve(prob, settings, sol) != GOBOT_STATUS_FP_ENV_ERROR || sol.x[0] != saved_x0) {
            ok = false;
        }
        bool valid_flag = false;
        QpStatus rej = GOBOT_QP_STATUS_OPTIMAL;
        if (QpValidate(prob, settings, valid_flag, rej) != GOBOT_STATUS_FP_ENV_ERROR) {
            ok = false;
        }
        const std::array<double, 1> z1 = {0.0};
        const std::array<double, 2> z2 = {0.0, 0.0};
        QpDualView dv = GOBOT_QP_DUAL_VIEW_INIT;
        dv.dual_ineq = z1.data();
        dv.dual_ineq_len = 1U;
        dv.dual_lb = z2.data();
        dv.dual_lb_len = 2U;
        dv.dual_ub = z2.data();
        dv.dual_ub_len = 2U;
        QpKktMetrics kkt{};
        const std::array<double, 2> x_vec = {sol.x[0], sol.x[1]};
        if (QpEvaluateKkt(prob, x_vec, dv, kkt) != GOBOT_STATUS_FP_ENV_ERROR) {
            ok = false;
        }
        bool cert = false;
        if (QpVerifyFarkas(prob, dv, cert) != GOBOT_STATUS_FP_ENV_ERROR) {
            ok = false;
        }
        ProxQpSolver rejected_solver;
        if (ProxQpSolver::Create(2U, 0U, 1U, true, rejected_solver) != GOBOT_STATUS_FP_ENV_ERROR) {
            ok = false;
        }
        (void)std::fesetround(orig_round);

#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
        /* Also corrupt FTZ and DAZ bits on x86_64 MXCSR. */
        const std::uint32_t orig_mxcsr = GetMxcsr();
        for (const std::uint32_t bad_bit : {1U << 15, 1U << 6}) {
            SetMxcsr(orig_mxcsr | bad_bit);
            if (s.Solve(prob, settings, sol) != GOBOT_STATUS_FP_ENV_ERROR ||
                sol.x[0] != saved_x0 ||
                QpVerifyFarkas(prob, dv, cert) != GOBOT_STATUS_FP_ENV_ERROR) {
                ok = false;
            }
            SetMxcsr(orig_mxcsr);
        }
#endif

        /* Restored worker thread must solve cleanly again. */
        if (s.Solve(prob, settings, sol) != GOBOT_STATUS_OK ||
            sol.qp_status != GOBOT_QP_STATUS_OPTIMAL) {
            ok = false;
        }
        worker_rc = ok ? 0 : 12;
    });
    worker.join();
    CHECK(worker_rc == 0, "cross-thread solver ownership & FP-env guard failed");
    return 0;
}

}  // namespace

int main() {
    if (TestRectangularRowMajorLayout() != 0) return 1;
    if (TestZeroRowUnboundedAndFailureHygiene() != 0) return 2;
    if (TestKktAndExactShewchukFarkas() != 0) return 3;
    if (TestSynthetic15Dof64IneqUncertifiedFarkasEdge() != 0) return 4;
    if (TestWarmStartFailureOutputHygiene() != 0) return 5;
    if (TestCrossThreadOwnershipAndFpEnvGuard() != 0) return 6;
    std::printf("ControlSdk.QpAndCertifier PASS\n");
    return 0;
}
