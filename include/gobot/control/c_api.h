/*
 * Gobot standalone control SDK pure-C ABI (v1.1 — M1.2 + M1.3).
 *
 * Guarantees:
 * - Strictly IEEE-754 double (`f64`) precision for all numerical arguments.
 * - Fixed-width `int32_t` status codes and zero-padding `struct_size`-versioned
 *   POD descriptors for ABI forward/backward compatibility.
 * - Caller-owned pre-allocated workspaces (SPD) and pre-allocated opaque solver
 *   handles (dense ProxQP) with zero hot-loop heap allocations and zero hidden
 *   solver threads or global solver singletons.
 * - Explicit matrix storage layout: SPD kernels use column-major storage; dense
 *   QP descriptors use row-major storage (`h_row_major`, `a_eq_row_major`,
 *   `a_ineq_row_major`) matching robotics WBC conventions without transposition.
 * - Zero C++ exceptions crossing the C ABI boundary.
 * - Zero Eigen or ProxSuite headers exposed publicly.
 *
 * Copyright (c) 2021-2026, RobSimulatorGroup.
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef GOBOT_CONTROL_C_API_H
#define GOBOT_CONTROL_C_API_H

#include <stddef.h>
#include <stdint.h>

#include "gobot/control/export.h"

#ifdef __cplusplus
extern "C" {
#endif

#define GOBOT_CONTROL_ABI_MAJOR 1U
#define GOBOT_CONTROL_ABI_MINOR 1U
#define GOBOT_CONTROL_ABI_VERSION GOBOT_CONTROL_ABI_MAJOR

/* Hard upper bound for the M1.2 caller-owned dense SPD smoke workspace. */
#define GOBOT_CONTROL_MAX_SPD_DIM 64U

/* Hard upper bounds for M1.3 dense robotics QP problems (zero hot-loop allocs). */
#define GOBOT_QP_MAX_VARS 24U
#define GOBOT_QP_MAX_EQ   12U
#define GOBOT_QP_MAX_INEQ 96U

/* Build-feature bitmask returned by `gobot_build_features_mask()`. */
#define GOBOT_FEATURE_CONTROL_F64 (1ULL << 0)
#define GOBOT_FEATURE_MUJOCO      (1ULL << 1)
#define GOBOT_FEATURE_RENDERING   (1ULL << 2)
#define GOBOT_FEATURE_PYTHON      (1ULL << 3)
#define GOBOT_FEATURE_CUDA        (1ULL << 4)
#define GOBOT_FEATURE_EDITOR      (1ULL << 5)
#define GOBOT_FEATURE_ALLOC_CHECK (1ULL << 6)
#define GOBOT_FEATURE_SHARED_LIB  (1ULL << 7)

/* Fixed-width status code type for unambiguous C/C++/Rust FFI layout. */
typedef int32_t gobot_status_t;

enum {
    GOBOT_STATUS_OK = 0,
    GOBOT_STATUS_INVALID_ARGUMENT = 1,
    GOBOT_STATUS_NON_FINITE = 2,
    GOBOT_STATUS_NUMERICAL_ERROR = 3,
    GOBOT_STATUS_UNSUPPORTED = 4,
    GOBOT_STATUS_ABI_MISMATCH = 5,
    GOBOT_STATUS_FEATURE_MISMATCH = 6,
    GOBOT_STATUS_BUFFER_TOO_SMALL = 7,
    GOBOT_STATUS_MISALIGNED_BUFFER = 8,
    GOBOT_STATUS_CAPACITY_EXCEEDED = 9,
    GOBOT_STATUS_DIMENSION_MISMATCH = 10,
    GOBOT_STATUS_INTERNAL_ERROR = 11,
    GOBOT_STATUS_FP_ENV_ERROR = 12
};

/* Certified mathematical QP solve outcome (distinct from C ABI `gobot_status_t`).
 * Downstream controllers MUST treat every non-OPTIMAL outcome as a hold/stop
 * condition and must never relax hard constraints. */
typedef int32_t gobot_qp_status_t;

enum {
    GOBOT_QP_STATUS_OPTIMAL = 0,
    GOBOT_QP_STATUS_INFEASIBLE = 1,
    GOBOT_QP_STATUS_MAX_ITER = 2,
    GOBOT_QP_STATUS_NUMERICAL_ERROR = 3
};

/* Raw ProxQP backend termination status recorded for diagnostics. */
typedef int32_t gobot_qp_backend_status_t;

enum {
    GOBOT_QP_BACKEND_UNKNOWN = -1,
    GOBOT_QP_BACKEND_SOLVED = 0,
    GOBOT_QP_BACKEND_MAX_ITER_REACHED = 1,
    GOBOT_QP_BACKEND_PRIMAL_INFEASIBLE = 2,
    GOBOT_QP_BACKEND_SOLVED_CLOSEST_PRIMAL_FEASIBLE = 3,
    GOBOT_QP_BACKEND_DUAL_INFEASIBLE = 4,
    GOBOT_QP_BACKEND_NOT_RUN = 5
};

/* Zero-padding sized build-info descriptor (48 bytes). */
typedef struct gobot_build_info_t {
    uint32_t struct_size;
    uint32_t abi_major;
    uint32_t abi_minor;
    uint32_t version_major;
    uint32_t version_minor;
    uint32_t version_patch;
    uint32_t eigen_world_version;
    uint32_t eigen_major_version;
    uint32_t eigen_minor_version;
    uint32_t reserved0;
    uint64_t features_mask;
} gobot_build_info_t;

#define GOBOT_BUILD_INFO_INIT                                               \
    {                                                                       \
        (uint32_t)sizeof(gobot_build_info_t), 0U, 0U, 0U, 0U, 0U, 0U, 0U,   \
            0U, 0U, 0ULL                                                    \
    }

/* Zero-padding sized handshake requirements descriptor (32 bytes). */
typedef struct gobot_handshake_requirements_t {
    uint32_t struct_size;
    uint32_t expected_abi_major;
    uint32_t min_abi_minor;
    uint32_t reserved0;
    uint64_t required_features;
    uint64_t forbidden_features;
} gobot_handshake_requirements_t;

#define GOBOT_HANDSHAKE_REQUIREMENTS_INIT                                   \
    {                                                                       \
        (uint32_t)sizeof(gobot_handshake_requirements_t),                   \
            GOBOT_CONTROL_ABI_MAJOR, GOBOT_CONTROL_ABI_MINOR, 0U,           \
            GOBOT_FEATURE_CONTROL_F64,                                      \
            (GOBOT_FEATURE_MUJOCO | GOBOT_FEATURE_RENDERING |               \
             GOBOT_FEATURE_PYTHON | GOBOT_FEATURE_CUDA |                    \
             GOBOT_FEATURE_EDITOR)                                          \
    }

/* Caller-owned workspace allocation requirements (24 bytes). */
typedef struct gobot_workspace_layout_t {
    uint32_t struct_size;
    uint32_t reserved0;
    uint64_t size_bytes;
    uint64_t align_bytes;
} gobot_workspace_layout_t;

#define GOBOT_WORKSPACE_LAYOUT_INIT \
    { (uint32_t)sizeof(gobot_workspace_layout_t), 0U, 0ULL, 0ULL }

/* Non-owning view over caller-owned aligned workspace memory (24 bytes on 64-bit). */
typedef struct gobot_workspace_t {
    uint32_t struct_size;
    uint32_t reserved0;
    void* data;
    uint64_t size_bytes;
} gobot_workspace_t;

#define GOBOT_WORKSPACE_INIT \
    { (uint32_t)sizeof(gobot_workspace_t), 0U, NULL, 0ULL }

/* Column-major dense SPD linear system descriptor A * x = b (56 bytes on 64-bit). */
typedef struct gobot_spd_solve_desc_t {
    uint32_t struct_size;
    uint32_t dim;
    const double* a_col_major;
    uint64_t a_len;
    const double* b;
    uint64_t b_len;
    double* x_out;
    uint64_t x_len;
} gobot_spd_solve_desc_t;

#define GOBOT_SPD_SOLVE_DESC_INIT \
    { (uint32_t)sizeof(gobot_spd_solve_desc_t), 0U, NULL, 0ULL, NULL, 0ULL, NULL, 0ULL }

/* Optional diagnostics returned by `gobot_spd_solve` (24 bytes). */
typedef struct gobot_spd_solve_metrics_t {
    uint32_t struct_size;
    uint32_t reserved0;
    double min_pivot;
    double max_abs_residual;
} gobot_spd_solve_metrics_t;

#define GOBOT_SPD_SOLVE_METRICS_INIT \
    { (uint32_t)sizeof(gobot_spd_solve_metrics_t), 0U, 0.0, 0.0 }

/* Dense QP solver configuration and independent unscaled KKT tolerances (72 bytes).
 * `check_duality_gap` must be 0 (disabled) or 1 (enabled); `reserved0` must be 0. */
typedef struct gobot_qp_settings_t {
    uint32_t struct_size;
    uint32_t max_iter;
    uint32_t check_duality_gap;
    uint32_t reserved0;
    double eps_abs;
    double eps_rel;
    double eq_tol;
    double ineq_tol;
    double dual_tol;
    double sym_tol;
    double spd_tol;
} gobot_qp_settings_t;

#define GOBOT_QP_SETTINGS_INIT                                               \
    {                                                                        \
        (uint32_t)sizeof(gobot_qp_settings_t), 100U, 1U, 0U,                 \
            1e-9, 0.0, 1e-6, 1e-6, 1e-5, 1e-10, 1e-14                        \
    }

/* Row-major dense quadratic program descriptor (144 bytes on 64-bit):
 *
 *   min_x  0.5 * x^T H x + g^T x
 *   s.t.   A_eq   x =  b_eq
 *          A_ineq x <= u_ineq
 *          lb <= x <= ub
 *
 * Buffer & unboundedness contract:
 * - `1 <= n <= GOBOT_QP_MAX_VARS`, `m_eq <= GOBOT_QP_MAX_EQ`, `m_ineq <= GOBOT_QP_MAX_INEQ`.
 * - `h_row_major` (non-NULL, `h_len == n * n`) and `g` (non-NULL, `g_len == n`).
 * - When `m_eq == 0`: `a_eq_len == 0` and `b_eq_len == 0`; pointers may be NULL or non-NULL
 *   and are never dereferenced. When `m_eq > 0`: pointers must be non-NULL with
 *   `a_eq_len == m_eq * n` and `b_eq_len == m_eq`.
 * - When `m_ineq == 0`: `a_ineq_len == 0` and `u_ineq_len == 0`; pointers may be NULL or
 *   non-NULL and are never dereferenced. When `m_ineq > 0`: pointers must be non-NULL with
 *   `a_ineq_len == m_ineq * n` and `u_ineq_len == m_ineq`.
 * - Box lower bounds `lb`: `lb == NULL` with `lb_len == 0` means unbounded below for all
 *   coordinates. `lb != NULL` requires `lb_len == n`; individual entries may be `-INFINITY`
 *   (unbounded below), whereas `NaN` or `+INFINITY` are rejected as `NUMERICAL_ERROR`.
 * - Box upper bounds `ub`: `ub == NULL` with `ub_len == 0` means unbounded above for all
 *   coordinates. `ub != NULL` requires `ub_len == n`; individual entries may be `+INFINITY`
 *   (unbounded above), whereas `NaN` or `-INFINITY` are rejected as `NUMERICAL_ERROR`. */
typedef struct gobot_qp_problem_t {
    uint32_t struct_size;
    uint32_t n;
    uint32_t m_eq;
    uint32_t m_ineq;
    const double* h_row_major;
    uint64_t h_len;
    const double* g;
    uint64_t g_len;
    const double* a_eq_row_major;
    uint64_t a_eq_len;
    const double* b_eq;
    uint64_t b_eq_len;
    const double* a_ineq_row_major;
    uint64_t a_ineq_len;
    const double* u_ineq;
    uint64_t u_ineq_len;
    const double* lb;
    uint64_t lb_len;
    const double* ub;
    uint64_t ub_len;
} gobot_qp_problem_t;

#define GOBOT_QP_PROBLEM_INIT                                                \
    {                                                                        \
        (uint32_t)sizeof(gobot_qp_problem_t), 0U, 0U, 0U,                    \
            NULL, 0ULL, NULL, 0ULL, NULL, 0ULL, NULL, 0ULL,                  \
            NULL, 0ULL, NULL, 0ULL, NULL, 0ULL, NULL, 0ULL                   \
    }

/* Non-owning view of unscaled QP dual multipliers for KKT / Farkas checks (72 bytes on 64-bit).
 * `dual_eq` (len == m_eq; pointer ignored when m_eq == 0),
 * `dual_ineq` (len == m_ineq; pointer ignored when m_ineq == 0),
 * `dual_lb` (non-NULL, len == n), `dual_ub` (non-NULL, len == n). */
typedef struct gobot_qp_dual_view_t {
    uint32_t struct_size;
    uint32_t reserved0;
    const double* dual_eq;
    uint64_t dual_eq_len;
    const double* dual_ineq;
    uint64_t dual_ineq_len;
    const double* dual_lb;
    uint64_t dual_lb_len;
    const double* dual_ub;
    uint64_t dual_ub_len;
} gobot_qp_dual_view_t;

#define GOBOT_QP_DUAL_VIEW_INIT                                              \
    {                                                                        \
        (uint32_t)sizeof(gobot_qp_dual_view_t), 0U,                          \
            NULL, 0ULL, NULL, 0ULL, NULL, 0ULL, NULL, 0ULL                   \
    }

/* Independently evaluated unscaled KKT residual metrics (56 bytes). */
typedef struct gobot_qp_kkt_metrics_t {
    uint32_t struct_size;
    uint32_t reserved0;
    double primal_eq_residual;
    double primal_ineq_violation;
    double dual_stationarity_residual;
    double dual_sign_violation;
    double complementarity_residual;
    double objective_value;
} gobot_qp_kkt_metrics_t;

#define GOBOT_QP_KKT_METRICS_INIT                                            \
    {                                                                        \
        (uint32_t)sizeof(gobot_qp_kkt_metrics_t), 0U,                        \
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0                                     \
    }

/* Fixed-capacity primal-dual dense QP solution (1528 bytes, zero heap allocs). */
typedef struct gobot_qp_solution_t {
    uint32_t struct_size;
    gobot_qp_status_t qp_status;
    gobot_qp_backend_status_t raw_backend_status;
    uint32_t n;
    uint32_t m_eq;
    uint32_t m_ineq;
    uint64_t iterations;
    gobot_qp_kkt_metrics_t kkt;
    double x[GOBOT_QP_MAX_VARS];
    double dual_eq[GOBOT_QP_MAX_EQ];
    double dual_ineq[GOBOT_QP_MAX_INEQ];
    double dual_lb[GOBOT_QP_MAX_VARS];
    double dual_ub[GOBOT_QP_MAX_VARS];
} gobot_qp_solution_t;

#define GOBOT_QP_SOLUTION_INIT                                               \
    {                                                                        \
        (uint32_t)sizeof(gobot_qp_solution_t),                               \
            GOBOT_QP_STATUS_NUMERICAL_ERROR, GOBOT_QP_BACKEND_NOT_RUN,       \
            0U, 0U, 0U, 0ULL, GOBOT_QP_KKT_METRICS_INIT,                     \
            {0.0}, {0.0}, {0.0}, {0.0}, {0.0}                                \
    }

/* Opaque pre-allocated dense ProxQP solver handle.
 *
 * Thread ownership contract:
 * - Supports ownership transfer across threads (e.g., created on a 500 Hz host
 *   thread and moved to a 250 Hz worker thread).
 * - Must NOT be invoked concurrently on the same handle without external
 *   synchronization. Distinct handles share no mutable solver state. */
typedef struct gobot_qp_solver_t gobot_qp_solver_t;

/* Opt-in C++ / Eigen allocation counter snapshot (32 bytes). */
typedef struct gobot_alloc_counts_t {
    uint32_t struct_size;
    uint32_t reserved0;
    uint64_t cpp_new_count;
    uint64_t cpp_delete_count;
    uint64_t eigen_malloc_count;
} gobot_alloc_counts_t;

#define GOBOT_ALLOC_COUNTS_INIT \
    { (uint32_t)sizeof(gobot_alloc_counts_t), 0U, 0ULL, 0ULL, 0ULL }

/* Mandatory ABI & build-feature handshake entry points (ADR 0062 §2). */
GOBOT_CONTROL_API uint32_t gobot_abi_version(void);
GOBOT_CONTROL_API uint32_t gobot_abi_minor_version(void);
GOBOT_CONTROL_API uint64_t gobot_build_features_mask(void);
GOBOT_CONTROL_API const char* gobot_version_string(void);
GOBOT_CONTROL_API const char* gobot_status_string(gobot_status_t status);
GOBOT_CONTROL_API const char* gobot_qp_status_string(gobot_qp_status_t status);
GOBOT_CONTROL_API const char* gobot_qp_backend_status_string(gobot_qp_backend_status_t status);
GOBOT_CONTROL_API gobot_status_t gobot_get_build_info(gobot_build_info_t* out_info);
GOBOT_CONTROL_API gobot_status_t gobot_verify_handshake(
    const gobot_handshake_requirements_t* req,
    gobot_build_info_t* out_info);

/* Verifies that the calling thread's IEEE-754 f64 floating-point environment
 * enforces strict round-to-nearest-even (FE_TONEAREST), preserves subnormal
 * inputs and outputs (no FTZ/DAZ), disables implicit FMA contraction, and
 * preserves explicit std::fma(). Zero heap allocations. */
GOBOT_CONTROL_API gobot_status_t gobot_verify_fp_environment(void);

/* Minimal fixed-size f64 Eigen 3.4.0 smoke solver: solves SPD A * x = b
 * where `a_col_major` is a 3x3 column-major matrix (symmetric check enforced).
 * Verifies the calling thread's IEEE-754 FP control state (FE_TONEAREST,
 * no FTZ/DAZ) on every call before solving; returns GOBOT_STATUS_FP_ENV_ERROR
 * without modifying `x_out` if violated. */
GOBOT_CONTROL_API gobot_status_t gobot_control_solve_spd_3x3(
    const double a_col_major[9],
    const double b[3],
    double x_out[3]);

/* IEEE-754 rounding / explicit std::fma() discipline probe:
 * computes `*fma_out = fma(a, b, c)` and `*separated_out = (a * b) + c`
 * inside a `-ffp-contract=off` translation unit so callers can verify at
 * runtime that implicit FMA contraction is disabled while explicit FMA works. */
GOBOT_CONTROL_API gobot_status_t gobot_control_fma_probe(
    double a,
    double b,
    double c,
    double* fma_out,
    double* separated_out);

/* Caller-owned pre-allocated workspace smoke kernel (1 <= dim <= max_dim <= 64). */
GOBOT_CONTROL_API gobot_status_t gobot_spd_workspace_layout(
    uint32_t max_dim,
    gobot_workspace_layout_t* out_layout);

GOBOT_CONTROL_API gobot_status_t gobot_spd_workspace_init(
    uint32_t max_dim,
    gobot_workspace_t workspace);

GOBOT_CONTROL_API gobot_status_t gobot_spd_workspace_capacity(
    const gobot_workspace_t* workspace,
    uint32_t* out_max_dim);

GOBOT_CONTROL_API gobot_status_t gobot_spd_solve(
    gobot_workspace_t* workspace,
    const gobot_spd_solve_desc_t* desc,
    gobot_spd_solve_metrics_t* out_metrics);

/* Dense QP validation, independent unscaled KKT evaluation, and exact Shewchuk
 * expansion Farkas primal-infeasibility certification (v1.1 / M1.3).
 *
 * Every entry point validates the active calling thread's IEEE-754 FP control
 * state (`FE_TONEAREST`, zero FTZ/DAZ), performs zero heap allocations, and
 * leaves output structs untouched when returning any non-OK `gobot_status_t`. */
GOBOT_CONTROL_API gobot_status_t gobot_qp_validate(
    const gobot_qp_problem_t* problem,
    const gobot_qp_settings_t* settings,
    uint32_t* out_is_valid,
    gobot_qp_status_t* out_reject_status);

GOBOT_CONTROL_API gobot_status_t gobot_qp_evaluate_kkt(
    const gobot_qp_problem_t* problem,
    const double* x,
    uint64_t x_len,
    const gobot_qp_dual_view_t* duals,
    gobot_qp_kkt_metrics_t* out_kkt);

GOBOT_CONTROL_API gobot_status_t gobot_qp_kkt_satisfies_optimal(
    const gobot_qp_kkt_metrics_t* kkt,
    const gobot_qp_problem_t* problem,
    const double* x,
    uint64_t x_len,
    const gobot_qp_settings_t* settings,
    uint32_t* out_satisfies);

GOBOT_CONTROL_API gobot_status_t gobot_qp_verify_farkas(
    const gobot_qp_problem_t* problem,
    const gobot_qp_dual_view_t* duals,
    uint32_t* out_certified);

/* Pre-allocated dense ProxQP solver (v1.1 / M1.3).
 *
 * Lifecycle & failure contract:
 * 1. `gobot_qp_solver_create` pre-allocates all internal solver and staging
 *    buffers once for fixed variable dimension `cap_n` (`1..=24`) and maximum
 *    constraint capacities `cap_eq` (`0..=12`), `cap_ineq` (`0..=96`).
 *    `warm_start` must be 0 or 1.
 * 2. `gobot_qp_solver_solve` performs zero heap allocations. On ABI, pointer,
 *    dimension, capacity, or FP-environment errors, it returns a non-OK
 *    `gobot_status_t` without modifying `out_solution`.
 * 3. On valid ABI calls, `gobot_qp_solver_solve` initializes `out_solution`
 *    freshly before solving, runs independent validation + ProxQP + unscaled
 *    KKT or exact Shewchuk Farkas certification, automatically scrubs internal
 *    warm-start state on every non-`GOBOT_QP_STATUS_OPTIMAL` outcome, and
 *    enforces the following output hygiene contract so a prior warm-start
 *    iterate or uncertified dual can never leak to the caller:
 *    - `OPTIMAL`: certified primal `x`, certified `dual_*`, and diagnostics
 *      (`iterations`, `raw_backend_status`, `kkt`) are populated.
 *    - `INFEASIBLE`: `x` is zeroed; certified Farkas `dual_*` (if proven by
 *      the backend) and diagnostics are retained.
 *    - `MAX_ITER`: both `x` and `dual_*` are zeroed; diagnostics are retained.
 *    - `NUMERICAL_ERROR`: both `x` and `dual_*` are zeroed (uncertified duals
 *      are never returned as certificates); diagnostics are retained. */
GOBOT_CONTROL_API gobot_status_t gobot_qp_solver_create(
    uint32_t cap_n,
    uint32_t cap_eq,
    uint32_t cap_ineq,
    uint32_t warm_start,
    gobot_qp_solver_t** out_solver);

GOBOT_CONTROL_API void gobot_qp_solver_destroy(gobot_qp_solver_t* solver);

GOBOT_CONTROL_API gobot_status_t gobot_qp_solver_reset(gobot_qp_solver_t* solver);

GOBOT_CONTROL_API gobot_status_t gobot_qp_solver_capacity(
    const gobot_qp_solver_t* solver,
    uint32_t* out_cap_n,
    uint32_t* out_cap_eq,
    uint32_t* out_cap_ineq,
    uint32_t* out_warm_start);

GOBOT_CONTROL_API gobot_status_t gobot_qp_solver_solve(
    gobot_qp_solver_t* solver,
    const gobot_qp_problem_t* problem,
    const gobot_qp_settings_t* settings,
    gobot_qp_solution_t* out_solution);

/* Opt-in C++ `operator new`/`delete` and Eigen `EIGEN_NO_MALLOC` allocation
 * instrumentation (v1.1 / M1.3).
 *
 * Always exported for uniform ABI symbol tables; when built with default
 * `GOB_CONTROL_ALLOC_CHECK=OFF`, `gobot_alloc_check_is_enabled()` returns 0
 * and all counter/probe functions fail closed with `GOBOT_STATUS_UNSUPPORTED`. */
GOBOT_CONTROL_API uint32_t gobot_alloc_check_is_enabled(void);
GOBOT_CONTROL_API gobot_status_t gobot_alloc_check_set_thread_enabled(uint32_t enabled);
GOBOT_CONTROL_API gobot_status_t gobot_alloc_check_reset_thread(void);
GOBOT_CONTROL_API gobot_status_t gobot_alloc_check_get_thread(
    gobot_alloc_counts_t* out_counts);
GOBOT_CONTROL_API gobot_status_t gobot_alloc_check_set_global_enabled(uint32_t enabled);
GOBOT_CONTROL_API gobot_status_t gobot_alloc_check_reset_global(void);
GOBOT_CONTROL_API gobot_status_t gobot_alloc_check_get_global(
    gobot_alloc_counts_t* out_counts);
GOBOT_CONTROL_API gobot_status_t gobot_alloc_check_probe_eigen(double* out_sum);
GOBOT_CONTROL_API gobot_status_t gobot_alloc_check_probe_cpp_new(double* out_val);
GOBOT_CONTROL_API gobot_status_t gobot_alloc_check_probe_cpp_new_aligned(
    uint64_t align_bytes,
    double* out_val);
GOBOT_CONTROL_API gobot_status_t gobot_alloc_check_probe_cpp_new_nothrow(double* out_val);

#ifdef __cplusplus
}
#endif

#endif /* GOBOT_CONTROL_C_API_H */
