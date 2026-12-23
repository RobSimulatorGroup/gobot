/*
 * Pure C11 ABI v1.0 verification test for the Gobot standalone control SDK.
 * Copyright (c) 2021-2026, RobSimulatorGroup.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <fenv.h>
#include <float.h>
#include <math.h>
#include <stdalign.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "gobot/control/c_api.h"

_Static_assert(sizeof(gobot_status_t) == 4, "gobot_status_t must be 4 bytes");
_Static_assert(sizeof(gobot_qp_status_t) == 4, "gobot_qp_status_t must be 4 bytes");
_Static_assert(sizeof(gobot_qp_backend_status_t) == 4, "gobot_qp_backend_status_t must be 4 bytes");
_Static_assert(sizeof(gobot_build_info_t) == 48, "gobot_build_info_t must be 48 bytes");
_Static_assert(offsetof(gobot_build_info_t, features_mask) == 40, "features_mask offset");
_Static_assert(sizeof(gobot_handshake_requirements_t) == 32,
               "gobot_handshake_requirements_t must be 32 bytes");
_Static_assert(sizeof(gobot_workspace_layout_t) == 24, "gobot_workspace_layout_t must be 24 bytes");
_Static_assert(sizeof(gobot_spd_solve_metrics_t) == 24,
               "gobot_spd_solve_metrics_t must be 24 bytes");
_Static_assert(sizeof(gobot_qp_settings_t) == 72, "gobot_qp_settings_t must be 72 bytes");
_Static_assert(sizeof(gobot_qp_kkt_metrics_t) == 56, "gobot_qp_kkt_metrics_t must be 56 bytes");
_Static_assert(sizeof(gobot_qp_solution_t) == 1528, "gobot_qp_solution_t must be 1528 bytes");
_Static_assert(sizeof(gobot_alloc_counts_t) == 32, "gobot_alloc_counts_t must be 32 bytes");
_Static_assert(sizeof(gobot_collision_shape_kind_t) == 4, "shape_kind must be 4 bytes");
_Static_assert(sizeof(gobot_collision_query_status_t) == 4, "query_status must be 4 bytes");
_Static_assert(sizeof(gobot_collision_stop_reason_t) == 4, "stop_reason must be 4 bytes");
_Static_assert(sizeof(gobot_transform_t) == 104, "gobot_transform_t must be 104 bytes");
_Static_assert(sizeof(gobot_aabb_t) == 56, "gobot_aabb_t must be 56 bytes");
_Static_assert(sizeof(gobot_collision_local_bounds_t) == 88, "local_bounds must be 88 bytes");
_Static_assert(sizeof(gobot_collision_halfspace_world_t) == 40, "halfspace_world must be 40 bytes");
_Static_assert(sizeof(gobot_collision_solver_config_t) == 32, "solver_config must be 32 bytes");
_Static_assert(sizeof(gobot_collision_query_options_t) == 48, "query_options must be 48 bytes");
_Static_assert(sizeof(gobot_collision_distance_result_t) == 136, "distance_result must be 136 bytes");
_Static_assert(sizeof(gobot_collision_pair_index_t) == 8, "pair_index must be 8 bytes");
_Static_assert(sizeof(gobot_collision_broad_phase_result_t) == 16, "broad_phase_result must be 16 bytes");
_Static_assert(sizeof(gobot_collision_batch_query_t) == 56, "batch_query must be 56 bytes");
_Static_assert(sizeof(gobot_collision_witness_context_t) == 88, "witness_context must be 88 bytes");
#if UINTPTR_MAX == UINT64_MAX
_Static_assert(sizeof(gobot_qp_problem_t) == 144, "gobot_qp_problem_t must be 144 bytes on 64-bit");
_Static_assert(sizeof(gobot_qp_dual_view_t) == 72, "gobot_qp_dual_view_t must be 72 bytes on 64-bit");
#endif

#define CHECK(cond, msg)                                                      \
    do {                                                                      \
        if (!(cond)) {                                                        \
            fprintf(stderr, "FAIL (%s:%d): %s\n", __FILE__, __LINE__, (msg)); \
            return 1;                                                         \
        }                                                                     \
    } while (0)

int main(void) {
    CHECK(gobot_abi_version() == GOBOT_CONTROL_ABI_MAJOR,
          "ABI major version must match GOBOT_CONTROL_ABI_MAJOR");
    CHECK(gobot_abi_minor_version() == GOBOT_CONTROL_ABI_MINOR,
          "ABI minor version must match GOBOT_CONTROL_ABI_MINOR");
    CHECK(strcmp(gobot_status_string(GOBOT_STATUS_OK), "OK") == 0,
          "status string for OK");
    CHECK(strcmp(gobot_status_string(GOBOT_STATUS_ABI_MISMATCH), "ABI_MISMATCH") == 0,
          "status string for ABI_MISMATCH");
    CHECK(strcmp(gobot_status_string(GOBOT_STATUS_FP_ENV_ERROR), "FP_ENV_ERROR") == 0,
          "status string for FP_ENV_ERROR");
    CHECK(strcmp(gobot_status_string(9999), "UNKNOWN") == 0,
          "unknown status string must return UNKNOWN");
    CHECK(gobot_verify_fp_environment() == GOBOT_STATUS_OK,
          "gobot_verify_fp_environment must succeed on clean thread");

    const uint64_t mask = gobot_build_features_mask();
    CHECK((mask & GOBOT_FEATURE_CONTROL_F64) != 0ULL,
          "CONTROL_F64 feature bit must be enabled");

    const uint64_t forbidden =
        GOBOT_FEATURE_MUJOCO |
        GOBOT_FEATURE_RENDERING |
        GOBOT_FEATURE_PYTHON |
        GOBOT_FEATURE_CUDA |
        GOBOT_FEATURE_EDITOR;
    CHECK((mask & forbidden) == 0ULL,
          "control profile must report zero MuJoCo/Rendering/Python/CUDA/Editor features");

#if defined(GOBOT_CONTROL_SHARED)
    CHECK((mask & GOBOT_FEATURE_SHARED_LIB) != 0ULL,
          "shared build must set GOBOT_FEATURE_SHARED_LIB");
#else
    CHECK((mask & GOBOT_FEATURE_SHARED_LIB) == 0ULL,
          "static build must not set GOBOT_FEATURE_SHARED_LIB");
#endif

    const uint32_t alloc_check_on = gobot_alloc_check_is_enabled();
    if (alloc_check_on != 0U) {
        CHECK((mask & GOBOT_FEATURE_ALLOC_CHECK) != 0ULL,
              "ALLOC_CHECK=ON must advertise GOBOT_FEATURE_ALLOC_CHECK");
    } else {
        CHECK((mask & GOBOT_FEATURE_ALLOC_CHECK) == 0ULL,
              "ALLOC_CHECK=OFF must clear GOBOT_FEATURE_ALLOC_CHECK");
        gobot_alloc_counts_t counts = GOBOT_ALLOC_COUNTS_INIT;
        CHECK(gobot_alloc_check_get_thread(&counts) == GOBOT_STATUS_UNSUPPORTED,
              "ALLOC_CHECK=OFF get_thread must return UNSUPPORTED");
        double probe_v = 0.0;
        CHECK(gobot_alloc_check_probe_eigen(&probe_v) == GOBOT_STATUS_UNSUPPORTED,
              "ALLOC_CHECK=OFF probe_eigen must return UNSUPPORTED");
        CHECK(gobot_alloc_check_probe_cpp_new(&probe_v) == GOBOT_STATUS_UNSUPPORTED,
              "ALLOC_CHECK=OFF probe_cpp_new must return UNSUPPORTED");
    }
    CHECK(strcmp(gobot_qp_status_string(GOBOT_QP_STATUS_OPTIMAL), "OPTIMAL") == 0,
          "qp status string OPTIMAL");
    CHECK(strcmp(gobot_qp_backend_status_string(GOBOT_QP_BACKEND_SOLVED), "SOLVED") == 0,
          "qp backend status string SOLVED");

    const char* version = gobot_version_string();
    CHECK(version != NULL && strlen(version) > 0, "version string must be non-empty");

    /* Build info struct_size checks. */
    CHECK(gobot_get_build_info(NULL) == GOBOT_STATUS_INVALID_ARGUMENT,
          "null build_info pointer must return INVALID_ARGUMENT");

    gobot_build_info_t bad_info = GOBOT_BUILD_INFO_INIT;
    bad_info.struct_size = 8U;
    CHECK(gobot_get_build_info(&bad_info) == GOBOT_STATUS_ABI_MISMATCH,
          "wrong build_info struct_size must return ABI_MISMATCH");

    gobot_build_info_t info = GOBOT_BUILD_INFO_INIT;
    CHECK(gobot_get_build_info(&info) == GOBOT_STATUS_OK, "gobot_get_build_info must succeed");
    CHECK(info.abi_major == GOBOT_CONTROL_ABI_MAJOR, "build info abi_major mismatch");
    CHECK(info.abi_minor == GOBOT_CONTROL_ABI_MINOR, "build info abi_minor mismatch");
    CHECK(info.eigen_world_version == 3U && info.eigen_major_version == 4U &&
              info.eigen_minor_version == 0U,
          "build info must report pinned Eigen 3.4.0");
    CHECK(info.reserved0 == 0U, "build info reserved0 must be 0");
    CHECK(info.features_mask == mask, "build info features_mask mismatch");

    /* Handshake positive & negative checks. */
    gobot_handshake_requirements_t req = GOBOT_HANDSHAKE_REQUIREMENTS_INIT;
#if defined(GOBOT_CONTROL_SHARED)
    req.required_features |= GOBOT_FEATURE_SHARED_LIB;
#else
    req.forbidden_features |= GOBOT_FEATURE_SHARED_LIB;
#endif
    if (alloc_check_on != 0U) {
        req.required_features |= GOBOT_FEATURE_ALLOC_CHECK;
    } else {
        req.forbidden_features |= GOBOT_FEATURE_ALLOC_CHECK;
    }
    gobot_build_info_t hs_info = GOBOT_BUILD_INFO_INIT;
    CHECK(gobot_verify_handshake(&req, &hs_info) == GOBOT_STATUS_OK,
          "control profile handshake must succeed");
    CHECK(hs_info.features_mask == mask, "handshake populated build info");

    gobot_handshake_requirements_t bad_req = req;
    bad_req.expected_abi_major = 99U;
    CHECK(gobot_verify_handshake(&bad_req, &hs_info) == GOBOT_STATUS_ABI_MISMATCH,
          "wrong ABI major must return ABI_MISMATCH");

    bad_req = req;
    bad_req.min_abi_minor = 99U;
    CHECK(gobot_verify_handshake(&bad_req, &hs_info) == GOBOT_STATUS_ABI_MISMATCH,
          "unsatisfied min ABI minor must return ABI_MISMATCH");

    bad_req = req;
    bad_req.struct_size = 4U;
    CHECK(gobot_verify_handshake(&bad_req, NULL) == GOBOT_STATUS_ABI_MISMATCH,
          "wrong handshake struct_size must return ABI_MISMATCH");

    bad_req = req;
    bad_req.reserved0 = 1U;
    CHECK(gobot_verify_handshake(&bad_req, NULL) == GOBOT_STATUS_INVALID_ARGUMENT,
          "nonzero handshake reserved0 must return INVALID_ARGUMENT");

    bad_req = req;
    bad_req.required_features |= GOBOT_FEATURE_MUJOCO;
    bad_req.forbidden_features &= ~GOBOT_FEATURE_MUJOCO;
    CHECK(gobot_verify_handshake(&bad_req, &hs_info) == GOBOT_STATUS_FEATURE_MISMATCH,
          "missing required feature must return FEATURE_MISMATCH");

    bad_req = req;
    bad_req.required_features |= GOBOT_FEATURE_CONTROL_F64;
    bad_req.forbidden_features |= GOBOT_FEATURE_CONTROL_F64;
    CHECK(gobot_verify_handshake(&bad_req, NULL) == GOBOT_STATUS_INVALID_ARGUMENT,
          "overlapping required/forbidden features must return INVALID_ARGUMENT");

    /* Valid 3x3 SPD solve. */
    const double a_col_major[9] = {
        4.0, 1.0, 0.0,
        1.0, 3.0, 1.0,
        0.0, 1.0, 2.0
    };
    const double b[3] = {4.0, -3.75, -0.5};
    double x[3] = {0.0, 0.0, 0.0};
    CHECK(gobot_control_solve_spd_3x3(a_col_major, b, x) == GOBOT_STATUS_OK,
          "SPD 3x3 solve must succeed");
    CHECK(fabs(x[0] - 1.5) < 1e-13, "x[0] accuracy");
    CHECK(fabs(x[1] - (-2.0)) < 1e-13, "x[1] accuracy");
    CHECK(fabs(x[2] - 0.75) < 1e-13, "x[2] accuracy");

    /* Reject null, asymmetric, non-finite, and indefinite/singular matrices. */
    CHECK(gobot_control_solve_spd_3x3(NULL, b, x) == GOBOT_STATUS_INVALID_ARGUMENT,
          "null A must fail");
    const double a_asym[9] = {
        4.0, 2.0, 0.0,
        1.0, 3.0, 1.0,
        0.0, 1.0, 2.0
    };
    CHECK(gobot_control_solve_spd_3x3(a_asym, b, x) == GOBOT_STATUS_INVALID_ARGUMENT,
          "asymmetric A must fail");
    const double a_nan[9] = {
        NAN, 0.0, 0.0,
        0.0, 1.0, 0.0,
        0.0, 0.0, 1.0
    };
    CHECK(gobot_control_solve_spd_3x3(a_nan, b, x) == GOBOT_STATUS_NON_FINITE,
          "NaN input must return NON_FINITE");
    const double a_indef[9] = {
        1.0, 0.0, 0.0,
        0.0, -1.0, 0.0,
        0.0, 0.0, 1.0
    };
    CHECK(gobot_control_solve_spd_3x3(a_indef, b, x) == GOBOT_STATUS_NUMERICAL_ERROR,
          "indefinite matrix must return NUMERICAL_ERROR");

    /* Caller-owned SPD workspace layout, init, capacity, and solve tests. */
    gobot_workspace_layout_t layout = GOBOT_WORKSPACE_LAYOUT_INIT;
    CHECK(gobot_spd_workspace_layout(0U, &layout) == GOBOT_STATUS_INVALID_ARGUMENT,
          "zero max_dim must return INVALID_ARGUMENT");
    CHECK(gobot_spd_workspace_layout(GOBOT_CONTROL_MAX_SPD_DIM + 1U, &layout) ==
              GOBOT_STATUS_CAPACITY_EXCEEDED,
          "max_dim > limit must return CAPACITY_EXCEEDED");
    CHECK(gobot_spd_workspace_layout(6U, &layout) == GOBOT_STATUS_OK,
          "workspace layout for dim 6 must succeed");
    CHECK(layout.align_bytes == 64ULL && layout.size_bytes >= 64ULL,
          "workspace layout must require 64-byte alignment");

    alignas(64) uint8_t storage[4096];
    CHECK(sizeof(storage) >= layout.size_bytes, "stack storage must fit dim-6 layout");

    /* Misaligned buffer rejection. */
    gobot_workspace_t ws_misaligned = GOBOT_WORKSPACE_INIT;
    ws_misaligned.data = storage + 8;
    ws_misaligned.size_bytes = layout.size_bytes;
    CHECK(gobot_spd_workspace_init(6U, ws_misaligned) == GOBOT_STATUS_MISALIGNED_BUFFER,
          "misaligned buffer must return MISALIGNED_BUFFER");

    /* Buffer too small rejection. */
    gobot_workspace_t ws_small = GOBOT_WORKSPACE_INIT;
    ws_small.data = storage;
    ws_small.size_bytes = layout.size_bytes - 1ULL;
    CHECK(gobot_spd_workspace_init(6U, ws_small) == GOBOT_STATUS_BUFFER_TOO_SMALL,
          "undersized buffer must return BUFFER_TOO_SMALL");

    /* Uninitialized buffer rejection. */
    memset(storage, 0, sizeof(storage));
    gobot_workspace_t ws = GOBOT_WORKSPACE_INIT;
    ws.data = storage;
    ws.size_bytes = layout.size_bytes;
    uint32_t cap = 0U;
    CHECK(gobot_spd_workspace_capacity(&ws, &cap) == GOBOT_STATUS_INVALID_ARGUMENT,
          "uninitialized workspace must be rejected");

    /* Proper initialization & capacity query. */
    CHECK(gobot_spd_workspace_init(6U, ws) == GOBOT_STATUS_OK,
          "workspace init must succeed");
    CHECK(gobot_spd_workspace_capacity(&ws, &cap) == GOBOT_STATUS_OK && cap == 6U,
          "workspace capacity must report 6");

    /* Solve 4x4 SPD tridiagonal system inside capacity-6 workspace. */
    const double a4[16] = {
        4.0, 1.0, 0.0, 0.0,
        1.0, 4.0, 1.0, 0.0,
        0.0, 1.0, 4.0, 1.0,
        0.0, 0.0, 1.0, 4.0
    };
    const double x4_true[4] = {1.0, -0.5, 2.25, -1.75};
    double b4[4] = {0.0, 0.0, 0.0, 0.0};
    for (int r = 0; r < 4; ++r) {
        for (int c = 0; c < 4; ++c) {
            b4[r] += a4[c * 4 + r] * x4_true[c];
        }
    }
    double x4[4] = {99.0, 99.0, 99.0, 99.0};
    gobot_spd_solve_desc_t desc = GOBOT_SPD_SOLVE_DESC_INIT;
    desc.dim = 4U;
    desc.a_col_major = a4;
    desc.a_len = 16ULL;
    desc.b = b4;
    desc.b_len = 4ULL;
    desc.x_out = x4;
    desc.x_len = 4ULL;
    gobot_spd_solve_metrics_t metrics = GOBOT_SPD_SOLVE_METRICS_INIT;
    CHECK(gobot_spd_solve(&ws, &desc, &metrics) == GOBOT_STATUS_OK,
          "workspace SPD 4x4 solve must succeed");
    for (int i = 0; i < 4; ++i) {
        CHECK(fabs(x4[i] - x4_true[i]) < 1e-13, "workspace SPD 4x4 accuracy");
    }
    CHECK(metrics.min_pivot > 0.0 && metrics.max_abs_residual < 1e-13,
          "workspace SPD 4x4 metrics sanity");

    /* Negative solve checks: capacity exceeded, dim mismatch, aliasing, error preserves x_out. */
    gobot_spd_solve_desc_t bad_desc = desc;
    bad_desc.dim = 7U;
    CHECK(gobot_spd_solve(&ws, &bad_desc, NULL) == GOBOT_STATUS_CAPACITY_EXCEEDED,
          "dim > workspace capacity must return CAPACITY_EXCEEDED");

    bad_desc = desc;
    bad_desc.b_len = 3ULL;
    CHECK(gobot_spd_solve(&ws, &bad_desc, NULL) == GOBOT_STATUS_DIMENSION_MISMATCH,
          "wrong b_len must return DIMENSION_MISMATCH");

    bad_desc = desc;
    bad_desc.x_out = (double*)b4;
    CHECK(gobot_spd_solve(&ws, &bad_desc, NULL) == GOBOT_STATUS_INVALID_ARGUMENT,
          "x_out aliasing b must return INVALID_ARGUMENT");

    /* Failed solve must leave x_out untouched. */
    double x4_guard[4] = {42.0, 42.0, 42.0, 42.0};
    const double a4_bad[16] = {
        1.0, 0.0, 0.0, 0.0,
        0.0, -2.0, 0.0, 0.0,
        0.0, 0.0, 1.0, 0.0,
        0.0, 0.0, 0.0, 1.0
    };
    bad_desc = desc;
    bad_desc.a_col_major = a4_bad;
    bad_desc.x_out = x4_guard;
    CHECK(gobot_spd_solve(&ws, &bad_desc, NULL) == GOBOT_STATUS_NUMERICAL_ERROR,
          "indefinite 4x4 must return NUMERICAL_ERROR");
    CHECK(x4_guard[0] == 42.0 && x4_guard[3] == 42.0,
          "failed solve must not overwrite x_out");

    /* IEEE-754 f64 + -ffp-contract=off + explicit std::fma() runtime probe. */
    const double eps = ldexp(1.0, -27);
    const double expected_fma = -ldexp(1.0, -54);
    double fma_out = 0.0;
    double sep_out = 1.0;
    CHECK(gobot_control_fma_probe(1.0 + eps, 1.0 - eps, -1.0, &fma_out, &sep_out) ==
              GOBOT_STATUS_OK,
          "fma probe must succeed");
    CHECK(fma_out == expected_fma, "explicit std::fma must preserve exact -2^-54 residual");
    CHECK(sep_out == 0.0, "uncontracted (a*b)+c must round intermediate product (-ffp-contract=off)");

    /* Subnormal arithmetic must remain intact (no FTZ/DAZ contamination). */
    volatile double min_normal = DBL_MIN;
    volatile double half = 0.5;
    const double sub = min_normal * half;
    CHECK(sub > 0.0 && fpclassify(sub) == FP_SUBNORMAL,
          "subnormal arithmetic must not flush to zero");
    double sub_fma = 0.0;
    double sub_sep = 0.0;
    CHECK(gobot_control_fma_probe(DBL_MIN, 0.5, 0.0, &sub_fma, &sub_sep) == GOBOT_STATUS_OK,
          "subnormal fma probe must succeed");
    CHECK(sub_fma > 0.0 && fpclassify(sub_fma) == FP_SUBNORMAL,
          "subnormal fma output must stay subnormal");
    CHECK(sub_sep > 0.0 && fpclassify(sub_sep) == FP_SUBNORMAL,
          "subnormal separated output must stay subnormal");

    CHECK(gobot_control_fma_probe(INFINITY, 1.0, 0.0, &fma_out, &sep_out) ==
              GOBOT_STATUS_NON_FINITE,
          "non-finite fma probe must return NON_FINITE");
    CHECK(gobot_control_fma_probe(1.0, 1.0, 1.0, NULL, &sep_out) ==
              GOBOT_STATUS_INVALID_ARGUMENT,
          "null fma probe output must return INVALID_ARGUMENT");

    /* Non-default IEEE-754 rounding modes must fail closed on all numerical entry points. */
    const int orig_round = fegetround();
    CHECK(orig_round == FE_TONEAREST, "initial rounding mode must be FE_TONEAREST");
    const int bad_rounds[3] = {FE_UPWARD, FE_DOWNWARD, FE_TOWARDZERO};
    for (int i = 0; i < 3; ++i) {
        CHECK(fesetround(bad_rounds[i]) == 0, "fesetround to non-default mode must succeed");
        CHECK(gobot_verify_fp_environment() == GOBOT_STATUS_FP_ENV_ERROR,
              "gobot_verify_fp_environment must reject non-FE_TONEAREST");
        double x3_guard[3] = {7.0, 8.0, 9.0};
        CHECK(gobot_control_solve_spd_3x3(a_col_major, b, x3_guard) == GOBOT_STATUS_FP_ENV_ERROR,
              "solve_spd_3x3 must reject non-FE_TONEAREST");
        CHECK(x3_guard[0] == 7.0 && x3_guard[2] == 9.0,
              "failed solve_spd_3x3 must leave x_out untouched");
        CHECK(gobot_spd_workspace_init(6U, ws) == GOBOT_STATUS_FP_ENV_ERROR,
              "workspace_init must reject non-FE_TONEAREST");
        double x4_fp_guard[4] = {11.0, 22.0, 33.0, 44.0};
        gobot_spd_solve_desc_t fp_desc = desc;
        fp_desc.x_out = x4_fp_guard;
        CHECK(gobot_spd_solve(&ws, &fp_desc, NULL) == GOBOT_STATUS_FP_ENV_ERROR,
              "gobot_spd_solve must reject non-FE_TONEAREST");
        CHECK(x4_fp_guard[0] == 11.0 && x4_fp_guard[3] == 44.0,
              "failed gobot_spd_solve must leave x_out untouched");
        CHECK(fesetround(orig_round) == 0, "restore FE_TONEAREST");
        CHECK(gobot_verify_fp_environment() == GOBOT_STATUS_OK,
              "gobot_verify_fp_environment must succeed after restore");
        CHECK(gobot_spd_solve(&ws, &desc, &metrics) == GOBOT_STATUS_OK,
              "gobot_spd_solve must succeed after restore");
    }

    /* Pure C11 dense row-major QP smoke solve (rectangular A_eq 1x3, A_ineq 2x3). */
    const double qh[9] = {
        2.0, 0.0, 0.0,
        0.0, 2.0, 0.0,
        0.0, 0.0, 2.0
    };
    const double qg[3] = {-2.0, -4.0, -6.0};
    const double qa_eq[3] = {1.0, 1.0, 1.0};
    const double qb_eq[1] = {3.0};
    const double qa_in[6] = {
        0.0, 0.0, 1.0,
        1.0, 0.0, 0.0
    };
    const double qu_in[2] = {1.5, 2.0};
    const double qlb[3] = {0.0, 0.0, 0.0};
    const double qub[3] = {5.0, 5.0, 5.0};

    gobot_qp_problem_t qprob = GOBOT_QP_PROBLEM_INIT;
    qprob.n = 3U;
    qprob.m_eq = 1U;
    qprob.m_ineq = 2U;
    qprob.h_row_major = qh;
    qprob.h_len = 9ULL;
    qprob.g = qg;
    qprob.g_len = 3ULL;
    qprob.a_eq_row_major = qa_eq;
    qprob.a_eq_len = 3ULL;
    qprob.b_eq = qb_eq;
    qprob.b_eq_len = 1ULL;
    qprob.a_ineq_row_major = qa_in;
    qprob.a_ineq_len = 6ULL;
    qprob.u_ineq = qu_in;
    qprob.u_ineq_len = 2ULL;
    qprob.lb = qlb;
    qprob.lb_len = 3ULL;
    qprob.ub = qub;
    qprob.ub_len = 3ULL;

    gobot_qp_settings_t qset = GOBOT_QP_SETTINGS_INIT;
    gobot_qp_solver_t* qsolver = NULL;
    CHECK(gobot_qp_solver_create(3U, 2U, 4U, 1U, &qsolver) == GOBOT_STATUS_OK && qsolver != NULL,
          "C11 gobot_qp_solver_create must succeed");
    gobot_qp_solution_t qsol = GOBOT_QP_SOLUTION_INIT;
    CHECK(gobot_qp_solver_solve(qsolver, &qprob, &qset, &qsol) == GOBOT_STATUS_OK,
          "C11 gobot_qp_solver_solve must succeed");
    CHECK(qsol.qp_status == GOBOT_QP_STATUS_OPTIMAL, "C11 QP smoke solve must be OPTIMAL");
    CHECK(fabs((qsol.x[0] + qsol.x[1] + qsol.x[2]) - 3.0) < 1e-6, "C11 QP equality residual");
    CHECK(qsol.x[2] <= 1.5 + 1e-6, "C11 QP inequality bound");
    gobot_qp_solver_destroy(qsolver);

    /* Pure C11 real-time collision smoke query (Sphere vs Box + SO(3) guard). */
    gobot_collision_shape_t* c_sph = NULL;
    gobot_collision_shape_t* c_box = NULL;
    gobot_collision_solver_t* c_solver = NULL;
    CHECK(gobot_collision_shape_create_sphere(0.05, &c_sph) == GOBOT_STATUS_OK && c_sph != NULL,
          "C11 sphere create");
    CHECK(gobot_collision_shape_create_box(0.10, 0.10, 0.10, &c_box) == GOBOT_STATUS_OK &&
              c_box != NULL,
          "C11 box create");
    CHECK(gobot_collision_solver_create(NULL, &c_solver) == GOBOT_STATUS_OK && c_solver != NULL,
          "C11 collision solver create");
    gobot_transform_t tf_a = GOBOT_TRANSFORM_IDENTITY_INIT;
    gobot_transform_t tf_b = GOBOT_TRANSFORM_IDENTITY_INIT;
    tf_b.position[0] = 0.25;
    gobot_collision_distance_result_t dres = GOBOT_COLLISION_DISTANCE_RESULT_INIT;
    CHECK(gobot_collision_distance(c_solver, c_sph, &tf_a, c_box, &tf_b, NULL, &dres) ==
              GOBOT_STATUS_OK,
          "C11 collision distance");
    CHECK(dres.query_status == GOBOT_COLLISION_QUERY_CERTIFIED && dres.normal_valid == 1U &&
              dres.penetrating == 0U && fabs(dres.distance_m - 0.10) < 1e-12 &&
              fabs(dres.normal_a_to_b[0] - 1.0) < 1e-12,
          "C11 sphere-box exact distance 0.10 m");
    gobot_transform_t tf_reflect = GOBOT_TRANSFORM_IDENTITY_INIT;
    tf_reflect.rot_row_major[0] = -1.0;
    CHECK(gobot_collision_distance(c_solver, c_sph, &tf_reflect, c_box, &tf_b, NULL, &dres) ==
              GOBOT_STATUS_INVALID_ARGUMENT,
          "C11 reflection transform must be rejected");

    /* Pure C11 pre-allocated broad-phase workspace (v1.3 / M1.5). */
    gobot_collision_broad_phase_workspace_t* bp_ws = NULL;
    CHECK(gobot_collision_broad_phase_workspace_create(0ULL, &bp_ws) ==
                  GOBOT_STATUS_INVALID_ARGUMENT &&
              bp_ws == NULL,
          "C11 broad-phase workspace max_shapes=0 must fail");
    CHECK(gobot_collision_broad_phase_workspace_create(
              (uint64_t)GOBOT_COLLISION_MAX_BROAD_PHASE_SHAPES + 1ULL, &bp_ws) ==
                  GOBOT_STATUS_CAPACITY_EXCEEDED &&
              bp_ws == NULL,
          "C11 broad-phase workspace above hard max must fail");
    CHECK(gobot_collision_broad_phase_workspace_create(4ULL, &bp_ws) == GOBOT_STATUS_OK &&
              bp_ws != NULL,
          "C11 broad-phase workspace create");
    uint64_t bp_cap = 0ULL;
    CHECK(gobot_collision_broad_phase_workspace_capacity(bp_ws, &bp_cap) == GOBOT_STATUS_OK &&
              bp_cap == 4ULL,
          "C11 broad-phase workspace capacity");
    const gobot_collision_shape_t* bp_shapes[2] = {c_sph, c_box};
    const gobot_transform_t bp_tfs[2] = {tf_a, tf_b};
    const gobot_collision_pair_index_t bp_pairs[1] = {{0U, 1U}};
    gobot_collision_broad_phase_result_t bp_out[1] = {GOBOT_COLLISION_BROAD_PHASE_RESULT_INIT};
    gobot_collision_broad_phase_result_t bp_ref = GOBOT_COLLISION_BROAD_PHASE_RESULT_INIT;
    CHECK(gobot_collision_broad_phase_lower_bound(c_sph, &tf_a, c_box, &tf_b, &bp_ref) ==
              GOBOT_STATUS_OK,
          "C11 broad-phase single ref");
    CHECK(gobot_collision_broad_phase_batch_with_workspace(
              bp_ws, bp_shapes, bp_tfs, 2ULL, bp_pairs, 1ULL, bp_out) == GOBOT_STATUS_OK,
          "C11 broad-phase batch with workspace");
    CHECK(bp_out[0].is_valid_pair == bp_ref.is_valid_pair &&
              bp_out[0].lower_bound_m == bp_ref.lower_bound_m,
          "C11 workspace broad-phase must bit-match single lower bound");
    /* Untouched out_results on capacity error. */
    bp_out[0].lower_bound_m = 42.25;
    CHECK(gobot_collision_broad_phase_batch_with_workspace(
              bp_ws, bp_shapes, bp_tfs, 5ULL, bp_pairs, 1ULL, bp_out) ==
              GOBOT_STATUS_CAPACITY_EXCEEDED,
          "C11 workspace broad-phase must reject num_shapes > capacity");
    CHECK(bp_out[0].lower_bound_m == 42.25,
          "C11 workspace broad-phase must leave out_results untouched on error");
    gobot_collision_broad_phase_workspace_destroy(bp_ws);

    gobot_collision_solver_destroy(c_solver);
    gobot_collision_shape_destroy(c_box);
    gobot_collision_shape_destroy(c_sph);

    return 0;
}
