/*
 * Pure C11 ABI verification test for the Gobot standalone control SDK.
 * Copyright (c) 2021-2026, RobSimulatorGroup.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "gobot/control/c_api.h"

#define CHECK(cond, msg)                                                      \
    do {                                                                      \
        if (!(cond)) {                                                        \
            fprintf(stderr, "FAIL (%s:%d): %s\n", __FILE__, __LINE__, (msg)); \
            return 1;                                                         \
        }                                                                     \
    } while (0)

int main(void) {
    CHECK(gobot_abi_version() == GOBOT_CONTROL_ABI_VERSION,
          "ABI version must match GOBOT_CONTROL_ABI_VERSION");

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

    CHECK((mask & GOBOT_FEATURE_ALLOC_CHECK) == 0ULL,
          "M1.1 must not advertise GOBOT_FEATURE_ALLOC_CHECK before real instrumentation lands in M1.3");

    const char* version = gobot_version_string();
    CHECK(version != NULL && strlen(version) > 0, "version string must be non-empty");

    CHECK(gobot_get_build_info(NULL) == GOBOT_STATUS_INVALID_ARGUMENT,
          "null build_info pointer must return INVALID_ARGUMENT");

    gobot_build_info_t info;
    memset(&info, 0, sizeof(info));
    CHECK(gobot_get_build_info(&info) == GOBOT_STATUS_OK, "gobot_get_build_info must succeed");
    CHECK(info.abi_version == GOBOT_CONTROL_ABI_VERSION, "build info abi_version mismatch");
    CHECK(info.eigen_world_version == 3U && info.eigen_major_version == 4U &&
              info.eigen_minor_version == 0U,
          "build info must report pinned Eigen 3.4.0");
    CHECK(info.features_mask == mask, "build info features_mask mismatch");

    /* Valid 3x3 SPD solve:
     * A = [[4, 1, 0], [1, 3, 1], [0, 1, 2]], x_true = [1.5, -2.0, 0.75]
     * b = A * x_true = [4.0, -3.75, -0.5] */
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

    /* IEEE-754 f64 + -ffp-contract=off + explicit std::fma() runtime probe:
     * a = 1 + 2^-27, b = 1 - 2^-27, c = -1
     * Exact a*b = 1 - 2^-54:
     *   - Explicit std::fma(a, b, -1) == -2^-54
     *   - Uncontracted (a * b) + (-1) rounds a*b to 1.0 first, yielding 0.0 */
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

    return 0;
}
