/*
 * Gobot standalone control SDK pure-C ABI (M1.1 foundation).
 *
 * Guarantees:
 * - Strictly IEEE-754 double (`f64`) precision for all numerical arguments.
 * - Zero C++ exceptions crossing the C ABI boundary.
 * - Zero heap allocations in hot-loop numerical entry points.
 * - Zero Eigen or Engine headers exposed publicly.
 *
 * Copyright (c) 2021-2026, RobSimulatorGroup.
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef GOBOT_CONTROL_C_API_H
#define GOBOT_CONTROL_C_API_H

#include <stdint.h>

#include "gobot/control/export.h"

#ifdef __cplusplus
extern "C" {
#endif

#define GOBOT_CONTROL_ABI_VERSION 1U

/* Build-feature bitmask returned by `gobot_build_features_mask()`. */
#define GOBOT_FEATURE_CONTROL_F64 (1ULL << 0)
#define GOBOT_FEATURE_MUJOCO      (1ULL << 1)
#define GOBOT_FEATURE_RENDERING   (1ULL << 2)
#define GOBOT_FEATURE_PYTHON      (1ULL << 3)
#define GOBOT_FEATURE_CUDA        (1ULL << 4)
#define GOBOT_FEATURE_EDITOR      (1ULL << 5)
#define GOBOT_FEATURE_ALLOC_CHECK (1ULL << 6)
#define GOBOT_FEATURE_SHARED_LIB  (1ULL << 7)

typedef enum gobot_status_t {
    GOBOT_STATUS_OK = 0,
    GOBOT_STATUS_INVALID_ARGUMENT = 1,
    GOBOT_STATUS_NON_FINITE = 2,
    GOBOT_STATUS_NUMERICAL_ERROR = 3,
    GOBOT_STATUS_UNSUPPORTED = 4
} gobot_status_t;

typedef struct gobot_build_info_t {
    uint32_t abi_version;
    uint32_t version_major;
    uint32_t version_minor;
    uint32_t version_patch;
    uint32_t eigen_world_version;
    uint32_t eigen_major_version;
    uint32_t eigen_minor_version;
    uint64_t features_mask;
} gobot_build_info_t;

/* Mandatory ABI & build-feature handshake entry points (ADR 0062 §2). */
GOBOT_CONTROL_API uint32_t gobot_abi_version(void);
GOBOT_CONTROL_API uint64_t gobot_build_features_mask(void);
GOBOT_CONTROL_API const char* gobot_version_string(void);
GOBOT_CONTROL_API gobot_status_t gobot_get_build_info(gobot_build_info_t* out_info);

/* Minimal f64 Eigen 3.4.0 smoke solver: solves symmetric positive-definite A * x = b
 * where `a_col_major` is a 3x3 column-major matrix (symmetric check enforced). */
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

#ifdef __cplusplus
}
#endif

#endif /* GOBOT_CONTROL_C_API_H */
