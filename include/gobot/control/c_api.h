/*
 * Gobot standalone control SDK pure-C ABI (v1.0 — M1.2 foundation).
 *
 * Guarantees:
 * - Strictly IEEE-754 double (`f64`) precision for all numerical arguments.
 * - Fixed-width `int32_t` status codes and zero-padding `struct_size`-versioned
 *   POD descriptors for ABI forward/backward compatibility.
 * - Caller-owned pre-allocated aligned workspaces with zero hot-loop heap
 *   allocations and zero hidden solver threads or global solver singletons.
 * - Zero C++ exceptions crossing the C ABI boundary.
 * - Zero Eigen or Engine headers exposed publicly.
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
#define GOBOT_CONTROL_ABI_MINOR 0U
#define GOBOT_CONTROL_ABI_VERSION GOBOT_CONTROL_ABI_MAJOR

/* Hard upper bound for the M1.2 caller-owned dense SPD smoke workspace. */
#define GOBOT_CONTROL_MAX_SPD_DIM 64U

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

/* Mandatory ABI & build-feature handshake entry points (ADR 0062 §2). */
GOBOT_CONTROL_API uint32_t gobot_abi_version(void);
GOBOT_CONTROL_API uint32_t gobot_abi_minor_version(void);
GOBOT_CONTROL_API uint64_t gobot_build_features_mask(void);
GOBOT_CONTROL_API const char* gobot_version_string(void);
GOBOT_CONTROL_API const char* gobot_status_string(gobot_status_t status);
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

/* Caller-owned pre-allocated workspace smoke kernel (1 <= dim <= max_dim <= 64).
 *
 * Ownership contract:
 * 1. Call `gobot_spd_workspace_layout(max_dim, &layout)` to obtain required
 *    byte size and alignment (64-byte aligned, pure POD storage).
 * 2. Caller allocates and owns the buffer (stack, arena, or heap); Gobot never
 *    allocates, retains, or frees it. No C++ destructor call is required.
 * 3. Call `gobot_spd_workspace_init(max_dim, ws)` once before calling
 *    `gobot_spd_solve(&ws, &desc, &metrics)` in the hot loop (0 heap allocs).
 * 4. Both `gobot_spd_workspace_init` and `gobot_spd_solve` verify the calling
 *    thread's IEEE-754 FP control state (FE_TONEAREST, no FTZ/DAZ) on every
 *    call, returning GOBOT_STATUS_FP_ENV_ERROR if violated (protecting
 *    cross-thread workspace handoff and mid-flight FP-env corruption). */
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

#ifdef __cplusplus
}
#endif

#endif /* GOBOT_CONTROL_C_API_H */
