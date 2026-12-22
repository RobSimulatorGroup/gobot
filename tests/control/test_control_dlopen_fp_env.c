/*
 * Regression test for P1-1: dynamically loading libgobot.so / libgobot.dylib
 * MUST NOT alter the caller's IEEE-754 floating-point environment (e.g. via
 * crtfastmath.o setting FTZ/DAZ and flushing subnormals to zero).
 *
 * Copyright (c) 2021-2026, RobSimulatorGroup.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <dlfcn.h>
#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>

#include "gobot/control/c_api.h"

typedef uint32_t (*abi_version_fn)(void);
typedef uint64_t (*features_mask_fn)(void);
typedef uint32_t (*alloc_check_enabled_fn)(void);
typedef gobot_status_t (*fma_probe_fn)(double, double, double, double*, double*);
typedef gobot_status_t (*solve_spd_fn)(const double[9], const double[3], double[3]);

static double compute_half_dbl_min(void) {
    volatile double dmin = DBL_MIN;
    volatile double half = 0.5;
    return dmin * half;
}

int main(int argc, char** argv) {
    if (argc < 2) {
        fprintf(stderr, "Usage: %s <path-to-libgobot.so-or-dylib>\n", argv[0]);
        return 2;
    }

    const double before = compute_half_dbl_min();
    if (!(before > 0.0) || fpclassify(before) != FP_SUBNORMAL) {
        fprintf(stderr, "Pre-dlopen subnormal baseline invalid: %.17g\n", before);
        return 3;
    }

    void* handle = dlopen(argv[1], RTLD_NOW);
    if (handle == NULL) {
        fprintf(stderr, "dlopen(%s) failed: %s\n", argv[1], dlerror());
        return 4;
    }

    const double after_open = compute_half_dbl_min();
    if (after_open != before || !(after_open > 0.0) || fpclassify(after_open) != FP_SUBNORMAL) {
        fprintf(stderr,
                "FAIL: dlopen(%s) corrupted FP environment (before=%.17g, after=%.17g)\n",
                argv[1],
                before,
                after_open);
        dlclose(handle);
        return 5;
    }

    abi_version_fn p_abi = NULL;
    features_mask_fn p_mask = NULL;
    alloc_check_enabled_fn p_ac_enabled = NULL;
    fma_probe_fn p_fma = NULL;
    solve_spd_fn p_solve = NULL;
    *(void**)(&p_abi) = dlsym(handle, "gobot_abi_version");
    *(void**)(&p_mask) = dlsym(handle, "gobot_build_features_mask");
    *(void**)(&p_ac_enabled) = dlsym(handle, "gobot_alloc_check_is_enabled");
    *(void**)(&p_fma) = dlsym(handle, "gobot_control_fma_probe");
    *(void**)(&p_solve) = dlsym(handle, "gobot_control_solve_spd_3x3");
    if (!p_abi || !p_mask || !p_ac_enabled || !p_fma || !p_solve) {
        fprintf(stderr, "dlsym failed for required gobot_* C ABI symbols\n");
        dlclose(handle);
        return 6;
    }

    if (p_abi() != GOBOT_CONTROL_ABI_VERSION) {
        fprintf(stderr, "Unexpected ABI version from dlopen\n");
        dlclose(handle);
        return 7;
    }
    const uint64_t mask = p_mask();
    const uint32_t ac_on = p_ac_enabled();
    const int mask_has_ac = ((mask & GOBOT_FEATURE_ALLOC_CHECK) != 0ULL) ? 1 : 0;
    if ((mask & GOBOT_FEATURE_CONTROL_F64) == 0ULL ||
        (mask & GOBOT_FEATURE_SHARED_LIB) == 0ULL ||
        mask_has_ac != (ac_on != 0U ? 1 : 0)) {
        fprintf(stderr, "Unexpected feature mask from dlopen: 0x%llx (alloc_check=%u)\n",
                (unsigned long long)mask,
                ac_on);
        dlclose(handle);
        return 8;
    }

    double fma_sub = 0.0;
    double sep_sub = 0.0;
    if (p_fma(DBL_MIN, 0.5, 0.0, &fma_sub, &sep_sub) != GOBOT_STATUS_OK ||
        fma_sub != before || sep_sub != before) {
        fprintf(stderr, "Subnormal FMA probe mismatch after dlopen: fma=%.17g sep=%.17g\n",
                fma_sub, sep_sub);
        dlclose(handle);
        return 9;
    }

    const double eye[9] = {
        2.0, 0.0, 0.0,
        0.0, 4.0, 0.0,
        0.0, 0.0, 8.0
    };
    const double rhs[3] = {2.0, 8.0, 24.0};
    double sol[3] = {0.0, 0.0, 0.0};
    if (p_solve(eye, rhs, sol) != GOBOT_STATUS_OK ||
        fabs(sol[0] - 1.0) > 1e-13 || fabs(sol[1] - 2.0) > 1e-13 || fabs(sol[2] - 3.0) > 1e-13) {
        fprintf(stderr, "SPD solve failed after dlopen\n");
        dlclose(handle);
        return 10;
    }

    const double after_calls = compute_half_dbl_min();
    if (after_calls != before || fpclassify(after_calls) != FP_SUBNORMAL) {
        fprintf(stderr, "FAIL: SDK calls corrupted caller FP environment\n");
        dlclose(handle);
        return 11;
    }

    dlclose(handle);
    const double after_close = compute_half_dbl_min();
    if (after_close != before || fpclassify(after_close) != FP_SUBNORMAL) {
        fprintf(stderr, "FAIL: dlclose corrupted caller FP environment\n");
        return 12;
    }

    return 0;
}
