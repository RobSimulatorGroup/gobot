#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "gobot/control/c_api.h"

int main(int argc, char** argv) {
    int expect_shared = -1;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--expect-shared") == 0) {
            expect_shared = 1;
        } else if (strcmp(argv[i], "--expect-static") == 0) {
            expect_shared = 0;
        }
    }
    if (expect_shared < 0) {
#if defined(GOBOT_CONTROL_SHARED)
        expect_shared = 1;
#else
        expect_shared = 0;
#endif
    }

    if (gobot_abi_version() != GOBOT_CONTROL_ABI_VERSION) {
        return 10;
    }
    const uint64_t mask = gobot_build_features_mask();
    if ((mask & GOBOT_FEATURE_CONTROL_F64) == 0ULL) {
        return 11;
    }
    if ((mask & (GOBOT_FEATURE_MUJOCO | GOBOT_FEATURE_RENDERING | GOBOT_FEATURE_PYTHON |
                 GOBOT_FEATURE_CUDA | GOBOT_FEATURE_EDITOR | GOBOT_FEATURE_ALLOC_CHECK)) != 0ULL) {
        return 12;
    }
    if (((mask & GOBOT_FEATURE_SHARED_LIB) != 0ULL ? 1 : 0) != expect_shared) {
        return 13;
    }

    volatile double dmin = DBL_MIN;
    volatile double half = 0.5;
    const double sub = dmin * half;
    if (!(sub > 0.0) || fpclassify(sub) != FP_SUBNORMAL) {
        return 14;
    }

    const double a[9] = {
        4.0, 1.0, 0.0,
        1.0, 3.0, 1.0,
        0.0, 1.0, 2.0
    };
    const double b[3] = {5.0, 5.0, 3.0};
    double x[3] = {0.0, 0.0, 0.0};
    if (gobot_control_solve_spd_3x3(a, b, x) != GOBOT_STATUS_OK) {
        return 15;
    }
    if (fabs(x[0] - 1.0) > 1e-13 || fabs(x[1] - 1.0) > 1e-13 || fabs(x[2] - 1.0) > 1e-13) {
        return 16;
    }

    printf("gobot external C11 consumer OK: abi=%u shared=%d\n",
           gobot_abi_version(),
           expect_shared);
    return 0;
}
