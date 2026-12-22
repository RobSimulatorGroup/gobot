#include <math.h>
#include <stdint.h>

#include "gobot/control/c_api.h"

int verify_installed_c_abi(int expect_shared) {
    if (gobot_abi_version() != GOBOT_CONTROL_ABI_VERSION) {
        return 10;
    }
    const uint64_t mask = gobot_build_features_mask();
    if ((mask & GOBOT_FEATURE_CONTROL_F64) == 0ULL) {
        return 11;
    }
    const uint64_t forbidden =
        GOBOT_FEATURE_MUJOCO |
        GOBOT_FEATURE_RENDERING |
        GOBOT_FEATURE_PYTHON |
        GOBOT_FEATURE_CUDA |
        GOBOT_FEATURE_EDITOR;
    if ((mask & forbidden) != 0ULL) {
        return 12;
    }
    const int is_shared = (mask & GOBOT_FEATURE_SHARED_LIB) != 0ULL ? 1 : 0;
    if (is_shared != expect_shared) {
        return 13;
    }

    const double eps = ldexp(1.0, -27);
    double fma_out = 0.0;
    double sep_out = 1.0;
    if (gobot_control_fma_probe(1.0 + eps, 1.0 - eps, -1.0, &fma_out, &sep_out) !=
        GOBOT_STATUS_OK) {
        return 14;
    }
    if (fma_out != -ldexp(1.0, -54) || sep_out != 0.0) {
        return 15;
    }
    return 0;
}
