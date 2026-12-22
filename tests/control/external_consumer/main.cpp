#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>

#include "gobot/control/sdk.hpp"

extern "C" int verify_installed_c_abi(int expect_shared);

int main(int argc, char** argv) {
    int expect_shared = -1;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--expect-shared") == 0) {
            expect_shared = 1;
        } else if (std::strcmp(argv[i], "--expect-static") == 0) {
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

    const int c_rc = verify_installed_c_abi(expect_shared);
    if (c_rc != 0) {
        std::fprintf(stderr, "External consumer C ABI check failed with code %d\n", c_rc);
        return c_rc;
    }

    gobot::control::BuildInfo info{};
    if (gobot::control::VerifyHandshake(
            gobot::control::ControlProfileRequirements(expect_shared != 0),
            &info) != GOBOT_STATUS_OK) {
        std::fprintf(stderr, "VerifyHandshake failed\n");
        return 20;
    }
    if (info.eigen_world_version != 3U || info.eigen_major_version != 4U ||
        info.eigen_minor_version != 0U) {
        std::fprintf(stderr, "Unexpected Eigen version %u.%u.%u\n",
                     info.eigen_world_version,
                     info.eigen_major_version,
                     info.eigen_minor_version);
        return 21;
    }

    const std::array<double, 9> a_col_major = {
        5.0, 1.0, 0.0,
        1.0, 4.0, 1.0,
        0.0, 1.0, 3.0,
    };
    const std::array<double, 3> b = {6.0, 6.0, 4.0};
    std::array<double, 3> x{};
    if (gobot::control::SolveSpd3x3(a_col_major, b, x) != GOBOT_STATUS_OK) {
        std::fprintf(stderr, "SolveSpd3x3 failed\n");
        return 22;
    }
    for (std::size_t i = 0; i < 3; ++i) {
        if (std::abs(x[i] - 1.0) > 1e-13) {
            std::fprintf(stderr, "SolveSpd3x3 mismatch at %zu: %.17g\n", i, x[i]);
            return 23;
        }
    }

    std::printf(
        "gobot external consumer OK: version=%.*s abi=%u.%u eigen=%u.%u.%u shared=%d\n",
        static_cast<int>(gobot::control::VersionString().size()),
        gobot::control::VersionString().data(),
        info.abi_major,
        info.abi_minor,
        info.eigen_world_version,
        info.eigen_major_version,
        info.eigen_minor_version,
        expect_shared);
    return 0;
}
