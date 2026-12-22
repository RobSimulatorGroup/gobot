/*
 * C++20 facade verification test for the Gobot standalone control SDK (v1.0).
 * Copyright (c) 2021-2026, RobSimulatorGroup.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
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

}  // namespace

int main() {
    using namespace gobot::control;

    CHECK(AbiVersion() == kAbiMajor, "ABI major mismatch");
    CHECK(AbiMinorVersion() == kAbiMinor, "ABI minor mismatch");
    CHECK(!VersionString().empty(), "VersionString must not be empty");
    CHECK(StatusString(GOBOT_STATUS_OK) == "OK", "StatusString OK");
    CHECK(StatusString(GOBOT_STATUS_FEATURE_MISMATCH) == "FEATURE_MISMATCH",
          "StatusString FEATURE_MISMATCH");

    const std::uint64_t mask = BuildFeaturesMask();
    CHECK((mask & kFeatureControlF64) != 0ULL, "CONTROL_F64 must be enabled");
    CHECK((mask & (kFeatureMujoco | kFeatureRendering | kFeaturePython | kFeatureCuda |
                   kFeatureEditor)) == 0ULL,
          "forbidden features must be clear in control profile");

#if defined(GOBOT_CONTROL_SHARED)
    constexpr bool kExpectShared = true;
    CHECK((mask & kFeatureSharedLib) != 0ULL, "shared build must set kFeatureSharedLib");
#else
    constexpr bool kExpectShared = false;
    CHECK((mask & kFeatureSharedLib) == 0ULL, "static build must clear kFeatureSharedLib");
#endif
    CHECK((mask & kFeatureAllocCheck) == 0ULL,
          "M1.2 must not advertise kFeatureAllocCheck before M1.3 instrumentation");

    BuildInfo info{};
    CHECK(VerifyHandshake(ControlProfileRequirements(kExpectShared), &info) == GOBOT_STATUS_OK,
          "VerifyHandshake must succeed");
    CHECK(info.abi_major == kAbiMajor && info.abi_minor == kAbiMinor,
          "BuildInfo ABI version mismatch");
    CHECK(info.eigen_world_version == 3U && info.eigen_major_version == 4U &&
              info.eigen_minor_version == 0U,
          "BuildInfo must report pinned Eigen 3.4.0");
    CHECK(info.features_mask == mask, "BuildInfo features_mask mismatch");

    // Solve diagonal + coupled SPD system in f64 via fixed 3x3 API.
    const std::array<double, 9> a_col_major = {
        10.0, 2.0, -1.0,
        2.0, 8.0, 1.5,
        -1.0, 1.5, 6.0,
    };
    const std::array<double, 3> x_true = {0.25, -1.75, 3.125};
    const std::array<double, 3> b = {
        a_col_major[0] * x_true[0] + a_col_major[3] * x_true[1] + a_col_major[6] * x_true[2],
        a_col_major[1] * x_true[0] + a_col_major[4] * x_true[1] + a_col_major[7] * x_true[2],
        a_col_major[2] * x_true[0] + a_col_major[5] * x_true[1] + a_col_major[8] * x_true[2],
    };
    std::array<double, 3> x_out{};
    CHECK(SolveSpd3x3(a_col_major, b, x_out) == GOBOT_STATUS_OK, "SolveSpd3x3 must succeed");
    for (std::size_t i = 0; i < 3; ++i) {
        CHECK(std::abs(x_out[i] - x_true[i]) < 1e-13, "SolveSpd3x3 precision");
    }

    // Solve 15x15 SPD system (Bot joint dimension) using caller-owned aligned workspace.
    WorkspaceLayout layout{};
    CHECK(SpdWorkspaceLayout(15U, layout) == GOBOT_STATUS_OK, "SpdWorkspaceLayout(15)");
    alignas(64) std::array<std::uint8_t, 8192> ws_storage{};
    CHECK(ws_storage.size() >= layout.size_bytes, "storage large enough for dim 15");
    WorkspaceView ws{};
    CHECK(SpdWorkspaceInit(15U, ws_storage.data(), layout.size_bytes, ws) == GOBOT_STATUS_OK,
          "SpdWorkspaceInit(15)");
    std::uint32_t cap = 0U;
    CHECK(SpdWorkspaceCapacity(ws, cap) == GOBOT_STATUS_OK && cap == 15U,
          "SpdWorkspaceCapacity(15)");

    constexpr std::size_t kDim = 15;
    std::vector<double> a15(kDim * kDim, 0.0);
    std::vector<double> x15_true(kDim, 0.0);
    std::vector<double> b15(kDim, 0.0);
    std::vector<double> x15_out(kDim, 0.0);
    for (std::size_t i = 0; i < kDim; ++i) {
        x15_true[i] = 0.2 * static_cast<double>(i) - 1.3;
        a15[i * kDim + i] = 6.0 + 0.25 * static_cast<double>(i);
        if (i + 1 < kDim) {
            a15[(i + 1) * kDim + i] = -0.75;
            a15[i * kDim + (i + 1)] = -0.75;
        }
    }
    for (std::size_t r = 0; r < kDim; ++r) {
        for (std::size_t c = 0; c < kDim; ++c) {
            b15[r] += a15[c * kDim + r] * x15_true[c];
        }
    }
    SpdSolveMetrics metrics{};
    CHECK(SpdSolve(ws, 15U, a15, b15, x15_out, &metrics) == GOBOT_STATUS_OK,
          "SpdSolve(15) must succeed");
    for (std::size_t i = 0; i < kDim; ++i) {
        CHECK(std::abs(x15_out[i] - x15_true[i]) < 1e-12, "SpdSolve(15) precision");
    }
    CHECK(metrics.min_pivot > 1.0 && metrics.max_abs_residual < 1e-12,
          "SpdSolve(15) metrics sanity");

    // Singular matrix must fail closed with NUMERICAL_ERROR.
    const std::array<double, 9> singular = {
        1.0, 1.0, 0.0,
        1.0, 1.0, 0.0,
        0.0, 0.0, 1.0,
    };
    CHECK(SolveSpd3x3(singular, b, x_out) == GOBOT_STATUS_NUMERICAL_ERROR,
          "singular matrix must return NUMERICAL_ERROR");

    // NaN rhs must fail closed with NON_FINITE.
    const std::array<double, 3> b_nan = {
        std::numeric_limits<double>::quiet_NaN(), 0.0, 0.0
    };
    CHECK(SolveSpd3x3(a_col_major, b_nan, x_out) == GOBOT_STATUS_NON_FINITE,
          "NaN rhs must return NON_FINITE");

    // Verify explicit std::fma vs uncontracted multiply-add (-ffp-contract=off).
    const double eps = std::ldexp(1.0, -27);
    const double expected_fma = -std::ldexp(1.0, -54);
    double fma_out = 0.0;
    double sep_out = 1.0;
    CHECK(FmaProbe(1.0 + eps, 1.0 - eps, -1.0, fma_out, sep_out) == GOBOT_STATUS_OK,
          "FmaProbe must succeed");
    CHECK(fma_out == expected_fma, "explicit std::fma must return exact -2^-54");
    CHECK(sep_out == 0.0, "uncontracted (a*b)+c must round to 0.0");

    // Verify subnormals are preserved (no FTZ/DAZ contamination).
    volatile double dmin = std::numeric_limits<double>::min();
    volatile double half = 0.5;
    const double sub = dmin * half;
    CHECK(sub > 0.0 && std::fpclassify(sub) == FP_SUBNORMAL,
          "subnormal arithmetic must not flush to zero");

    return 0;
}
