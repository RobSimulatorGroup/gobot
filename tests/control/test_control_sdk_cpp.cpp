/*
 * C++20 facade verification test for the Gobot standalone control SDK (v1.0).
 * Copyright (c) 2021-2026, RobSimulatorGroup.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <array>
#include <atomic>
#include <cfenv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <thread>
#include <vector>

#include "gobot/control/sdk.hpp"

namespace {

inline double DoubleFromBits(std::uint64_t bits) noexcept {
    double v = 0.0;
    std::memcpy(&v, &bits, sizeof(double));
    return v;
}

inline std::uint64_t DoubleToBits(double v) noexcept {
    std::uint64_t bits = 0ULL;
    std::memcpy(&bits, &v, sizeof(std::uint64_t));
    return bits;
}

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
    CHECK(StatusString(GOBOT_STATUS_FP_ENV_ERROR) == "FP_ENV_ERROR",
          "StatusString FP_ENV_ERROR");
    CHECK(VerifyFpEnvironment() == GOBOT_STATUS_OK,
          "VerifyFpEnvironment must succeed on clean main thread");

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
    const bool alloc_check_on = AllocCheckIsEnabled();
    if (alloc_check_on) {
        CHECK((mask & kFeatureAllocCheck) != 0ULL,
              "ALLOC_CHECK=ON build must set kFeatureAllocCheck");
    } else {
        CHECK((mask & kFeatureAllocCheck) == 0ULL,
              "ALLOC_CHECK=OFF build must clear kFeatureAllocCheck");
    }

    BuildInfo info{};
    CHECK(VerifyHandshake(ControlProfileRequirements(kExpectShared, alloc_check_on), &info) ==
              GOBOT_STATUS_OK,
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

    // Cross-thread FP-environment guard regression:
    // Main thread initializes `ws`; worker thread corrupts rounding / FTZ / DAZ
    // and attempts to solve 4 * x = 2^-1023 and 3x3 SPD. Every call must fail
    // closed with GOBOT_STATUS_FP_ENV_ERROR, then succeed once restored.
    std::atomic<int> worker_rc{0};
    std::thread worker([&]() {
        const std::array<double, 1> a1 = {4.0};
        const std::array<double, 1> b1 = {DoubleFromBits(0x0008000000000000ULL)};  // 2^-1023
        const std::uint64_t expected_x1_bits = 0x0002000000000000ULL;              // 2^-1025
        alignas(64) std::array<std::uint8_t, 8192> worker_ws_buf{};
        WorkspaceView worker_ws{};

        auto expect_fp_rejected = [&]() -> bool {
            if (VerifyFpEnvironment() != GOBOT_STATUS_FP_ENV_ERROR) {
                return false;
            }
            std::array<double, 3> x3_guard = {1.0, 2.0, 3.0};
            if (SolveSpd3x3(a_col_major, b, x3_guard) != GOBOT_STATUS_FP_ENV_ERROR ||
                x3_guard[0] != 1.0 || x3_guard[2] != 3.0) {
                return false;
            }
            if (SpdWorkspaceInit(15U, worker_ws_buf.data(), layout.size_bytes, worker_ws) !=
                GOBOT_STATUS_FP_ENV_ERROR) {
                return false;
            }
            std::array<double, 1> x1_guard = {-99.0};
            SpdSolveMetrics m{};
            if (SpdSolve(ws, 1U, a1, b1, x1_guard, &m) != GOBOT_STATUS_FP_ENV_ERROR ||
                x1_guard[0] != -99.0) {
                return false;
            }
            return true;
        };

        auto expect_clean_solve = [&]() -> bool {
            if (VerifyFpEnvironment() != GOBOT_STATUS_OK) {
                return false;
            }
            std::array<double, 1> x1_out = {0.0};
            SpdSolveMetrics m{};
            if (SpdSolve(ws, 1U, a1, b1, x1_out, &m) != GOBOT_STATUS_OK) {
                return false;
            }
            return DoubleToBits(x1_out[0]) == expected_x1_bits && m.max_abs_residual == 0.0;
        };

        if (!expect_clean_solve()) {
            worker_rc.store(10);
            return;
        }

        // 1. Non-default rounding modes via std::fesetround.
        const int orig_round = std::fegetround();
        for (const int mode : {FE_UPWARD, FE_DOWNWARD, FE_TOWARDZERO}) {
            if (std::fesetround(mode) != 0) {
                worker_rc.store(11);
                return;
            }
            const bool rejected = expect_fp_rejected();
            std::fesetround(orig_round);
            if (!rejected || !expect_clean_solve()) {
                worker_rc.store(12);
                return;
            }
        }

#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
        // 2. x86_64 MXCSR FTZ-only, DAZ-only, FTZ+DAZ, and direct MXCSR RC corruption.
        std::uint32_t orig_mxcsr = 0U;
        __asm__ __volatile__("stmxcsr %0" : "=m"(orig_mxcsr));
        for (const std::uint32_t bad_bits : {0x8000U, 0x0040U, 0x8040U, 0x2000U, 0x4000U, 0x6000U}) {
            const std::uint32_t poisoned = (orig_mxcsr & ~0xE040U) | bad_bits;
            __asm__ __volatile__("ldmxcsr %0" : : "m"(poisoned));
            const bool rejected = expect_fp_rejected();
            __asm__ __volatile__("ldmxcsr %0" : : "m"(orig_mxcsr));
            if (!rejected || !expect_clean_solve()) {
                worker_rc.store(13);
                return;
            }
        }

        // 3. x87-only rounding control mutation without touching MXCSR.
        std::uint16_t orig_x87 = 0U;
        __asm__ __volatile__("fnstcw %0" : "=m"(orig_x87));
        const std::uint16_t poisoned_x87 = static_cast<std::uint16_t>((orig_x87 & ~0x0C00U) | 0x0800U);
        __asm__ __volatile__("fldcw %0" : : "m"(poisoned_x87));
        const bool x87_rejected = expect_fp_rejected();
        __asm__ __volatile__("fldcw %0" : : "m"(orig_x87));
        if (!x87_rejected || !expect_clean_solve()) {
            worker_rc.store(14);
            return;
        }
#elif (defined(__aarch64__) || defined(_M_ARM64)) && (defined(__GNUC__) || defined(__clang__))
        constexpr std::uint64_t kFpcrFiz = 1ULL << 0;
        constexpr std::uint64_t kFpcrAh = 1ULL << 1;
        constexpr std::uint64_t kFpcrRModeMask = 3ULL << 22;
        constexpr std::uint64_t kFpcrFz = 1ULL << 24;
        constexpr std::uint64_t kFpcrForbidden = kFpcrRModeMask | kFpcrFz | kFpcrAh | kFpcrFiz;

        std::uint64_t orig_fpcr = 0ULL;
        __asm__ __volatile__("mrs %0, fpcr" : "=r"(orig_fpcr));
        for (const std::uint64_t bad_bits : {kFpcrFz, 1ULL << 22, 2ULL << 22, 3ULL << 22}) {
            const std::uint64_t poisoned = (orig_fpcr & ~kFpcrForbidden) | bad_bits;
            __asm__ __volatile__("msr fpcr, %0" : : "r"(poisoned));
            const bool rejected = expect_fp_rejected();
            __asm__ __volatile__("msr fpcr, %0" : : "r"(orig_fpcr));
            if (!rejected || !expect_clean_solve()) {
                worker_rc.store(15);
                return;
            }
        }

        // FEAT_AFP bits (FIZ = bit 0, AH = bit 1) are RES0 on pre-v8.7 cores;
        // verify independent rejection whenever hardware latches the bit.
        for (const std::uint64_t afp_bit : {kFpcrFiz, kFpcrAh}) {
            const std::uint64_t poisoned = (orig_fpcr & ~kFpcrForbidden) | afp_bit;
            __asm__ __volatile__("msr fpcr, %0" : : "r"(poisoned));
            std::uint64_t readback = 0ULL;
            __asm__ __volatile__("mrs %0, fpcr" : "=r"(readback));
            const bool latched = (readback & afp_bit) != 0ULL;
            const bool rejected = !latched || expect_fp_rejected();
            __asm__ __volatile__("msr fpcr, %0" : : "r"(orig_fpcr));
            if (!rejected || (latched && !expect_clean_solve())) {
                worker_rc.store(16);
                return;
            }
        }
#endif
    });
    worker.join();
    CHECK(worker_rc.load() == 0, "cross-thread FP-environment worker regression failed");

    return 0;
}
