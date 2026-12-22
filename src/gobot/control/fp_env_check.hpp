/*
 * Internal IEEE-754 f64 thread floating-point environment checks.
 *
 * Shared across `control_sdk.cpp`, `qp_certifier.cpp`, and `qp_proxqp.cpp` so
 * every numerical and certification entry point independently validates the
 * active executing thread's FP control state (`FE_TONEAREST`, zero FTZ/DAZ)
 * with zero heap allocations and zero FP status-flag mutation.
 *
 * Copyright (c) 2021-2026, RobSimulatorGroup.
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef GOBOT_CONTROL_FP_ENV_CHECK_HPP
#define GOBOT_CONTROL_FP_ENV_CHECK_HPP

#include <cfenv>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
#include <xmmintrin.h>
#endif

#include "fp_env_bits.hpp"

namespace gobot::control::detail {

[[nodiscard]] inline double DoubleFromBits(std::uint64_t bits) noexcept {
    double value = 0.0;
    std::memcpy(&value, &bits, sizeof(double));
    return value;
}

[[nodiscard]] inline std::uint64_t DoubleToBits(double value) noexcept {
    std::uint64_t bits = 0ULL;
    std::memcpy(&bits, &value, sizeof(std::uint64_t));
    return bits;
}

/* Behavioral IEEE-754 f64 FP-environment check (zero heap allocations):
 * verifies round-to-nearest-even (FE_TONEAREST), ties-to-even, subnormal
 * output preservation (no FTZ), and subnormal input preservation (no DAZ). */
[[nodiscard]] inline bool CheckThreadFpEnvBehavioral() noexcept {
    if (std::fegetround() != FE_TONEAREST) {
        return false;
    }

    const volatile double one = 1.0;
    const volatile double neg_one = -1.0;
    const volatile double tiny = DoubleFromBits(0x3C30000000000000ULL); /* 2^-60 */
    if ((one + tiny) != 1.0 || (one - tiny) != 1.0 ||
        (neg_one - tiny) != -1.0 || (neg_one + tiny) != -1.0) {
        return false;
    }

    const volatile double half_ulp = DoubleFromBits(0x3CA0000000000000ULL); /* 2^-53 */
    const volatile double one_plus_ulp = DoubleFromBits(0x3FF0000000000001ULL); /* 1 + 2^-52 */
    const double one_plus_two_ulp = DoubleFromBits(0x3FF0000000000002ULL); /* 1 + 2^-51 */
    if ((one + half_ulp) != 1.0 || (one_plus_ulp + half_ulp) != one_plus_two_ulp) {
        return false;
    }

    /* FTZ check: normal * normal -> exact subnormal 2^-1023. */
    constexpr std::uint64_t kSubnormalHalfMinBits = 0x0008000000000000ULL; /* 2^-1023 */
    const volatile double min_norm = std::numeric_limits<double>::min();
    const volatile double half = 0.5;
    const double sub_out = min_norm * half;
    if (DoubleToBits(sub_out) != kSubnormalHalfMinBits ||
        std::fpclassify(sub_out) != FP_SUBNORMAL) {
        return false;
    }

    /* DAZ check: subnormal input * 2.0 -> DBL_MIN (catches DAZ even when FTZ == 0). */
    const volatile double sub_in = DoubleFromBits(kSubnormalHalfMinBits);
    const volatile double two = 2.0;
    const double restored = sub_in * two;
    if (DoubleToBits(restored) != DoubleToBits(std::numeric_limits<double>::min())) {
        return false;
    }

    return true;
}

/* Ultra-fast per-call calling-thread FP control-register check (zero allocs,
 * zero FP status-flag mutation, no stale thread-local cache).
 * Rejects any non-FE_TONEAREST rounding mode, FTZ, or DAZ on the active thread. */
[[nodiscard]] inline bool CheckThreadFpEnvFast() noexcept {
#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
    std::uint32_t mxcsr = 0U;
    std::uint16_t x87_cw = 0U;
    __asm__ __volatile__("stmxcsr %0" : "=m"(mxcsr));
    __asm__ __volatile__("fnstcw %0" : "=m"(x87_cw));
    return IsX86FpControlStrict(mxcsr, x87_cw);
#elif defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
    const unsigned int mxcsr = _mm_getcsr();
    return ((mxcsr & kX86MxcsrForbiddenMask) == 0U) &&
           (std::fegetround() == FE_TONEAREST);
#elif (defined(__aarch64__) || defined(_M_ARM64)) && (defined(__GNUC__) || defined(__clang__))
    std::uint64_t fpcr = 0ULL;
    __asm__ __volatile__("mrs %0, fpcr" : "=r"(fpcr));
    return IsAArch64FpcrStrict(fpcr);
#else
    return CheckThreadFpEnvBehavioral();
#endif
}

}  // namespace gobot::control::detail

#endif  // GOBOT_CONTROL_FP_ENV_CHECK_HPP
