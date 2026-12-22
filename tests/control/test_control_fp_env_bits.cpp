/*
 * Architecture-independent unit tests for x86_64 MXCSR/x87 and AArch64 FPCR
 * control-register bitmasks used by CheckThreadFpEnvFast().
 *
 * Ensures AArch64 FEAT_AFP bit definitions (notably FIZ = bit 0, AH = bit 1,
 * distinct from NEP = bit 2) are verified on every host architecture even when
 * CI runs on x86_64.
 *
 * Copyright (c) 2021-2026, RobSimulatorGroup.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <cstdint>
#include <cstdio>

#include "gobot/control/fp_env_bits.hpp"

namespace {

using namespace gobot::control::detail;

/* Compile-time assertions against ARMv8 / FEAT_AFP & x86_64 architectural specs. */
static_assert(kAArch64FpcrFizBit == (1ULL << 0), "AArch64 FPCR.FIZ must be bit 0");
static_assert(kAArch64FpcrAhBit == (1ULL << 1), "AArch64 FPCR.AH must be bit 1");
static_assert(kAArch64FpcrNepBit == (1ULL << 2), "AArch64 FPCR.NEP must be bit 2");
static_assert(kAArch64FpcrRModeMask == (3ULL << 22), "AArch64 FPCR.RMode must be bits 23:22");
static_assert(kAArch64FpcrFzBit == (1ULL << 24), "AArch64 FPCR.FZ must be bit 24");
static_assert(kAArch64FpcrForbiddenMask ==
                  ((3ULL << 22) | (1ULL << 24) | (1ULL << 1) | (1ULL << 0)),
              "AArch64 forbidden mask must cover RMode, FZ, AH, and FIZ");
static_assert((kAArch64FpcrForbiddenMask & kAArch64FpcrNepBit) == 0ULL,
              "FPCR.NEP (bit 2) must not be confused with FIZ (bit 0)");

static_assert(IsAArch64FpcrStrict(0ULL), "Clean FPCR must pass");
static_assert(!IsAArch64FpcrStrict(1ULL << 0), "FPCR.FIZ (bit 0) alone must be rejected");
static_assert(!IsAArch64FpcrStrict(1ULL << 1), "FPCR.AH (bit 1) alone must be rejected");
static_assert(!IsAArch64FpcrStrict(1ULL << 22), "FPCR.RMode RP must be rejected");
static_assert(!IsAArch64FpcrStrict(2ULL << 22), "FPCR.RMode RM must be rejected");
static_assert(!IsAArch64FpcrStrict(3ULL << 22), "FPCR.RMode RZ must be rejected");
static_assert(!IsAArch64FpcrStrict(1ULL << 24), "FPCR.FZ (bit 24) alone must be rejected");
static_assert(IsAArch64FpcrStrict(1ULL << 2), "FPCR.NEP (bit 2) alone must not trigger FIZ");

static_assert(kX86MxcsrForbiddenMask == 0xE040U, "x86 MXCSR forbidden mask must be 0xE040");
static_assert(kX87CwRcMask == 0x0C00U, "x87 CW RC mask must be 0x0C00");
static_assert(IsX86FpControlStrict(0x1F80U, 0x037FU), "Default MXCSR + x87 CW must pass");
static_assert(!IsX86FpControlStrict(0x1F80U | 0x0040U, 0x037FU), "MXCSR DAZ must be rejected");
static_assert(!IsX86FpControlStrict(0x1F80U | 0x8000U, 0x037FU), "MXCSR FTZ must be rejected");
static_assert(!IsX86FpControlStrict(0x1F80U | 0x2000U, 0x037FU), "MXCSR RC must be rejected");
static_assert(!IsX86FpControlStrict(0x1F80U, 0x037FU | 0x0800U), "x87 RC must be rejected");

}  // namespace

#define CHECK(cond, msg)                                                            \
    do {                                                                            \
        if (!(cond)) {                                                              \
            std::fprintf(stderr, "FAIL (%s:%d): %s\n", __FILE__, __LINE__, (msg));  \
            return 1;                                                               \
        }                                                                           \
    } while (false)

int main() {
    /* Exhaustive single-bit sweep over all 64 bits of AArch64 FPCR. */
    for (unsigned bit = 0; bit < 64; ++bit) {
        const std::uint64_t val = 1ULL << bit;
        const bool expected_strict =
            (bit != 0U) && (bit != 1U) && (bit != 22U) && (bit != 23U) && (bit != 24U);
        CHECK(IsAArch64FpcrStrict(val) == expected_strict,
              "AArch64 FPCR single-bit strictness mismatch");
    }

    /* Combined AArch64 cases including independent FIZ + non-forbidden bits. */
    CHECK(!IsAArch64FpcrStrict(kAArch64FpcrFizBit), "Independent FIZ (bit 0) must fail");
    CHECK(!IsAArch64FpcrStrict(kAArch64FpcrFizBit | kAArch64FpcrNepBit),
          "FIZ combined with NEP must fail");
    CHECK(!IsAArch64FpcrStrict(kAArch64FpcrFzBit | kAArch64FpcrFizBit),
          "FZ + FIZ combined must fail");
    CHECK(IsAArch64FpcrStrict(kAArch64FpcrNepBit),
          "NEP (bit 2) alone must not be misclassified as FIZ");

    /* Exhaustive single-bit sweep over x86_64 MXCSR (32 bits) and x87 CW (16 bits). */
    for (unsigned bit = 0; bit < 32; ++bit) {
        const std::uint32_t mxcsr = 1U << bit;
        const bool expected_strict =
            (bit != 6U) && (bit != 13U) && (bit != 14U) && (bit != 15U);
        CHECK(IsX86FpControlStrict(mxcsr, 0x037FU) == expected_strict,
              "x86 MXCSR single-bit strictness mismatch");
    }
    for (unsigned bit = 0; bit < 16; ++bit) {
        const std::uint16_t x87_cw = static_cast<std::uint16_t>(1U << bit);
        const bool expected_strict = (bit != 10U) && (bit != 11U);
        CHECK(IsX86FpControlStrict(0x1F80U, x87_cw) == expected_strict,
              "x87 CW single-bit strictness mismatch");
    }

    return 0;
}
