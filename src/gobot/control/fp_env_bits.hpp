/*
 * Internal IEEE-754 floating-point control-register bitmasks and predicates.
 *
 * Kept private under `src/gobot/control/` so both `control_sdk.cpp` and
 * architecture-independent unit tests validate the exact same x86_64 MXCSR/x87
 * and AArch64 FPCR bit definitions on every host architecture.
 *
 * Copyright (c) 2021-2026, RobSimulatorGroup.
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef GOBOT_CONTROL_FP_ENV_BITS_HPP
#define GOBOT_CONTROL_FP_ENV_BITS_HPP

#include <cstdint>

namespace gobot::control::detail {

/* x86_64 MXCSR: bit 6 = DAZ (0x0040), bits 14:13 = RC (0x6000), bit 15 = FTZ (0x8000).
 * x87 CW:       bits 11:10 = RC (0x0C00).
 * All forbidden bits must be 0 for strict IEEE-754 FE_TONEAREST with full subnormals. */
inline constexpr std::uint32_t kX86MxcsrDazBit = 1U << 6;
inline constexpr std::uint32_t kX86MxcsrRcMask = 3U << 13;
inline constexpr std::uint32_t kX86MxcsrFtzBit = 1U << 15;
inline constexpr std::uint32_t kX86MxcsrForbiddenMask =
    kX86MxcsrDazBit | kX86MxcsrRcMask | kX86MxcsrFtzBit;
inline constexpr std::uint16_t kX87CwRcMask = 3U << 10;

[[nodiscard]] constexpr bool IsX86FpControlStrict(std::uint32_t mxcsr,
                                                  std::uint16_t x87_cw) noexcept {
    return ((mxcsr & kX86MxcsrForbiddenMask) == 0U) && ((x87_cw & kX87CwRcMask) == 0U);
}

/* AArch64 FPCR (ARMv8 / FEAT_AFP):
 * - bits 23:22 = RMode (0b00 = RN / FE_TONEAREST)
 * - bit 24     = FZ    (Flush-to-zero on output)
 * - bit 1      = AH    (FEAT_AFP Alternate Handling)
 * - bit 0      = FIZ   (FEAT_AFP Flush Inputs to Zero, AArch64 equivalent of DAZ)
 * Note: bit 2 is NEP (Numeric Element Preservation), NOT FIZ. */
inline constexpr std::uint64_t kAArch64FpcrFizBit = 1ULL << 0;
inline constexpr std::uint64_t kAArch64FpcrAhBit = 1ULL << 1;
inline constexpr std::uint64_t kAArch64FpcrNepBit = 1ULL << 2;
inline constexpr std::uint64_t kAArch64FpcrRModeMask = 3ULL << 22;
inline constexpr std::uint64_t kAArch64FpcrFzBit = 1ULL << 24;
inline constexpr std::uint64_t kAArch64FpcrForbiddenMask =
    kAArch64FpcrRModeMask | kAArch64FpcrFzBit | kAArch64FpcrAhBit | kAArch64FpcrFizBit;

[[nodiscard]] constexpr bool IsAArch64FpcrStrict(std::uint64_t fpcr) noexcept {
    return (fpcr & kAArch64FpcrForbiddenMask) == 0ULL;
}

}  // namespace gobot::control::detail

#endif  // GOBOT_CONTROL_FP_ENV_BITS_HPP
