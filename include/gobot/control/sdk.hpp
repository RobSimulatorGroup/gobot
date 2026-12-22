/*
 * Gobot standalone control SDK C++ facade (header-only over pure C ABI).
 *
 * Keeps external C++ consumers completely insulated from Gobot's internal
 * vendored Eigen headers and hidden symbols.
 *
 * Copyright (c) 2021-2026, RobSimulatorGroup.
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef GOBOT_CONTROL_SDK_HPP
#define GOBOT_CONTROL_SDK_HPP

#include <array>
#include <cstdint>
#include <string_view>

#include "gobot/control/c_api.h"

namespace gobot::control {

using Status = gobot_status_t;
using BuildInfo = gobot_build_info_t;

inline constexpr std::uint32_t kAbiVersion = GOBOT_CONTROL_ABI_VERSION;
inline constexpr std::uint64_t kFeatureControlF64 = GOBOT_FEATURE_CONTROL_F64;
inline constexpr std::uint64_t kFeatureMujoco = GOBOT_FEATURE_MUJOCO;
inline constexpr std::uint64_t kFeatureRendering = GOBOT_FEATURE_RENDERING;
inline constexpr std::uint64_t kFeaturePython = GOBOT_FEATURE_PYTHON;
inline constexpr std::uint64_t kFeatureCuda = GOBOT_FEATURE_CUDA;
inline constexpr std::uint64_t kFeatureEditor = GOBOT_FEATURE_EDITOR;
inline constexpr std::uint64_t kFeatureAllocCheck = GOBOT_FEATURE_ALLOC_CHECK;
inline constexpr std::uint64_t kFeatureSharedLib = GOBOT_FEATURE_SHARED_LIB;

[[nodiscard]] inline std::uint32_t AbiVersion() noexcept {
    return gobot_abi_version();
}

[[nodiscard]] inline std::uint64_t BuildFeaturesMask() noexcept {
    return gobot_build_features_mask();
}

[[nodiscard]] inline std::string_view VersionString() noexcept {
    const char* version = gobot_version_string();
    return version != nullptr ? std::string_view{version} : std::string_view{};
}

[[nodiscard]] inline Status GetBuildInfo(BuildInfo& out_info) noexcept {
    return gobot_get_build_info(&out_info);
}

[[nodiscard]] inline Status SolveSpd3x3(
    const std::array<double, 9>& a_col_major,
    const std::array<double, 3>& b,
    std::array<double, 3>& x_out) noexcept {
    return gobot_control_solve_spd_3x3(a_col_major.data(), b.data(), x_out.data());
}

[[nodiscard]] inline Status FmaProbe(
    double a,
    double b,
    double c,
    double& fma_out,
    double& separated_out) noexcept {
    return gobot_control_fma_probe(a, b, c, &fma_out, &separated_out);
}

}  // namespace gobot::control

#endif  // GOBOT_CONTROL_SDK_HPP
