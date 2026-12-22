/*
 * Gobot standalone control SDK C++20 facade (header-only over pure C ABI v1.0).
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
#include <span>
#include <string_view>

#include "gobot/control/c_api.h"

namespace gobot::control {

using Status = gobot_status_t;
using BuildInfo = gobot_build_info_t;
using HandshakeRequirements = gobot_handshake_requirements_t;
using WorkspaceLayout = gobot_workspace_layout_t;
using WorkspaceView = gobot_workspace_t;
using SpdSolveDesc = gobot_spd_solve_desc_t;
using SpdSolveMetrics = gobot_spd_solve_metrics_t;

inline constexpr std::uint32_t kAbiMajor = GOBOT_CONTROL_ABI_MAJOR;
inline constexpr std::uint32_t kAbiMinor = GOBOT_CONTROL_ABI_MINOR;
inline constexpr std::uint32_t kAbiVersion = GOBOT_CONTROL_ABI_VERSION;
inline constexpr std::uint32_t kMaxSpdDim = GOBOT_CONTROL_MAX_SPD_DIM;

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

[[nodiscard]] inline std::uint32_t AbiMinorVersion() noexcept {
    return gobot_abi_minor_version();
}

[[nodiscard]] inline std::uint64_t BuildFeaturesMask() noexcept {
    return gobot_build_features_mask();
}

[[nodiscard]] inline std::string_view VersionString() noexcept {
    const char* version = gobot_version_string();
    return version != nullptr ? std::string_view{version} : std::string_view{};
}

[[nodiscard]] inline std::string_view StatusString(Status status) noexcept {
    const char* name = gobot_status_string(status);
    return name != nullptr ? std::string_view{name} : std::string_view{"UNKNOWN"};
}

[[nodiscard]] inline BuildInfo MakeBuildInfo() noexcept {
    BuildInfo info = GOBOT_BUILD_INFO_INIT;
    return info;
}

[[nodiscard]] inline HandshakeRequirements ControlProfileRequirements(bool expect_shared) noexcept {
    HandshakeRequirements req = GOBOT_HANDSHAKE_REQUIREMENTS_INIT;
    if (expect_shared) {
        req.required_features |= kFeatureSharedLib;
    } else {
        req.forbidden_features |= kFeatureSharedLib;
    }
    return req;
}

[[nodiscard]] inline Status GetBuildInfo(BuildInfo& out_info) noexcept {
    out_info = MakeBuildInfo();
    return gobot_get_build_info(&out_info);
}

[[nodiscard]] inline Status VerifyHandshake(
    const HandshakeRequirements& req,
    BuildInfo* out_info = nullptr) noexcept {
    if (out_info != nullptr) {
        *out_info = MakeBuildInfo();
    }
    return gobot_verify_handshake(&req, out_info);
}

[[nodiscard]] inline Status VerifyFpEnvironment() noexcept {
    return gobot_verify_fp_environment();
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

[[nodiscard]] inline Status SpdWorkspaceLayout(
    std::uint32_t max_dim,
    WorkspaceLayout& out_layout) noexcept {
    out_layout = GOBOT_WORKSPACE_LAYOUT_INIT;
    return gobot_spd_workspace_layout(max_dim, &out_layout);
}

[[nodiscard]] inline Status SpdWorkspaceInit(
    std::uint32_t max_dim,
    void* buffer,
    std::uint64_t buffer_bytes,
    WorkspaceView& out_workspace) noexcept {
    WorkspaceView ws = GOBOT_WORKSPACE_INIT;
    ws.data = buffer;
    ws.size_bytes = buffer_bytes;
    const Status st = gobot_spd_workspace_init(max_dim, ws);
    if (st == GOBOT_STATUS_OK) {
        out_workspace = ws;
    }
    return st;
}

[[nodiscard]] inline Status SpdWorkspaceCapacity(
    const WorkspaceView& workspace,
    std::uint32_t& out_max_dim) noexcept {
    return gobot_spd_workspace_capacity(&workspace, &out_max_dim);
}

[[nodiscard]] inline Status SpdSolve(
    WorkspaceView& workspace,
    std::uint32_t dim,
    std::span<const double> a_col_major,
    std::span<const double> b,
    std::span<double> x_out,
    SpdSolveMetrics* out_metrics = nullptr) noexcept {
    SpdSolveDesc desc = GOBOT_SPD_SOLVE_DESC_INIT;
    desc.dim = dim;
    desc.a_col_major = a_col_major.data();
    desc.a_len = static_cast<std::uint64_t>(a_col_major.size());
    desc.b = b.data();
    desc.b_len = static_cast<std::uint64_t>(b.size());
    desc.x_out = x_out.data();
    desc.x_len = static_cast<std::uint64_t>(x_out.size());
    if (out_metrics != nullptr) {
        *out_metrics = GOBOT_SPD_SOLVE_METRICS_INIT;
    }
    return gobot_spd_solve(&workspace, &desc, out_metrics);
}

}  // namespace gobot::control

#endif  // GOBOT_CONTROL_SDK_HPP
