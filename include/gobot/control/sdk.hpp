/*
 * Gobot standalone control SDK C++20 facade (header-only over pure C ABI v1.2).
 *
 * Keeps external C++ consumers completely insulated from Gobot's internal
 * vendored Eigen, ProxSuite, and private `gobot_coal_rt` headers and symbols.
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
using QpStatus = gobot_qp_status_t;
using QpBackendStatus = gobot_qp_backend_status_t;
using BuildInfo = gobot_build_info_t;
using HandshakeRequirements = gobot_handshake_requirements_t;
using WorkspaceLayout = gobot_workspace_layout_t;
using WorkspaceView = gobot_workspace_t;
using SpdSolveDesc = gobot_spd_solve_desc_t;
using SpdSolveMetrics = gobot_spd_solve_metrics_t;
using QpSettings = gobot_qp_settings_t;
using QpProblem = gobot_qp_problem_t;
using QpDualView = gobot_qp_dual_view_t;
using QpKktMetrics = gobot_qp_kkt_metrics_t;
using QpSolution = gobot_qp_solution_t;
using AllocCounts = gobot_alloc_counts_t;
using CollisionShapeKind = gobot_collision_shape_kind_t;
using CollisionQueryStatus = gobot_collision_query_status_t;
using CollisionStopReason = gobot_collision_stop_reason_t;
using Transform3 = gobot_transform_t;
using Aabb3 = gobot_aabb_t;
using CollisionLocalBounds = gobot_collision_local_bounds_t;
using CollisionHalfspaceWorld = gobot_collision_halfspace_world_t;
using CollisionSolverConfig = gobot_collision_solver_config_t;
using CollisionQueryOptions = gobot_collision_query_options_t;
using CollisionDistanceResult = gobot_collision_distance_result_t;
using CollisionPairIndex = gobot_collision_pair_index_t;
using CollisionBroadPhaseResult = gobot_collision_broad_phase_result_t;
using CollisionBatchQuery = gobot_collision_batch_query_t;
using CollisionWitnessContext = gobot_collision_witness_context_t;

inline constexpr std::uint32_t kAbiMajor = GOBOT_CONTROL_ABI_MAJOR;
inline constexpr std::uint32_t kAbiMinor = GOBOT_CONTROL_ABI_MINOR;
inline constexpr std::uint32_t kAbiVersion = GOBOT_CONTROL_ABI_VERSION;
inline constexpr std::uint32_t kMaxSpdDim = GOBOT_CONTROL_MAX_SPD_DIM;
inline constexpr std::uint32_t kQpMaxVars = GOBOT_QP_MAX_VARS;
inline constexpr std::uint32_t kQpMaxEq = GOBOT_QP_MAX_EQ;
inline constexpr std::uint32_t kQpMaxIneq = GOBOT_QP_MAX_INEQ;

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

[[nodiscard]] inline std::string_view QpStatusString(QpStatus status) noexcept {
    const char* name = gobot_qp_status_string(status);
    return name != nullptr ? std::string_view{name} : std::string_view{"UNKNOWN"};
}

[[nodiscard]] inline std::string_view QpBackendStatusString(QpBackendStatus status) noexcept {
    const char* name = gobot_qp_backend_status_string(status);
    return name != nullptr ? std::string_view{name} : std::string_view{"UNKNOWN"};
}

[[nodiscard]] inline BuildInfo MakeBuildInfo() noexcept {
    BuildInfo info = GOBOT_BUILD_INFO_INIT;
    return info;
}

[[nodiscard]] inline HandshakeRequirements ControlProfileRequirements(
    bool expect_shared,
    bool expect_alloc_check = false) noexcept {
    HandshakeRequirements req = GOBOT_HANDSHAKE_REQUIREMENTS_INIT;
    if (expect_shared) {
        req.required_features |= kFeatureSharedLib;
    } else {
        req.forbidden_features |= kFeatureSharedLib;
    }
    if (expect_alloc_check) {
        req.required_features |= kFeatureAllocCheck;
    } else {
        req.forbidden_features |= kFeatureAllocCheck;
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

[[nodiscard]] inline QpSettings DefaultQpSettings() noexcept {
    QpSettings s = GOBOT_QP_SETTINGS_INIT;
    return s;
}

[[nodiscard]] inline Status QpValidate(
    const QpProblem& problem,
    const QpSettings& settings,
    bool& out_is_valid,
    QpStatus& out_reject_status) noexcept {
    std::uint32_t valid_u32 = 0U;
    QpStatus reject = GOBOT_QP_STATUS_NUMERICAL_ERROR;
    const Status st = gobot_qp_validate(&problem, &settings, &valid_u32, &reject);
    if (st == GOBOT_STATUS_OK) {
        out_is_valid = (valid_u32 != 0U);
        out_reject_status = reject;
    }
    return st;
}

[[nodiscard]] inline Status QpEvaluateKkt(
    const QpProblem& problem,
    std::span<const double> x,
    const QpDualView& duals,
    QpKktMetrics& out_kkt) noexcept {
    out_kkt = GOBOT_QP_KKT_METRICS_INIT;
    return gobot_qp_evaluate_kkt(
        &problem, x.data(), static_cast<std::uint64_t>(x.size()), &duals, &out_kkt);
}

[[nodiscard]] inline Status QpKktSatisfiesOptimal(
    const QpKktMetrics& kkt,
    const QpProblem& problem,
    std::span<const double> x,
    const QpSettings& settings,
    bool& out_satisfies) noexcept {
    std::uint32_t ok_u32 = 0U;
    const Status st = gobot_qp_kkt_satisfies_optimal(
        &kkt, &problem, x.data(), static_cast<std::uint64_t>(x.size()), &settings, &ok_u32);
    if (st == GOBOT_STATUS_OK) {
        out_satisfies = (ok_u32 != 0U);
    }
    return st;
}

[[nodiscard]] inline Status QpVerifyFarkas(
    const QpProblem& problem,
    const QpDualView& duals,
    bool& out_certified) noexcept {
    std::uint32_t cert_u32 = 0U;
    const Status st = gobot_qp_verify_farkas(&problem, &duals, &cert_u32);
    if (st == GOBOT_STATUS_OK) {
        out_certified = (cert_u32 != 0U);
    }
    return st;
}

/* RAII move-only owner for `gobot_qp_solver_t*` (no copy, no hidden threads). */
class ProxQpSolver final {
  public:
    ProxQpSolver() noexcept = default;
    ~ProxQpSolver() noexcept { Destroy(); }

    ProxQpSolver(const ProxQpSolver&) = delete;
    ProxQpSolver& operator=(const ProxQpSolver&) = delete;

    ProxQpSolver(ProxQpSolver&& other) noexcept : handle_(other.handle_) {
        other.handle_ = nullptr;
    }
    ProxQpSolver& operator=(ProxQpSolver&& other) noexcept {
        if (this != &other) {
            Destroy();
            handle_ = other.handle_;
            other.handle_ = nullptr;
        }
        return *this;
    }

    [[nodiscard]] static Status Create(
        std::uint32_t cap_n,
        std::uint32_t cap_eq,
        std::uint32_t cap_ineq,
        bool warm_start,
        ProxQpSolver& out_solver) noexcept {
        gobot_qp_solver_t* raw = nullptr;
        const Status st = gobot_qp_solver_create(
            cap_n, cap_eq, cap_ineq, warm_start ? 1U : 0U, &raw);
        if (st == GOBOT_STATUS_OK) {
            out_solver.Destroy();
            out_solver.handle_ = raw;
        }
        return st;
    }

    [[nodiscard]] bool IsValid() const noexcept { return handle_ != nullptr; }

    [[nodiscard]] Status Reset() noexcept { return gobot_qp_solver_reset(handle_); }

    [[nodiscard]] Status Capacity(
        std::uint32_t& out_cap_n,
        std::uint32_t& out_cap_eq,
        std::uint32_t& out_cap_ineq,
        bool& out_warm_start) const noexcept {
        std::uint32_t ws = 0U;
        const Status st = gobot_qp_solver_capacity(
            handle_, &out_cap_n, &out_cap_eq, &out_cap_ineq, &ws);
        if (st == GOBOT_STATUS_OK) {
            out_warm_start = (ws != 0U);
        }
        return st;
    }

    [[nodiscard]] Status Solve(
        const QpProblem& problem,
        const QpSettings& settings,
        QpSolution& out_solution) noexcept {
        out_solution.struct_size = static_cast<std::uint32_t>(sizeof(QpSolution));
        return gobot_qp_solver_solve(handle_, &problem, &settings, &out_solution);
    }

  private:
    void Destroy() noexcept {
        if (handle_ != nullptr) {
            gobot_qp_solver_destroy(handle_);
            handle_ = nullptr;
        }
    }

    gobot_qp_solver_t* handle_ = nullptr;
};

[[nodiscard]] inline bool AllocCheckIsEnabled() noexcept {
    return gobot_alloc_check_is_enabled() != 0U;
}

[[nodiscard]] inline std::string_view CollisionShapeKindString(CollisionShapeKind kind) noexcept {
    const char* name = gobot_collision_shape_kind_string(kind);
    return name != nullptr ? std::string_view{name} : std::string_view{"UNKNOWN"};
}

[[nodiscard]] inline std::string_view CollisionQueryStatusString(
    CollisionQueryStatus status) noexcept {
    const char* name = gobot_collision_query_status_string(status);
    return name != nullptr ? std::string_view{name} : std::string_view{"UNKNOWN"};
}

[[nodiscard]] inline std::string_view CollisionStopReasonString(
    CollisionStopReason reason) noexcept {
    const char* name = gobot_collision_stop_reason_string(reason);
    return name != nullptr ? std::string_view{name} : std::string_view{"UNKNOWN"};
}

[[nodiscard]] inline Transform3 MakeIdentityTransform() noexcept {
    Transform3 tf = GOBOT_TRANSFORM_IDENTITY_INIT;
    return tf;
}

[[nodiscard]] inline CollisionSolverConfig DefaultCollisionSolverConfig() noexcept {
    CollisionSolverConfig cfg = GOBOT_COLLISION_SOLVER_CONFIG_INIT;
    return cfg;
}

[[nodiscard]] inline CollisionQueryOptions DefaultCollisionQueryOptions() noexcept {
    CollisionQueryOptions opt = GOBOT_COLLISION_QUERY_OPTIONS_INIT;
    return opt;
}

/* RAII move-only owner for immutable `gobot_collision_shape_t*`. */
class CollisionShape final {
  public:
    CollisionShape() noexcept = default;
    ~CollisionShape() noexcept { Destroy(); }

    CollisionShape(const CollisionShape&) = delete;
    CollisionShape& operator=(const CollisionShape&) = delete;

    CollisionShape(CollisionShape&& other) noexcept : handle_(other.handle_) {
        other.handle_ = nullptr;
    }
    CollisionShape& operator=(CollisionShape&& other) noexcept {
        if (this != &other) {
            Destroy();
            handle_ = other.handle_;
            other.handle_ = nullptr;
        }
        return *this;
    }

    [[nodiscard]] static Status CreateSphere(double radius, CollisionShape& out) noexcept {
        gobot_collision_shape_t* raw = nullptr;
        const Status st = gobot_collision_shape_create_sphere(radius, &raw);
        if (st == GOBOT_STATUS_OK) {
            out.Adopt(raw);
        }
        return st;
    }

    [[nodiscard]] static Status CreateCapsule(
        double radius,
        double half_length,
        CollisionShape& out) noexcept {
        gobot_collision_shape_t* raw = nullptr;
        const Status st = gobot_collision_shape_create_capsule(radius, half_length, &raw);
        if (st == GOBOT_STATUS_OK) {
            out.Adopt(raw);
        }
        return st;
    }

    [[nodiscard]] static Status CreateBox(
        double hx,
        double hy,
        double hz,
        CollisionShape& out) noexcept {
        gobot_collision_shape_t* raw = nullptr;
        const Status st = gobot_collision_shape_create_box(hx, hy, hz, &raw);
        if (st == GOBOT_STATUS_OK) {
            out.Adopt(raw);
        }
        return st;
    }

    [[nodiscard]] static Status CreateCylinder(
        double radius,
        double half_length,
        CollisionShape& out) noexcept {
        gobot_collision_shape_t* raw = nullptr;
        const Status st = gobot_collision_shape_create_cylinder(radius, half_length, &raw);
        if (st == GOBOT_STATUS_OK) {
            out.Adopt(raw);
        }
        return st;
    }

    [[nodiscard]] static Status CreateEllipsoid(
        double rx,
        double ry,
        double rz,
        CollisionShape& out) noexcept {
        gobot_collision_shape_t* raw = nullptr;
        const Status st = gobot_collision_shape_create_ellipsoid(rx, ry, rz, &raw);
        if (st == GOBOT_STATUS_OK) {
            out.Adopt(raw);
        }
        return st;
    }

    [[nodiscard]] static Status CreateHalfspace(
        const std::array<double, 3>& normal,
        double offset,
        CollisionShape& out) noexcept {
        gobot_collision_shape_t* raw = nullptr;
        const Status st = gobot_collision_shape_create_halfspace(normal.data(), offset, &raw);
        if (st == GOBOT_STATUS_OK) {
            out.Adopt(raw);
        }
        return st;
    }

    [[nodiscard]] static Status CreateConvex(
        std::span<const double> points_xyz,
        double swept_sphere_radius,
        CollisionShape& out) noexcept {
        if ((points_xyz.size() % 3U) != 0U) {
            return GOBOT_STATUS_DIMENSION_MISMATCH;
        }
        gobot_collision_shape_t* raw = nullptr;
        const Status st = gobot_collision_shape_create_convex(
            points_xyz.data(),
            static_cast<std::uint64_t>(points_xyz.size() / 3U),
            swept_sphere_radius,
            &raw);
        if (st == GOBOT_STATUS_OK) {
            out.Adopt(raw);
        }
        return st;
    }

    [[nodiscard]] bool IsValid() const noexcept { return handle_ != nullptr; }
    [[nodiscard]] const gobot_collision_shape_t* Raw() const noexcept { return handle_; }

    [[nodiscard]] Status Kind(CollisionShapeKind& out_kind) const noexcept {
        return gobot_collision_shape_kind(handle_, &out_kind);
    }

    [[nodiscard]] Status ConvexVertexCount(std::uint64_t& out_count) const noexcept {
        return gobot_collision_shape_convex_vertex_count(handle_, &out_count);
    }

    [[nodiscard]] Status LocalBounds(CollisionLocalBounds& out_bounds) const noexcept {
        CollisionLocalBounds tmp = GOBOT_COLLISION_LOCAL_BOUNDS_INIT;
        const Status st = gobot_collision_shape_local_bounds(handle_, &tmp);
        if (st == GOBOT_STATUS_OK) {
            out_bounds = tmp;
        }
        return st;
    }

    [[nodiscard]] Status TransformAabb(const Transform3& tf, Aabb3& out_aabb) const noexcept {
        Aabb3 tmp = GOBOT_AABB_INIT;
        const Status st = gobot_collision_transform_aabb(handle_, &tf, &tmp);
        if (st == GOBOT_STATUS_OK) {
            out_aabb = tmp;
        }
        return st;
    }

    [[nodiscard]] Status TransformHalfspace(
        const Transform3& tf,
        CollisionHalfspaceWorld& out_halfspace) const noexcept {
        CollisionHalfspaceWorld tmp = GOBOT_COLLISION_HALFSPACE_WORLD_INIT;
        const Status st = gobot_collision_transform_halfspace(handle_, &tf, &tmp);
        if (st == GOBOT_STATUS_OK) {
            out_halfspace = tmp;
        }
        return st;
    }

    [[nodiscard]] Status PrepareWitnessContext(
        const Transform3& tf,
        const std::array<double, 3>& outward_normal_base,
        const std::array<double, 3>& witness_base,
        CollisionWitnessContext& out_ctx) const noexcept {
        CollisionWitnessContext tmp = GOBOT_COLLISION_WITNESS_CONTEXT_INIT;
        const Status st = gobot_collision_prepare_witness_context(
            handle_, &tf, outward_normal_base.data(), witness_base.data(), &tmp);
        if (st == GOBOT_STATUS_OK) {
            out_ctx = tmp;
        }
        return st;
    }

    [[nodiscard]] Status WitnessOverhangSlopes(
        const CollisionWitnessContext& ctx,
        const Transform3& tf,
        const std::array<double, 3>& tangent_dir_base,
        double cap_angle_rad,
        double& out_slope_pos,
        double& out_slope_neg) const noexcept {
        return gobot_collision_witness_overhang_slopes(
            handle_, &ctx, &tf, tangent_dir_base.data(), cap_angle_rad,
            &out_slope_pos, &out_slope_neg);
    }

    [[nodiscard]] Status WitnessSlopesBatch(
        const CollisionWitnessContext& ctx,
        const Transform3& tf,
        std::span<const double> tangent_dirs_base_xyz,
        std::span<const double> cap_angles_rad,
        std::span<double> out_slopes_pos,
        std::span<double> out_slopes_neg) const noexcept {
        const std::size_t n = cap_angles_rad.size();
        if (tangent_dirs_base_xyz.size() != n * 3U ||
            out_slopes_pos.size() != n ||
            out_slopes_neg.size() != n) {
            return GOBOT_STATUS_DIMENSION_MISMATCH;
        }
        return gobot_collision_witness_slopes_batch(
            handle_, &ctx, &tf, tangent_dirs_base_xyz.data(), cap_angles_rad.data(),
            static_cast<std::uint64_t>(n), out_slopes_pos.data(), out_slopes_neg.data());
    }

  private:
    void Adopt(gobot_collision_shape_t* raw) noexcept {
        Destroy();
        handle_ = raw;
    }

    void Destroy() noexcept {
        if (handle_ != nullptr) {
            gobot_collision_shape_destroy(handle_);
            handle_ = nullptr;
        }
    }

    gobot_collision_shape_t* handle_ = nullptr;
};

/* RAII move-only owner for pre-allocated `gobot_collision_solver_t*`. */
class CollisionSolver final {
  public:
    CollisionSolver() noexcept = default;
    ~CollisionSolver() noexcept { Destroy(); }

    CollisionSolver(const CollisionSolver&) = delete;
    CollisionSolver& operator=(const CollisionSolver&) = delete;

    CollisionSolver(CollisionSolver&& other) noexcept : handle_(other.handle_) {
        other.handle_ = nullptr;
    }
    CollisionSolver& operator=(CollisionSolver&& other) noexcept {
        if (this != &other) {
            Destroy();
            handle_ = other.handle_;
            other.handle_ = nullptr;
        }
        return *this;
    }

    [[nodiscard]] static Status Create(CollisionSolver& out) noexcept {
        gobot_collision_solver_t* raw = nullptr;
        const Status st = gobot_collision_solver_create(nullptr, &raw);
        if (st == GOBOT_STATUS_OK) {
            out.Destroy();
            out.handle_ = raw;
        }
        return st;
    }

    [[nodiscard]] static Status Create(
        const CollisionSolverConfig& config,
        CollisionSolver& out) noexcept {
        gobot_collision_solver_t* raw = nullptr;
        const Status st = gobot_collision_solver_create(&config, &raw);
        if (st == GOBOT_STATUS_OK) {
            out.Destroy();
            out.handle_ = raw;
        }
        return st;
    }

    [[nodiscard]] bool IsValid() const noexcept { return handle_ != nullptr; }

    [[nodiscard]] Status Config(CollisionSolverConfig& out_cfg) const noexcept {
        CollisionSolverConfig tmp = GOBOT_COLLISION_SOLVER_CONFIG_INIT;
        const Status st = gobot_collision_solver_config(handle_, &tmp);
        if (st == GOBOT_STATUS_OK) {
            out_cfg = tmp;
        }
        return st;
    }

    [[nodiscard]] Status Distance(
        const CollisionShape& shape_a,
        const Transform3& tf_a,
        const CollisionShape& shape_b,
        const Transform3& tf_b,
        CollisionDistanceResult& out_result,
        const CollisionQueryOptions* options = nullptr) noexcept {
        CollisionDistanceResult tmp = GOBOT_COLLISION_DISTANCE_RESULT_INIT;
        const Status st = gobot_collision_distance(
            handle_, shape_a.Raw(), &tf_a, shape_b.Raw(), &tf_b, options, &tmp);
        if (st == GOBOT_STATUS_OK) {
            out_result = tmp;
        }
        return st;
    }

    [[nodiscard]] Status DistanceBatch(
        std::span<const gobot_collision_shape_t* const> shapes,
        std::span<const Transform3> transforms,
        std::span<const CollisionBatchQuery> queries,
        std::span<CollisionDistanceResult> out_results) noexcept {
        if (shapes.size() != transforms.size() || queries.size() != out_results.size()) {
            return GOBOT_STATUS_DIMENSION_MISMATCH;
        }
        for (auto& res : out_results) {
            res.struct_size = static_cast<std::uint32_t>(sizeof(CollisionDistanceResult));
        }
        return gobot_collision_distance_batch(
            handle_,
            shapes.data(),
            transforms.data(),
            static_cast<std::uint64_t>(shapes.size()),
            queries.data(),
            static_cast<std::uint64_t>(queries.size()),
            out_results.data());
    }

  private:
    void Destroy() noexcept {
        if (handle_ != nullptr) {
            gobot_collision_solver_destroy(handle_);
            handle_ = nullptr;
        }
    }

    gobot_collision_solver_t* handle_ = nullptr;
};

[[nodiscard]] inline Status CollisionBroadPhaseLowerBound(
    const CollisionShape& shape_a,
    const Transform3& tf_a,
    const CollisionShape& shape_b,
    const Transform3& tf_b,
    CollisionBroadPhaseResult& out_result) noexcept {
    CollisionBroadPhaseResult tmp = GOBOT_COLLISION_BROAD_PHASE_RESULT_INIT;
    const Status st = gobot_collision_broad_phase_lower_bound(
        shape_a.Raw(), &tf_a, shape_b.Raw(), &tf_b, &tmp);
    if (st == GOBOT_STATUS_OK) {
        out_result = tmp;
    }
    return st;
}

[[nodiscard]] inline Status CollisionTransformAabbs(
    std::span<const gobot_collision_shape_t* const> shapes,
    std::span<const Transform3> transforms,
    std::span<Aabb3> out_aabbs) noexcept {
    if (shapes.size() != transforms.size() || shapes.size() != out_aabbs.size()) {
        return GOBOT_STATUS_DIMENSION_MISMATCH;
    }
    for (auto& box : out_aabbs) {
        box.struct_size = static_cast<std::uint32_t>(sizeof(Aabb3));
    }
    return gobot_collision_transform_aabbs(
        shapes.data(), transforms.data(), static_cast<std::uint64_t>(shapes.size()),
        out_aabbs.data());
}

[[nodiscard]] inline Status CollisionBroadPhaseBatch(
    std::span<const gobot_collision_shape_t* const> shapes,
    std::span<const Transform3> transforms,
    std::span<const CollisionPairIndex> pairs,
    std::span<CollisionBroadPhaseResult> out_results) noexcept {
    if (shapes.size() != transforms.size() || pairs.size() != out_results.size()) {
        return GOBOT_STATUS_DIMENSION_MISMATCH;
    }
    for (auto& res : out_results) {
        res.struct_size = static_cast<std::uint32_t>(sizeof(CollisionBroadPhaseResult));
    }
    return gobot_collision_broad_phase_batch(
        shapes.data(),
        transforms.data(),
        static_cast<std::uint64_t>(shapes.size()),
        pairs.data(),
        static_cast<std::uint64_t>(pairs.size()),
        out_results.data());
}

}  // namespace gobot::control

#endif  // GOBOT_CONTROL_SDK_HPP
