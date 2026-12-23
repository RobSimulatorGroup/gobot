//! Private raw C ABI bindings matching `include/gobot/control/c_api.h` (v1.2).
//!
//! This module is intentionally private to the `gobot` crate so external Rust
//! consumers interact solely through the safe Rust API surface.

use core::ffi::{c_char, c_void};
use core::mem::{align_of, offset_of, size_of};

pub(crate) const GOBOT_CONTROL_ABI_MAJOR: u32 = 1;
pub(crate) const GOBOT_CONTROL_ABI_MINOR: u32 = 3;
pub(crate) const GOBOT_CONTROL_MAX_SPD_DIM: u32 = 64;

pub(crate) const GOBOT_QP_MAX_VARS: usize = 24;
pub(crate) const GOBOT_QP_MAX_EQ: usize = 12;
pub(crate) const GOBOT_QP_MAX_INEQ: usize = 96;

pub(crate) const GOBOT_FEATURE_CONTROL_F64: u64 = 1u64 << 0;
pub(crate) const GOBOT_FEATURE_MUJOCO: u64 = 1u64 << 1;
pub(crate) const GOBOT_FEATURE_RENDERING: u64 = 1u64 << 2;
pub(crate) const GOBOT_FEATURE_PYTHON: u64 = 1u64 << 3;
pub(crate) const GOBOT_FEATURE_CUDA: u64 = 1u64 << 4;
pub(crate) const GOBOT_FEATURE_EDITOR: u64 = 1u64 << 5;
pub(crate) const GOBOT_FEATURE_ALLOC_CHECK: u64 = 1u64 << 6;
pub(crate) const GOBOT_FEATURE_SHARED_LIB: u64 = 1u64 << 7;

pub(crate) type GobotStatus = i32;

pub(crate) const GOBOT_STATUS_OK: GobotStatus = 0;
pub(crate) const GOBOT_STATUS_INVALID_ARGUMENT: GobotStatus = 1;
pub(crate) const GOBOT_STATUS_NON_FINITE: GobotStatus = 2;
pub(crate) const GOBOT_STATUS_NUMERICAL_ERROR: GobotStatus = 3;
pub(crate) const GOBOT_STATUS_UNSUPPORTED: GobotStatus = 4;
pub(crate) const GOBOT_STATUS_ABI_MISMATCH: GobotStatus = 5;
pub(crate) const GOBOT_STATUS_FEATURE_MISMATCH: GobotStatus = 6;
pub(crate) const GOBOT_STATUS_BUFFER_TOO_SMALL: GobotStatus = 7;
pub(crate) const GOBOT_STATUS_MISALIGNED_BUFFER: GobotStatus = 8;
pub(crate) const GOBOT_STATUS_CAPACITY_EXCEEDED: GobotStatus = 9;
pub(crate) const GOBOT_STATUS_DIMENSION_MISMATCH: GobotStatus = 10;
pub(crate) const GOBOT_STATUS_INTERNAL_ERROR: GobotStatus = 11;
pub(crate) const GOBOT_STATUS_FP_ENV_ERROR: GobotStatus = 12;

pub(crate) type GobotQpStatus = i32;

pub(crate) const GOBOT_QP_STATUS_OPTIMAL: GobotQpStatus = 0;
pub(crate) const GOBOT_QP_STATUS_INFEASIBLE: GobotQpStatus = 1;
pub(crate) const GOBOT_QP_STATUS_MAX_ITER: GobotQpStatus = 2;
pub(crate) const GOBOT_QP_STATUS_NUMERICAL_ERROR: GobotQpStatus = 3;

pub(crate) type GobotQpBackendStatus = i32;

pub(crate) const GOBOT_QP_BACKEND_UNKNOWN: GobotQpBackendStatus = -1;
pub(crate) const GOBOT_QP_BACKEND_SOLVED: GobotQpBackendStatus = 0;
pub(crate) const GOBOT_QP_BACKEND_MAX_ITER_REACHED: GobotQpBackendStatus = 1;
pub(crate) const GOBOT_QP_BACKEND_PRIMAL_INFEASIBLE: GobotQpBackendStatus = 2;
pub(crate) const GOBOT_QP_BACKEND_SOLVED_CLOSEST_PRIMAL_FEASIBLE: GobotQpBackendStatus = 3;
pub(crate) const GOBOT_QP_BACKEND_DUAL_INFEASIBLE: GobotQpBackendStatus = 4;
pub(crate) const GOBOT_QP_BACKEND_NOT_RUN: GobotQpBackendStatus = 5;

pub(crate) const GOBOT_COLLISION_DEFAULT_GJK_MAX_ITER: u32 = 128;
pub(crate) const GOBOT_COLLISION_DEFAULT_EPA_MAX_ITER: u32 = 64;

pub(crate) type GobotCollisionShapeKind = i32;
pub(crate) const GOBOT_COLLISION_SHAPE_SPHERE: GobotCollisionShapeKind = 0;
pub(crate) const GOBOT_COLLISION_SHAPE_CAPSULE: GobotCollisionShapeKind = 1;
pub(crate) const GOBOT_COLLISION_SHAPE_BOX: GobotCollisionShapeKind = 2;
pub(crate) const GOBOT_COLLISION_SHAPE_CYLINDER: GobotCollisionShapeKind = 3;
pub(crate) const GOBOT_COLLISION_SHAPE_ELLIPSOID: GobotCollisionShapeKind = 4;
pub(crate) const GOBOT_COLLISION_SHAPE_HALFSPACE: GobotCollisionShapeKind = 5;
pub(crate) const GOBOT_COLLISION_SHAPE_CONVEX: GobotCollisionShapeKind = 6;

pub(crate) type GobotCollisionQueryStatus = i32;
pub(crate) const GOBOT_COLLISION_QUERY_CERTIFIED: GobotCollisionQueryStatus = 0;
pub(crate) const GOBOT_COLLISION_QUERY_BEYOND_BOUND: GobotCollisionQueryStatus = 1;
pub(crate) const GOBOT_COLLISION_QUERY_CONSERVATIVE_STOP: GobotCollisionQueryStatus = 2;

pub(crate) type GobotCollisionStopReason = i32;
pub(crate) const GOBOT_COLLISION_STOP_SOLVER_UNCONVERGED: GobotCollisionStopReason = 1;
pub(crate) const GOBOT_COLLISION_STOP_DEGENERATE_NORMAL: GobotCollisionStopReason = 2;

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct GobotBuildInfo {
    pub struct_size: u32,
    pub abi_major: u32,
    pub abi_minor: u32,
    pub version_major: u32,
    pub version_minor: u32,
    pub version_patch: u32,
    pub eigen_world_version: u32,
    pub eigen_major_version: u32,
    pub eigen_minor_version: u32,
    pub reserved0: u32,
    pub features_mask: u64,
}

impl Default for GobotBuildInfo {
    fn default() -> Self {
        Self {
            struct_size: size_of::<Self>() as u32,
            abi_major: 0,
            abi_minor: 0,
            version_major: 0,
            version_minor: 0,
            version_patch: 0,
            eigen_world_version: 0,
            eigen_major_version: 0,
            eigen_minor_version: 0,
            reserved0: 0,
            features_mask: 0,
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct GobotHandshakeRequirements {
    pub struct_size: u32,
    pub expected_abi_major: u32,
    pub min_abi_minor: u32,
    pub reserved0: u32,
    pub required_features: u64,
    pub forbidden_features: u64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct GobotWorkspaceLayout {
    pub struct_size: u32,
    pub reserved0: u32,
    pub size_bytes: u64,
    pub align_bytes: u64,
}

impl Default for GobotWorkspaceLayout {
    fn default() -> Self {
        Self {
            struct_size: size_of::<Self>() as u32,
            reserved0: 0,
            size_bytes: 0,
            align_bytes: 0,
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct GobotWorkspace {
    pub struct_size: u32,
    pub reserved0: u32,
    pub data: *mut c_void,
    pub size_bytes: u64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct GobotSpdSolveDesc {
    pub struct_size: u32,
    pub dim: u32,
    pub a_col_major: *const f64,
    pub a_len: u64,
    pub b: *const f64,
    pub b_len: u64,
    pub x_out: *mut f64,
    pub x_len: u64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct GobotSpdSolveMetrics {
    pub struct_size: u32,
    pub reserved0: u32,
    pub min_pivot: f64,
    pub max_abs_residual: f64,
}

impl Default for GobotSpdSolveMetrics {
    fn default() -> Self {
        Self {
            struct_size: size_of::<Self>() as u32,
            reserved0: 0,
            min_pivot: 0.0,
            max_abs_residual: 0.0,
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct GobotQpSettings {
    pub struct_size: u32,
    pub max_iter: u32,
    pub check_duality_gap: u32,
    pub reserved0: u32,
    pub eps_abs: f64,
    pub eps_rel: f64,
    pub eq_tol: f64,
    pub ineq_tol: f64,
    pub dual_tol: f64,
    pub sym_tol: f64,
    pub spd_tol: f64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct GobotQpProblem {
    pub struct_size: u32,
    pub n: u32,
    pub m_eq: u32,
    pub m_ineq: u32,
    pub h_row_major: *const f64,
    pub h_len: u64,
    pub g: *const f64,
    pub g_len: u64,
    pub a_eq_row_major: *const f64,
    pub a_eq_len: u64,
    pub b_eq: *const f64,
    pub b_eq_len: u64,
    pub a_ineq_row_major: *const f64,
    pub a_ineq_len: u64,
    pub u_ineq: *const f64,
    pub u_ineq_len: u64,
    pub lb: *const f64,
    pub lb_len: u64,
    pub ub: *const f64,
    pub ub_len: u64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct GobotQpDualView {
    pub struct_size: u32,
    pub reserved0: u32,
    pub dual_eq: *const f64,
    pub dual_eq_len: u64,
    pub dual_ineq: *const f64,
    pub dual_ineq_len: u64,
    pub dual_lb: *const f64,
    pub dual_lb_len: u64,
    pub dual_ub: *const f64,
    pub dual_ub_len: u64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct GobotQpKktMetrics {
    pub struct_size: u32,
    pub reserved0: u32,
    pub primal_eq_residual: f64,
    pub primal_ineq_violation: f64,
    pub dual_stationarity_residual: f64,
    pub dual_sign_violation: f64,
    pub complementarity_residual: f64,
    pub objective_value: f64,
}

impl Default for GobotQpKktMetrics {
    fn default() -> Self {
        Self {
            struct_size: size_of::<Self>() as u32,
            reserved0: 0,
            primal_eq_residual: 0.0,
            primal_ineq_violation: 0.0,
            dual_stationarity_residual: 0.0,
            dual_sign_violation: 0.0,
            complementarity_residual: 0.0,
            objective_value: 0.0,
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct GobotQpSolution {
    pub struct_size: u32,
    pub qp_status: GobotQpStatus,
    pub raw_backend_status: GobotQpBackendStatus,
    pub n: u32,
    pub m_eq: u32,
    pub m_ineq: u32,
    pub iterations: u64,
    pub kkt: GobotQpKktMetrics,
    pub x: [f64; GOBOT_QP_MAX_VARS],
    pub dual_eq: [f64; GOBOT_QP_MAX_EQ],
    pub dual_ineq: [f64; GOBOT_QP_MAX_INEQ],
    pub dual_lb: [f64; GOBOT_QP_MAX_VARS],
    pub dual_ub: [f64; GOBOT_QP_MAX_VARS],
}

impl Default for GobotQpSolution {
    fn default() -> Self {
        Self {
            struct_size: size_of::<Self>() as u32,
            qp_status: GOBOT_QP_STATUS_NUMERICAL_ERROR,
            raw_backend_status: GOBOT_QP_BACKEND_NOT_RUN,
            n: 0,
            m_eq: 0,
            m_ineq: 0,
            iterations: 0,
            kkt: GobotQpKktMetrics::default(),
            x: [0.0; GOBOT_QP_MAX_VARS],
            dual_eq: [0.0; GOBOT_QP_MAX_EQ],
            dual_ineq: [0.0; GOBOT_QP_MAX_INEQ],
            dual_lb: [0.0; GOBOT_QP_MAX_VARS],
            dual_ub: [0.0; GOBOT_QP_MAX_VARS],
        }
    }
}

#[repr(C)]
pub(crate) struct GobotQpSolver {
    _private: [u8; 0],
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct GobotAllocCounts {
    pub struct_size: u32,
    pub reserved0: u32,
    pub cpp_new_count: u64,
    pub cpp_delete_count: u64,
    pub eigen_malloc_count: u64,
}

impl Default for GobotAllocCounts {
    fn default() -> Self {
        Self {
            struct_size: size_of::<Self>() as u32,
            reserved0: 0,
            cpp_new_count: 0,
            cpp_delete_count: 0,
            eigen_malloc_count: 0,
        }
    }
}

#[repr(C)]
pub(crate) struct GobotCollisionShape {
    _private: [u8; 0],
}

#[repr(C)]
pub(crate) struct GobotCollisionSolver {
    _private: [u8; 0],
}

#[repr(C)]
pub(crate) struct GobotCollisionBroadPhaseWorkspace {
    _private: [u8; 0],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct GobotTransform {
    pub struct_size: u32,
    pub reserved0: u32,
    pub position: [f64; 3],
    pub rot_row_major: [f64; 9],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct GobotAabb {
    pub struct_size: u32,
    pub valid: u32,
    pub min_xyz: [f64; 3],
    pub max_xyz: [f64; 3],
}

impl Default for GobotAabb {
    fn default() -> Self {
        Self {
            struct_size: size_of::<Self>() as u32,
            valid: 0,
            min_xyz: [0.0; 3],
            max_xyz: [0.0; 3],
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct GobotCollisionLocalBounds {
    pub struct_size: u32,
    pub is_bounded: u32,
    pub aabb_min: [f64; 3],
    pub aabb_max: [f64; 3],
    pub sphere_center: [f64; 3],
    pub sphere_radius: f64,
}

impl Default for GobotCollisionLocalBounds {
    fn default() -> Self {
        Self {
            struct_size: size_of::<Self>() as u32,
            is_bounded: 0,
            aabb_min: [0.0; 3],
            aabb_max: [0.0; 3],
            sphere_center: [0.0; 3],
            sphere_radius: 0.0,
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct GobotCollisionHalfspaceWorld {
    pub struct_size: u32,
    pub valid: u32,
    pub unit_normal: [f64; 3],
    pub offset: f64,
}

impl Default for GobotCollisionHalfspaceWorld {
    fn default() -> Self {
        Self {
            struct_size: size_of::<Self>() as u32,
            valid: 0,
            unit_normal: [0.0; 3],
            offset: 0.0,
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct GobotCollisionSolverConfig {
    pub struct_size: u32,
    pub gjk_max_iterations: u32,
    pub epa_max_iterations: u32,
    pub reserved0: u32,
    pub gjk_tolerance: f64,
    pub epa_tolerance: f64,
}

impl Default for GobotCollisionSolverConfig {
    fn default() -> Self {
        Self {
            struct_size: size_of::<Self>() as u32,
            gjk_max_iterations: GOBOT_COLLISION_DEFAULT_GJK_MAX_ITER,
            epa_max_iterations: GOBOT_COLLISION_DEFAULT_EPA_MAX_ITER,
            reserved0: 0,
            gjk_tolerance: 1e-12,
            epa_tolerance: 1e-6,
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct GobotCollisionQueryOptions {
    pub struct_size: u32,
    pub use_upper_bound: u32,
    pub use_hint_ray: u32,
    pub reserved0: u32,
    pub distance_upper_bound: f64,
    pub hint_ray_a: [f64; 3],
}

impl Default for GobotCollisionQueryOptions {
    fn default() -> Self {
        Self {
            struct_size: size_of::<Self>() as u32,
            use_upper_bound: 0,
            use_hint_ray: 0,
            reserved0: 0,
            distance_upper_bound: 0.0,
            hint_ray_a: [0.0; 3],
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct GobotCollisionDistanceResult {
    pub struct_size: u32,
    pub query_status: GobotCollisionQueryStatus,
    pub stop_reason: GobotCollisionStopReason,
    pub penetrating: u32,
    pub normal_valid: u32,
    pub hint_updated: u32,
    pub distance_m: f64,
    pub lower_bound_m: f64,
    pub normal_a_to_b: [f64; 3],
    pub point_a: [f64; 3],
    pub point_b: [f64; 3],
    pub updated_hint_ray_a: [f64; 3],
}

impl Default for GobotCollisionDistanceResult {
    fn default() -> Self {
        Self {
            struct_size: size_of::<Self>() as u32,
            query_status: GOBOT_COLLISION_QUERY_CONSERVATIVE_STOP,
            stop_reason: GOBOT_COLLISION_STOP_SOLVER_UNCONVERGED,
            penetrating: 1,
            normal_valid: 0,
            hint_updated: 0,
            distance_m: 0.0,
            lower_bound_m: 0.0,
            normal_a_to_b: [0.0; 3],
            point_a: [0.0; 3],
            point_b: [0.0; 3],
            updated_hint_ray_a: [0.0; 3],
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct GobotCollisionPairIndex {
    pub index_a: u32,
    pub index_b: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct GobotCollisionBroadPhaseResult {
    pub struct_size: u32,
    pub is_valid_pair: u32,
    pub lower_bound_m: f64,
}

impl Default for GobotCollisionBroadPhaseResult {
    fn default() -> Self {
        Self {
            struct_size: size_of::<Self>() as u32,
            is_valid_pair: 0,
            lower_bound_m: 0.0,
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct GobotCollisionBatchQuery {
    pub struct_size: u32,
    pub index_a: u32,
    pub index_b: u32,
    pub use_upper_bound: u32,
    pub use_hint_ray: u32,
    pub reserved0: u32,
    pub distance_upper_bound: f64,
    pub hint_ray_a: [f64; 3],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct GobotCollisionWitnessContext {
    pub struct_size: u32,
    pub shape_kind: GobotCollisionShapeKind,
    pub is_isotropic_sphere: u32,
    pub valid: u32,
    pub shape_id: u64,
    pub n_loc: [f64; 3],
    pub core_witness_loc: [f64; 3],
    pub h_n: f64,
    pub witness_support_slack_m: f64,
}

impl Default for GobotCollisionWitnessContext {
    fn default() -> Self {
        Self {
            struct_size: size_of::<Self>() as u32,
            shape_kind: GOBOT_COLLISION_SHAPE_SPHERE,
            is_isotropic_sphere: 0,
            valid: 0,
            shape_id: 0,
            n_loc: [0.0; 3],
            core_witness_loc: [0.0; 3],
            h_n: 0.0,
            witness_support_slack_m: 0.0,
        }
    }
}

// Compile-time ABI layout verification matching static_asserts in control_sdk.cpp & qp_certifier.cpp.
const _: () = {
    assert!(size_of::<GobotStatus>() == 4);
    assert!(size_of::<GobotQpStatus>() == 4);
    assert!(size_of::<GobotQpBackendStatus>() == 4);

    assert!(size_of::<GobotBuildInfo>() == 48);
    assert!(align_of::<GobotBuildInfo>() == 8);
    assert!(offset_of!(GobotBuildInfo, features_mask) == 40);

    assert!(size_of::<GobotHandshakeRequirements>() == 32);
    assert!(align_of::<GobotHandshakeRequirements>() == 8);
    assert!(offset_of!(GobotHandshakeRequirements, required_features) == 16);
    assert!(offset_of!(GobotHandshakeRequirements, forbidden_features) == 24);

    assert!(size_of::<GobotWorkspaceLayout>() == 24);
    assert!(align_of::<GobotWorkspaceLayout>() == 8);
    assert!(offset_of!(GobotWorkspaceLayout, size_bytes) == 8);
    assert!(offset_of!(GobotWorkspaceLayout, align_bytes) == 16);

    assert!(size_of::<GobotSpdSolveMetrics>() == 24);
    assert!(align_of::<GobotSpdSolveMetrics>() == 8);
    assert!(offset_of!(GobotSpdSolveMetrics, min_pivot) == 8);
    assert!(offset_of!(GobotSpdSolveMetrics, max_abs_residual) == 16);

    assert!(size_of::<GobotQpSettings>() == 72);
    assert!(align_of::<GobotQpSettings>() == 8);
    assert!(offset_of!(GobotQpSettings, eps_abs) == 16);

    assert!(size_of::<GobotQpKktMetrics>() == 56);
    assert!(align_of::<GobotQpKktMetrics>() == 8);
    assert!(offset_of!(GobotQpKktMetrics, primal_eq_residual) == 8);

    assert!(size_of::<GobotQpSolution>() == 1528);
    assert!(align_of::<GobotQpSolution>() == 8);
    assert!(offset_of!(GobotQpSolution, iterations) == 24);
    assert!(offset_of!(GobotQpSolution, kkt) == 32);
    assert!(offset_of!(GobotQpSolution, x) == 88);

    assert!(size_of::<GobotAllocCounts>() == 32);
    assert!(align_of::<GobotAllocCounts>() == 8);
    assert!(offset_of!(GobotAllocCounts, cpp_new_count) == 8);

    assert!(size_of::<GobotCollisionShapeKind>() == 4);
    assert!(size_of::<GobotCollisionQueryStatus>() == 4);
    assert!(size_of::<GobotCollisionStopReason>() == 4);
    assert!(size_of::<GobotTransform>() == 104);
    assert!(offset_of!(GobotTransform, position) == 8);
    assert!(offset_of!(GobotTransform, rot_row_major) == 32);
    assert!(size_of::<GobotAabb>() == 56);
    assert!(size_of::<GobotCollisionLocalBounds>() == 88);
    assert!(size_of::<GobotCollisionHalfspaceWorld>() == 40);
    assert!(size_of::<GobotCollisionSolverConfig>() == 32);
    assert!(size_of::<GobotCollisionQueryOptions>() == 48);
    assert!(size_of::<GobotCollisionDistanceResult>() == 136);
    assert!(offset_of!(GobotCollisionDistanceResult, distance_m) == 24);
    assert!(offset_of!(GobotCollisionDistanceResult, normal_a_to_b) == 40);
    assert!(size_of::<GobotCollisionPairIndex>() == 8);
    assert!(size_of::<GobotCollisionBroadPhaseResult>() == 16);
    assert!(size_of::<GobotCollisionBatchQuery>() == 56);
    assert!(size_of::<GobotCollisionWitnessContext>() == 88);

    #[cfg(target_pointer_width = "64")]
    {
        assert!(size_of::<GobotWorkspace>() == 24);
        assert!(offset_of!(GobotWorkspace, data) == 8);
        assert!(offset_of!(GobotWorkspace, size_bytes) == 16);

        assert!(size_of::<GobotSpdSolveDesc>() == 56);
        assert!(offset_of!(GobotSpdSolveDesc, a_col_major) == 8);
        assert!(offset_of!(GobotSpdSolveDesc, a_len) == 16);
        assert!(offset_of!(GobotSpdSolveDesc, b) == 24);
        assert!(offset_of!(GobotSpdSolveDesc, b_len) == 32);
        assert!(offset_of!(GobotSpdSolveDesc, x_out) == 40);
        assert!(offset_of!(GobotSpdSolveDesc, x_len) == 48);

        assert!(size_of::<GobotQpProblem>() == 144);
        assert!(offset_of!(GobotQpProblem, h_row_major) == 16);
        assert!(offset_of!(GobotQpProblem, lb) == 112);
        assert!(offset_of!(GobotQpProblem, ub_len) == 136);

        assert!(size_of::<GobotQpDualView>() == 72);
        assert!(offset_of!(GobotQpDualView, dual_eq) == 8);
        assert!(offset_of!(GobotQpDualView, dual_ub_len) == 64);
    }
};

extern "C" {
    pub(crate) fn gobot_abi_version() -> u32;
    pub(crate) fn gobot_abi_minor_version() -> u32;
    pub(crate) fn gobot_build_features_mask() -> u64;
    pub(crate) fn gobot_version_string() -> *const c_char;
    pub(crate) fn gobot_status_string(status: GobotStatus) -> *const c_char;
    pub(crate) fn gobot_qp_status_string(status: GobotQpStatus) -> *const c_char;
    pub(crate) fn gobot_qp_backend_status_string(status: GobotQpBackendStatus) -> *const c_char;
    pub(crate) fn gobot_get_build_info(out_info: *mut GobotBuildInfo) -> GobotStatus;
    pub(crate) fn gobot_verify_handshake(
        req: *const GobotHandshakeRequirements,
        out_info: *mut GobotBuildInfo,
    ) -> GobotStatus;
    pub(crate) fn gobot_verify_fp_environment() -> GobotStatus;
    pub(crate) fn gobot_control_solve_spd_3x3(
        a_col_major: *const f64,
        b: *const f64,
        x_out: *mut f64,
    ) -> GobotStatus;
    pub(crate) fn gobot_control_fma_probe(
        a: f64,
        b: f64,
        c: f64,
        fma_out: *mut f64,
        separated_out: *mut f64,
    ) -> GobotStatus;
    pub(crate) fn gobot_spd_workspace_layout(
        max_dim: u32,
        out_layout: *mut GobotWorkspaceLayout,
    ) -> GobotStatus;
    pub(crate) fn gobot_spd_workspace_init(max_dim: u32, workspace: GobotWorkspace) -> GobotStatus;
    pub(crate) fn gobot_spd_workspace_capacity(
        workspace: *const GobotWorkspace,
        out_max_dim: *mut u32,
    ) -> GobotStatus;
    pub(crate) fn gobot_spd_solve(
        workspace: *mut GobotWorkspace,
        desc: *const GobotSpdSolveDesc,
        out_metrics: *mut GobotSpdSolveMetrics,
    ) -> GobotStatus;

    // Dense QP validation, KKT, exact Shewchuk Farkas, and ProxQP solver (v1.1 / M1.3).
    pub(crate) fn gobot_qp_validate(
        problem: *const GobotQpProblem,
        settings: *const GobotQpSettings,
        out_is_valid: *mut u32,
        out_reject_status: *mut GobotQpStatus,
    ) -> GobotStatus;
    pub(crate) fn gobot_qp_evaluate_kkt(
        problem: *const GobotQpProblem,
        x: *const f64,
        x_len: u64,
        duals: *const GobotQpDualView,
        out_kkt: *mut GobotQpKktMetrics,
    ) -> GobotStatus;
    pub(crate) fn gobot_qp_kkt_satisfies_optimal(
        kkt: *const GobotQpKktMetrics,
        problem: *const GobotQpProblem,
        x: *const f64,
        x_len: u64,
        settings: *const GobotQpSettings,
        out_satisfies: *mut u32,
    ) -> GobotStatus;
    pub(crate) fn gobot_qp_verify_farkas(
        problem: *const GobotQpProblem,
        duals: *const GobotQpDualView,
        out_certified: *mut u32,
    ) -> GobotStatus;
    pub(crate) fn gobot_qp_solver_create(
        cap_n: u32,
        cap_eq: u32,
        cap_ineq: u32,
        warm_start: u32,
        out_solver: *mut *mut GobotQpSolver,
    ) -> GobotStatus;
    pub(crate) fn gobot_qp_solver_destroy(solver: *mut GobotQpSolver);
    pub(crate) fn gobot_qp_solver_reset(solver: *mut GobotQpSolver) -> GobotStatus;
    pub(crate) fn gobot_qp_solver_capacity(
        solver: *const GobotQpSolver,
        out_cap_n: *mut u32,
        out_cap_eq: *mut u32,
        out_cap_ineq: *mut u32,
        out_warm_start: *mut u32,
    ) -> GobotStatus;
    pub(crate) fn gobot_qp_solver_solve(
        solver: *mut GobotQpSolver,
        problem: *const GobotQpProblem,
        settings: *const GobotQpSettings,
        out_solution: *mut GobotQpSolution,
    ) -> GobotStatus;

    // Opt-in C++ / Eigen allocation instrumentation (v1.1 / M1.3).
    pub(crate) fn gobot_alloc_check_is_enabled() -> u32;
    pub(crate) fn gobot_alloc_check_set_thread_enabled(enabled: u32) -> GobotStatus;
    pub(crate) fn gobot_alloc_check_reset_thread() -> GobotStatus;
    pub(crate) fn gobot_alloc_check_get_thread(out_counts: *mut GobotAllocCounts) -> GobotStatus;
    pub(crate) fn gobot_alloc_check_set_global_enabled(enabled: u32) -> GobotStatus;
    pub(crate) fn gobot_alloc_check_reset_global() -> GobotStatus;
    pub(crate) fn gobot_alloc_check_get_global(out_counts: *mut GobotAllocCounts) -> GobotStatus;
    pub(crate) fn gobot_alloc_check_probe_eigen(out_sum: *mut f64) -> GobotStatus;
    pub(crate) fn gobot_alloc_check_probe_cpp_new(out_val: *mut f64) -> GobotStatus;
    pub(crate) fn gobot_alloc_check_probe_cpp_new_aligned(
        align_bytes: u64,
        out_val: *mut f64,
    ) -> GobotStatus;
    pub(crate) fn gobot_alloc_check_probe_cpp_new_nothrow(out_val: *mut f64) -> GobotStatus;

    // Real-time Coal collision & geometric helpers (v1.2 / M1.4).
    pub(crate) fn gobot_collision_shape_kind_string(kind: GobotCollisionShapeKind)
        -> *const c_char;
    pub(crate) fn gobot_collision_stop_reason_string(
        stop_reason: GobotCollisionStopReason,
    ) -> *const c_char;
    pub(crate) fn gobot_collision_shape_create_sphere(
        radius: f64,
        out_shape: *mut *mut GobotCollisionShape,
    ) -> GobotStatus;
    pub(crate) fn gobot_collision_shape_create_capsule(
        radius: f64,
        half_length: f64,
        out_shape: *mut *mut GobotCollisionShape,
    ) -> GobotStatus;
    pub(crate) fn gobot_collision_shape_create_box(
        hx: f64,
        hy: f64,
        hz: f64,
        out_shape: *mut *mut GobotCollisionShape,
    ) -> GobotStatus;
    pub(crate) fn gobot_collision_shape_create_cylinder(
        radius: f64,
        half_length: f64,
        out_shape: *mut *mut GobotCollisionShape,
    ) -> GobotStatus;
    pub(crate) fn gobot_collision_shape_create_ellipsoid(
        rx: f64,
        ry: f64,
        rz: f64,
        out_shape: *mut *mut GobotCollisionShape,
    ) -> GobotStatus;
    pub(crate) fn gobot_collision_shape_create_halfspace(
        normal: *const f64,
        offset: f64,
        out_shape: *mut *mut GobotCollisionShape,
    ) -> GobotStatus;
    pub(crate) fn gobot_collision_shape_create_convex(
        points_xyz: *const f64,
        num_points: u64,
        swept_sphere_radius: f64,
        out_shape: *mut *mut GobotCollisionShape,
    ) -> GobotStatus;
    pub(crate) fn gobot_collision_shape_destroy(shape: *mut GobotCollisionShape);
    pub(crate) fn gobot_collision_shape_kind(
        shape: *const GobotCollisionShape,
        out_kind: *mut GobotCollisionShapeKind,
    ) -> GobotStatus;
    pub(crate) fn gobot_collision_shape_convex_vertex_count(
        shape: *const GobotCollisionShape,
        out_num_vertices: *mut u64,
    ) -> GobotStatus;
    pub(crate) fn gobot_collision_shape_local_bounds(
        shape: *const GobotCollisionShape,
        out_bounds: *mut GobotCollisionLocalBounds,
    ) -> GobotStatus;
    pub(crate) fn gobot_collision_solver_create(
        config: *const GobotCollisionSolverConfig,
        out_solver: *mut *mut GobotCollisionSolver,
    ) -> GobotStatus;
    pub(crate) fn gobot_collision_solver_destroy(solver: *mut GobotCollisionSolver);
    pub(crate) fn gobot_collision_solver_config(
        solver: *const GobotCollisionSolver,
        out_config: *mut GobotCollisionSolverConfig,
    ) -> GobotStatus;
    pub(crate) fn gobot_collision_transform_aabb(
        shape: *const GobotCollisionShape,
        transform: *const GobotTransform,
        out_aabb: *mut GobotAabb,
    ) -> GobotStatus;
    pub(crate) fn gobot_collision_transform_aabbs(
        shapes: *const *const GobotCollisionShape,
        transforms: *const GobotTransform,
        count: u64,
        out_aabbs: *mut GobotAabb,
    ) -> GobotStatus;
    pub(crate) fn gobot_collision_transform_halfspace(
        shape: *const GobotCollisionShape,
        transform: *const GobotTransform,
        out_halfspace: *mut GobotCollisionHalfspaceWorld,
    ) -> GobotStatus;
    pub(crate) fn gobot_collision_broad_phase_lower_bound(
        shape_a: *const GobotCollisionShape,
        tf_a: *const GobotTransform,
        shape_b: *const GobotCollisionShape,
        tf_b: *const GobotTransform,
        out_result: *mut GobotCollisionBroadPhaseResult,
    ) -> GobotStatus;
    pub(crate) fn gobot_collision_broad_phase_batch(
        shapes: *const *const GobotCollisionShape,
        transforms: *const GobotTransform,
        num_shapes: u64,
        pairs: *const GobotCollisionPairIndex,
        num_pairs: u64,
        out_results: *mut GobotCollisionBroadPhaseResult,
    ) -> GobotStatus;
    pub(crate) fn gobot_collision_broad_phase_workspace_create(
        max_shapes: u64,
        out_workspace: *mut *mut GobotCollisionBroadPhaseWorkspace,
    ) -> GobotStatus;
    pub(crate) fn gobot_collision_broad_phase_workspace_destroy(
        workspace: *mut GobotCollisionBroadPhaseWorkspace,
    );
    pub(crate) fn gobot_collision_broad_phase_workspace_capacity(
        workspace: *const GobotCollisionBroadPhaseWorkspace,
        out_max_shapes: *mut u64,
    ) -> GobotStatus;
    pub(crate) fn gobot_collision_broad_phase_batch_with_workspace(
        workspace: *mut GobotCollisionBroadPhaseWorkspace,
        shapes: *const *const GobotCollisionShape,
        transforms: *const GobotTransform,
        num_shapes: u64,
        pairs: *const GobotCollisionPairIndex,
        num_pairs: u64,
        out_results: *mut GobotCollisionBroadPhaseResult,
    ) -> GobotStatus;
    pub(crate) fn gobot_collision_distance(
        solver: *mut GobotCollisionSolver,
        shape_a: *const GobotCollisionShape,
        tf_a: *const GobotTransform,
        shape_b: *const GobotCollisionShape,
        tf_b: *const GobotTransform,
        options: *const GobotCollisionQueryOptions,
        out_result: *mut GobotCollisionDistanceResult,
    ) -> GobotStatus;
    pub(crate) fn gobot_collision_distance_batch(
        solver: *mut GobotCollisionSolver,
        shapes: *const *const GobotCollisionShape,
        transforms: *const GobotTransform,
        num_shapes: u64,
        queries: *const GobotCollisionBatchQuery,
        num_queries: u64,
        out_results: *mut GobotCollisionDistanceResult,
    ) -> GobotStatus;
    pub(crate) fn gobot_collision_prepare_witness_context(
        shape: *const GobotCollisionShape,
        transform: *const GobotTransform,
        outward_normal_base: *const f64,
        witness_base: *const f64,
        out_ctx: *mut GobotCollisionWitnessContext,
    ) -> GobotStatus;
    pub(crate) fn gobot_collision_witness_overhang_slopes(
        shape: *const GobotCollisionShape,
        ctx: *const GobotCollisionWitnessContext,
        transform: *const GobotTransform,
        tangent_dir_base: *const f64,
        cap_angle_rad: f64,
        out_slope_pos: *mut f64,
        out_slope_neg: *mut f64,
    ) -> GobotStatus;
    pub(crate) fn gobot_collision_witness_slopes_batch(
        shape: *const GobotCollisionShape,
        ctx: *const GobotCollisionWitnessContext,
        transform: *const GobotTransform,
        tangent_dirs_base_xyz: *const f64,
        cap_angles_rad: *const f64,
        count: u64,
        out_slopes_pos: *mut f64,
        out_slopes_neg: *mut f64,
    ) -> GobotStatus;
}
