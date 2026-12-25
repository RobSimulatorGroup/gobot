//! Safe Rust SDK for Gobot standalone precision control algorithms (C ABI v1.2).
//!
//! # Guarantees
//! - Single Rust dependency hiding private C ABI bindings (`ffi.rs` is private) with
//!   zero external crates.io dependencies.
//! - Built via Gobot's authoritative CMake `GOB_BUILD_PROFILE=control` (or linked against a
//!   prebuilt control SDK via `GOBOT_LIB_DIR`), defaulting to static `libgobot.a`.
//! - Enforces build-time dynamic-dependency/fast-math/symbol/namespace audits and
//!   mandatory startup ABI, build-feature, FMA-contraction, and subnormal handshakes.
//! - Zero hot-loop heap allocations via caller-owned SPD workspaces, pre-allocated
//!   dense ProxQP solver handles, and pre-allocated real-time Coal GJK/EPA handles
//!   (single and batch C ABI v1.2), backed by opt-in `alloc-check` instrumentation.

mod alloc_check;
mod collision;
mod error;
mod ffi;
mod handshake;
mod qp;
#[cfg(feature = "scene-manifest")]
pub mod scene_manifest;
mod workspace;

pub use crate::alloc_check::{
    alloc_check_is_enabled, global_alloc_counts, probe_trigger_cpp_new_aligned_alloc,
    probe_trigger_cpp_new_alloc, probe_trigger_cpp_new_nothrow_alloc, probe_trigger_eigen_alloc,
    reset_global_alloc_counts, reset_thread_alloc_counts, set_global_alloc_counting,
    set_thread_alloc_counting, thread_alloc_counts, AllocCounts,
};
pub use crate::collision::{
    broad_phase_batch, broad_phase_lower_bound, transform_aabbs, Aabb3, AabbSlot,
    BroadPhaseResult, BroadPhaseWorkspace, CertifiedContact, CollisionBatchQuery,
    CollisionDistanceOutcome, CollisionDistanceSlot, CollisionPairIndex, CollisionQueryOptions,
    CollisionShape, CollisionShapeKind, CollisionShapeRef, CollisionSolver, CollisionSolverConfig,
    CollisionStopReason, ConservativeStop, HalfspaceWorld, LocalBounds, Transform3,
    WitnessContext,
};
pub use crate::error::{Error, Result, Status};
pub use crate::handshake::{
    abi_version, build_features, build_info, fma_probe, verify_fp_environment, verify_handshake,
    version_string, BuildInfo, Features, FmaProbeResult, HandshakeRequirements, LinkMode,
    ABI_MAJOR, ABI_MINOR, ALLOC_CHECK_ENABLED, LINK_MODE,
};
pub use crate::qp::{
    evaluate_kkt, validate_qp, verify_primal_infeasibility_certificate, ProxQpSolver,
    QpBackendStatus, QpKktMetrics, QpProblemView, QpSettings, QpSolution, QpStatus, MAX_QP_EQ,
    MAX_QP_INEQ, MAX_QP_VARS,
};
pub use crate::workspace::{SpdSolveMetrics, SpdWorkspace, MAX_SPD_DIM};

use crate::error::check_status;
use crate::handshake::ensure_control_profile_handshake;

/// Verified handle to the linked Gobot standalone control SDK.
///
/// Constructing `ControlSdk` via [`ControlSdk::connect`] executes the mandatory
/// ABI major/minor check, control-profile build-feature check, and calling-thread
/// IEEE-754 FP environment probe (ADR 0062 §2–§3).
///
/// `ControlSdk` may be shared or moved across threads (e.g., initialized on a
/// 500 Hz host thread and used on a 250 Hz worker thread); every workspace/solver
/// creation and numerical solve entry point independently verifies the active
/// executing thread's IEEE-754 FP control state (`FE_TONEAREST`, zero FTZ/DAZ)
/// before computing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ControlSdk {
    info: BuildInfo,
}

impl ControlSdk {
    /// Connects to `libgobot` using the strict `control`-profile handshake matching
    /// [`LINK_MODE`] (`Static` or `Shared`) and [`ALLOC_CHECK_ENABLED`], and validates
    /// the calling thread's IEEE-754 FP environment.
    pub fn connect() -> Result<Self> {
        Self::connect_with(&HandshakeRequirements::control_profile())
    }

    /// Connects to `libgobot` using the mandatory compile-time `control`-profile floor
    /// tightened by `req`, plus the calling-thread IEEE-754 FP environment probe.
    ///
    /// Custom requirements in `req` can only **tighten** the compile-time constraints
    /// (`ABI_MAJOR`, `ABI_MINOR`, `LINK_MODE`, `ALLOC_CHECK_ENABLED`, and forbidden
    /// non-control features); they can never weaken or bypass them.
    pub fn connect_with(req: &HandshakeRequirements) -> Result<Self> {
        ensure_control_profile_handshake()?;
        let info = verify_handshake(req)?;
        verify_fp_environment()?;
        Ok(Self { info })
    }

    /// Native build metadata verified during [`ControlSdk::connect`].
    #[inline]
    pub const fn build_info(&self) -> BuildInfo {
        self.info
    }

    /// Static version string embedded in `libgobot`.
    #[inline]
    pub fn version_string(&self) -> &'static str {
        version_string()
    }

    /// Active native link mode (`Static` or `Shared`).
    #[inline]
    pub const fn link_mode(&self) -> LinkMode {
        LINK_MODE
    }

    /// Explicitly verifies the calling thread's IEEE-754 FP environment
    /// (`FE_TONEAREST`, zero FTZ/DAZ, `-ffp-contract=off` + explicit `std::fma`).
    #[inline]
    pub fn verify_fp_environment(&self) -> Result<()> {
        verify_fp_environment()
    }

    /// Solves a fixed 3x3 column-major symmetric positive-definite system `A * x = b`
    /// in strict IEEE-754 `f64` with zero heap allocations.
    pub fn solve_spd_3x3(&self, a_col_major: &[f64; 9], b: &[f64; 3]) -> Result<[f64; 3]> {
        let mut x_out = [0.0_f64; 3];
        // SAFETY: fixed-size arrays match `const double[9]`, `const double[3]`, `double[3]`.
        let status = unsafe {
            ffi::gobot_control_solve_spd_3x3(a_col_major.as_ptr(), b.as_ptr(), x_out.as_mut_ptr())
        };
        check_status(status, "gobot_control_solve_spd_3x3")?;
        Ok(x_out)
    }

    /// Evaluates explicit `std::fma(a, b, c)` vs. uncontracted `(a * b) + c`.
    #[inline]
    pub fn fma_probe(&self, a: f64, b: f64, c: f64) -> Result<FmaProbeResult> {
        fma_probe(a, b, c)
    }

    /// Allocates and initializes a caller-owned aligned SPD workspace (capacity `1..=64`).
    pub fn create_spd_workspace(&self, max_dim: usize) -> Result<SpdWorkspace> {
        SpdWorkspace::new_unchecked_handshake(max_dim)
    }

    /// Creates a pre-allocated warm-starting dense ProxQP solver (fixed variable
    /// dimension `cap_n` in `1..=24`, `cap_eq <= 12`, `cap_ineq <= 96`).
    pub fn create_proxqp_solver(
        &self,
        cap_n: usize,
        cap_eq: usize,
        cap_ineq: usize,
    ) -> Result<ProxQpSolver> {
        ProxQpSolver::new_unchecked_handshake(cap_n, cap_eq, cap_ineq, true)
    }

    /// Creates a pre-allocated dense ProxQP solver with configurable warm-starting.
    pub fn create_proxqp_solver_with_warm_start(
        &self,
        cap_n: usize,
        cap_eq: usize,
        cap_ineq: usize,
        warm_start: bool,
    ) -> Result<ProxQpSolver> {
        ProxQpSolver::new_unchecked_handshake(cap_n, cap_eq, cap_ineq, warm_start)
    }

    /// Validates a row-major dense QP problem through this verified SDK handle.
    #[inline]
    pub fn validate_qp(
        &self,
        problem: &QpProblemView<'_>,
        settings: &QpSettings,
    ) -> Result<core::result::Result<(), QpStatus>> {
        validate_qp(problem, settings)
    }

    /// Independently evaluates unscaled KKT metrics through this verified SDK handle.
    #[inline]
    pub fn evaluate_kkt(
        &self,
        problem: &QpProblemView<'_>,
        x: &[f64],
        dual_eq: &[f64],
        dual_ineq: &[f64],
        dual_lb: &[f64],
        dual_ub: &[f64],
    ) -> Result<QpKktMetrics> {
        evaluate_kkt(problem, x, dual_eq, dual_ineq, dual_lb, dual_ub)
    }

    /// Verifies a Farkas primal-infeasibility certificate through this verified SDK handle.
    #[inline]
    pub fn verify_primal_infeasibility_certificate(
        &self,
        problem: &QpProblemView<'_>,
        dual_eq: &[f64],
        dual_ineq: &[f64],
        dual_lb: &[f64],
        dual_ub: &[f64],
    ) -> Result<bool> {
        verify_primal_infeasibility_certificate(problem, dual_eq, dual_ineq, dual_lb, dual_ub)
    }

    /// Creates a pre-allocated real-time Coal GJK/EPA solver with default tolerances.
    #[inline]
    pub fn create_collision_solver(&self) -> Result<CollisionSolver> {
        CollisionSolver::new_unchecked_handshake(None)
    }

    /// Creates a pre-allocated real-time Coal GJK/EPA solver with custom tolerances.
    #[inline]
    pub fn create_collision_solver_with_config(
        &self,
        config: &CollisionSolverConfig,
    ) -> Result<CollisionSolver> {
        CollisionSolver::new_unchecked_handshake(Some(config))
    }

    /// Creates a pre-allocated broad-phase workspace caching per-shape world
    /// bounding spheres and halfspace planes (`max_shapes` in `1..=65536`).
    #[inline]
    pub fn create_broad_phase_workspace(&self, max_shapes: usize) -> Result<BroadPhaseWorkspace> {
        BroadPhaseWorkspace::new_unchecked_handshake(max_shapes)
    }

    #[inline]
    pub fn create_sphere(&self, radius: f64) -> Result<CollisionShape> {
        CollisionShape::sphere_unchecked(radius)
    }

    #[inline]
    pub fn create_capsule(&self, radius: f64, half_length: f64) -> Result<CollisionShape> {
        CollisionShape::capsule_unchecked(radius, half_length)
    }

    #[inline]
    pub fn create_box(&self, half_extents: [f64; 3]) -> Result<CollisionShape> {
        CollisionShape::box_half_extents_unchecked(half_extents)
    }

    #[inline]
    pub fn create_cylinder(&self, radius: f64, half_length: f64) -> Result<CollisionShape> {
        CollisionShape::cylinder_unchecked(radius, half_length)
    }

    #[inline]
    pub fn create_ellipsoid(&self, radii: [f64; 3]) -> Result<CollisionShape> {
        CollisionShape::ellipsoid_unchecked(radii)
    }

    #[inline]
    pub fn create_halfspace(&self, normal: [f64; 3], offset: f64) -> Result<CollisionShape> {
        CollisionShape::halfspace_unchecked(normal, offset)
    }

    #[inline]
    pub fn create_convex_points(
        &self,
        points: &[[f64; 3]],
        swept_sphere_radius: f64,
    ) -> Result<CollisionShape> {
        CollisionShape::convex_points_unchecked(points, swept_sphere_radius)
    }
}
