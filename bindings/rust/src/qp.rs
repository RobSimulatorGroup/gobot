//! Safe Rust dense QP solver, independent unscaled KKT evaluator, and exact
//! Shewchuk expansion Farkas certifier backed by Gobot's C ABI v1.1.
//!
//! All matrices (`h`, `a_eq`, `a_ineq`) use **row-major** storage matching
//! robotics whole-body control conventions with zero hot-loop transposition.

use core::ffi::CStr;
use core::fmt;
use core::mem::size_of;
use core::ptr::{null, null_mut, NonNull};

use crate::error::{check_status, Error, Result, Status};
use crate::ffi;
use crate::handshake::ensure_control_profile_handshake;
use crate::ControlSdk;

/// Maximum decision variables (`1 <= n <= MAX_QP_VARS`).
pub const MAX_QP_VARS: usize = ffi::GOBOT_QP_MAX_VARS;
/// Maximum equality constraints (`m_eq <= MAX_QP_EQ`).
pub const MAX_QP_EQ: usize = ffi::GOBOT_QP_MAX_EQ;
/// Maximum general linear inequality constraints (`m_ineq <= MAX_QP_INEQ`).
pub const MAX_QP_INEQ: usize = ffi::GOBOT_QP_MAX_INEQ;

/// Certified mathematical QP termination status (distinct from C ABI [`Status`]).
///
/// Downstream controllers MUST treat every non-[`QpStatus::Optimal`] result
/// (`Infeasible`, `MaxIter`, `NumericalError`) as a hold/stop condition and
/// must never relax hard constraints.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum QpStatus {
    /// Converged to an independently KKT-verified primal-dual optimum.
    Optimal,
    /// Constraints are provably inconsistent (trivial contradiction or exact
    /// Shewchuk expansion Farkas certificate verified).
    Infeasible,
    /// Reached `max_iter` without finding a KKT-verified primal-dual optimum.
    MaxIter,
    /// Non-finite/non-SPD problem data, uncertified backend status, or
    /// numerical breakdown.
    NumericalError,
}

impl QpStatus {
    #[inline]
    pub(crate) const fn from_raw(raw: ffi::GobotQpStatus) -> Self {
        match raw {
            ffi::GOBOT_QP_STATUS_OPTIMAL => Self::Optimal,
            ffi::GOBOT_QP_STATUS_INFEASIBLE => Self::Infeasible,
            ffi::GOBOT_QP_STATUS_MAX_ITER => Self::MaxIter,
            _ => Self::NumericalError,
        }
    }

    #[inline]
    pub const fn to_raw(self) -> i32 {
        match self {
            Self::Optimal => ffi::GOBOT_QP_STATUS_OPTIMAL,
            Self::Infeasible => ffi::GOBOT_QP_STATUS_INFEASIBLE,
            Self::MaxIter => ffi::GOBOT_QP_STATUS_MAX_ITER,
            Self::NumericalError => ffi::GOBOT_QP_STATUS_NUMERICAL_ERROR,
        }
    }

    /// Returns the static ASCII status name from the native C ABI.
    pub fn as_str(self) -> &'static str {
        // SAFETY: `gobot_qp_status_string` always returns a static NUL-terminated string.
        let ptr = unsafe { ffi::gobot_qp_status_string(self.to_raw()) };
        if ptr.is_null() {
            return "UNKNOWN";
        }
        // SAFETY: `ptr` points to a valid static C string.
        unsafe { CStr::from_ptr(ptr) }.to_str().unwrap_or("UNKNOWN")
    }
}

impl fmt::Display for QpStatus {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Raw ProxSuite dense backend termination code recorded for diagnostics.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum QpBackendStatus {
    NotRun,
    Solved,
    MaxIterReached,
    PrimalInfeasible,
    SolvedClosestPrimalFeasible,
    DualInfeasible,
    Unknown,
}

impl QpBackendStatus {
    #[inline]
    pub(crate) const fn from_raw(raw: ffi::GobotQpBackendStatus) -> Self {
        match raw {
            ffi::GOBOT_QP_BACKEND_SOLVED => Self::Solved,
            ffi::GOBOT_QP_BACKEND_MAX_ITER_REACHED => Self::MaxIterReached,
            ffi::GOBOT_QP_BACKEND_PRIMAL_INFEASIBLE => Self::PrimalInfeasible,
            ffi::GOBOT_QP_BACKEND_SOLVED_CLOSEST_PRIMAL_FEASIBLE => {
                Self::SolvedClosestPrimalFeasible
            }
            ffi::GOBOT_QP_BACKEND_DUAL_INFEASIBLE => Self::DualInfeasible,
            ffi::GOBOT_QP_BACKEND_NOT_RUN => Self::NotRun,
            _ => Self::Unknown,
        }
    }

    #[inline]
    pub const fn to_raw(self) -> i32 {
        match self {
            Self::Solved => ffi::GOBOT_QP_BACKEND_SOLVED,
            Self::MaxIterReached => ffi::GOBOT_QP_BACKEND_MAX_ITER_REACHED,
            Self::PrimalInfeasible => ffi::GOBOT_QP_BACKEND_PRIMAL_INFEASIBLE,
            Self::SolvedClosestPrimalFeasible => {
                ffi::GOBOT_QP_BACKEND_SOLVED_CLOSEST_PRIMAL_FEASIBLE
            }
            Self::DualInfeasible => ffi::GOBOT_QP_BACKEND_DUAL_INFEASIBLE,
            Self::NotRun => ffi::GOBOT_QP_BACKEND_NOT_RUN,
            Self::Unknown => ffi::GOBOT_QP_BACKEND_UNKNOWN,
        }
    }

    /// Returns the static ASCII backend status name from the native C ABI.
    pub fn as_str(self) -> &'static str {
        // SAFETY: `gobot_qp_backend_status_string` always returns a static C string.
        let ptr = unsafe { ffi::gobot_qp_backend_status_string(self.to_raw()) };
        if ptr.is_null() {
            return "UNKNOWN";
        }
        // SAFETY: `ptr` points to a valid static C string.
        unsafe { CStr::from_ptr(ptr) }.to_str().unwrap_or("UNKNOWN")
    }
}

impl fmt::Display for QpBackendStatus {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Dense QP solver settings and independent unscaled KKT acceptance tolerances.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QpSettings {
    pub max_iter: usize,
    pub eps_abs: f64,
    pub eps_rel: f64,
    pub check_duality_gap: bool,
    pub eq_tol: f64,
    pub ineq_tol: f64,
    pub dual_tol: f64,
    pub sym_tol: f64,
    pub spd_tol: f64,
}

impl Default for QpSettings {
    fn default() -> Self {
        Self {
            max_iter: 100,
            eps_abs: 1e-9,
            eps_rel: 0.0,
            check_duality_gap: true,
            eq_tol: 1e-6,
            ineq_tol: 1e-6,
            dual_tol: 1e-5,
            sym_tol: 1e-10,
            spd_tol: 1e-14,
        }
    }
}

impl QpSettings {
    #[inline]
    fn to_raw(self, context: &'static str) -> Result<ffi::GobotQpSettings> {
        let max_iter = u32::try_from(self.max_iter)
            .map_err(|_| Error::new(Status::InvalidArgument, context))?;
        Ok(ffi::GobotQpSettings {
            struct_size: size_of::<ffi::GobotQpSettings>() as u32,
            max_iter,
            check_duality_gap: u32::from(self.check_duality_gap),
            reserved0: 0,
            eps_abs: self.eps_abs,
            eps_rel: self.eps_rel,
            eq_tol: self.eq_tol,
            ineq_tol: self.ineq_tol,
            dual_tol: self.dual_tol,
            sym_tol: self.sym_tol,
            spd_tol: self.spd_tol,
        })
    }
}

/// Borrowed **row-major** view of a dense strictly convex quadratic program:
///
/// ```text
/// min_x  0.5 * x^T H x + g^T x
/// s.t.   A_eq   x =  b_eq
///        A_ineq x <= u_ineq
///        lb <= x <= ub
/// ```
///
/// - `lb: None` means unbounded below; `Some(lb)` requires `lb.len() == n`
///   with `-f64::INFINITY` permitted per coordinate.
/// - `ub: None` means unbounded above; `Some(ub)` requires `ub.len() == n`
///   with `+f64::INFINITY` permitted per coordinate.
#[derive(Clone, Copy, Debug)]
pub struct QpProblemView<'a> {
    pub n: usize,
    /// Row-major `n * n` symmetric positive-definite Hessian `H`.
    pub h: &'a [f64],
    /// Linear objective term `g` (`n`).
    pub g: &'a [f64],
    /// Row-major `m_eq * n` equality matrix `A_eq`.
    pub a_eq: &'a [f64],
    /// Equality RHS `b_eq` (`m_eq`).
    pub b_eq: &'a [f64],
    /// Row-major `m_ineq * n` inequality matrix `A_ineq`.
    pub a_ineq: &'a [f64],
    /// Inequality upper bounds `u_ineq` (`m_ineq`).
    pub u_ineq: &'a [f64],
    /// Optional lower box bounds (`n`).
    pub lb: Option<&'a [f64]>,
    /// Optional upper box bounds (`n`).
    pub ub: Option<&'a [f64]>,
}

impl QpProblemView<'_> {
    #[inline]
    fn to_raw(self, context: &'static str) -> Result<ffi::GobotQpProblem> {
        let n = u32::try_from(self.n).map_err(|_| Error::new(Status::CapacityExceeded, context))?;
        let m_eq = u32::try_from(self.b_eq.len())
            .map_err(|_| Error::new(Status::CapacityExceeded, context))?;
        let m_ineq = u32::try_from(self.u_ineq.len())
            .map_err(|_| Error::new(Status::CapacityExceeded, context))?;
        let (lb_ptr, lb_len) = match self.lb {
            Some(s) => (s.as_ptr(), s.len() as u64),
            None => (null(), 0),
        };
        let (ub_ptr, ub_len) = match self.ub {
            Some(s) => (s.as_ptr(), s.len() as u64),
            None => (null(), 0),
        };
        Ok(ffi::GobotQpProblem {
            struct_size: size_of::<ffi::GobotQpProblem>() as u32,
            n,
            m_eq,
            m_ineq,
            h_row_major: self.h.as_ptr(),
            h_len: self.h.len() as u64,
            g: self.g.as_ptr(),
            g_len: self.g.len() as u64,
            a_eq_row_major: self.a_eq.as_ptr(),
            a_eq_len: self.a_eq.len() as u64,
            b_eq: self.b_eq.as_ptr(),
            b_eq_len: self.b_eq.len() as u64,
            a_ineq_row_major: self.a_ineq.as_ptr(),
            a_ineq_len: self.a_ineq.len() as u64,
            u_ineq: self.u_ineq.as_ptr(),
            u_ineq_len: self.u_ineq.len() as u64,
            lb: lb_ptr,
            lb_len,
            ub: ub_ptr,
            ub_len,
        })
    }
}

/// Independently evaluated unscaled KKT residual metrics.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct QpKktMetrics {
    pub primal_eq_residual: f64,
    pub primal_ineq_violation: f64,
    pub dual_stationarity_residual: f64,
    pub dual_sign_violation: f64,
    pub complementarity_residual: f64,
    pub objective_value: f64,
}

impl QpKktMetrics {
    /// Sentinel metrics indicating invalid / uncertified inputs (never satisfies optimal).
    pub const fn invalid() -> Self {
        Self {
            primal_eq_residual: f64::INFINITY,
            primal_ineq_violation: f64::INFINITY,
            dual_stationarity_residual: f64::INFINITY,
            dual_sign_violation: f64::INFINITY,
            complementarity_residual: f64::INFINITY,
            objective_value: f64::INFINITY,
        }
    }

    #[inline]
    fn from_raw(raw: ffi::GobotQpKktMetrics) -> Self {
        Self {
            primal_eq_residual: raw.primal_eq_residual,
            primal_ineq_violation: raw.primal_ineq_violation,
            dual_stationarity_residual: raw.dual_stationarity_residual,
            dual_sign_violation: raw.dual_sign_violation,
            complementarity_residual: raw.complementarity_residual,
            objective_value: raw.objective_value,
        }
    }

    #[inline]
    fn to_raw(self) -> ffi::GobotQpKktMetrics {
        ffi::GobotQpKktMetrics {
            struct_size: size_of::<ffi::GobotQpKktMetrics>() as u32,
            reserved0: 0,
            primal_eq_residual: self.primal_eq_residual,
            primal_ineq_violation: self.primal_ineq_violation,
            dual_stationarity_residual: self.dual_stationarity_residual,
            dual_sign_violation: self.dual_sign_violation,
            complementarity_residual: self.complementarity_residual,
            objective_value: self.objective_value,
        }
    }

    /// Checks whether all KKT metrics are finite and satisfy `settings` tolerances
    /// using Gobot's C++ certifier (enforcing the mandatory compile-time handshake
    /// and active-thread IEEE-754 FP guard).
    pub fn satisfies_optimal(
        &self,
        problem: &QpProblemView<'_>,
        x: &[f64],
        settings: &QpSettings,
    ) -> Result<bool> {
        ensure_control_profile_handshake()?;
        let raw_kkt = self.to_raw();
        let raw_prob = problem.to_raw("gobot_qp_kkt_satisfies_optimal")?;
        let raw_set = settings.to_raw("gobot_qp_kkt_satisfies_optimal")?;
        let mut ok_u32 = 0u32;
        // SAFETY: all pointers reference valid live stack structs and caller slices.
        let status = unsafe {
            ffi::gobot_qp_kkt_satisfies_optimal(
                &raw_kkt,
                &raw_prob,
                x.as_ptr(),
                x.len() as u64,
                &raw_set,
                &mut ok_u32,
            )
        };
        check_status(status, "gobot_qp_kkt_satisfies_optimal")?;
        Ok(ok_u32 != 0)
    }
}

/// Fixed-capacity primal-dual dense QP solution (zero heap allocations).
#[derive(Clone, Copy, Debug)]
pub struct QpSolution {
    pub status: QpStatus,
    pub backend_status: QpBackendStatus,
    pub n: usize,
    pub m_eq: usize,
    pub m_ineq: usize,
    pub iterations: usize,
    pub kkt: QpKktMetrics,
    pub x: [f64; MAX_QP_VARS],
    pub dual_eq: [f64; MAX_QP_EQ],
    pub dual_ineq: [f64; MAX_QP_INEQ],
    pub dual_lb: [f64; MAX_QP_VARS],
    pub dual_ub: [f64; MAX_QP_VARS],
}

impl Default for QpSolution {
    fn default() -> Self {
        Self {
            status: QpStatus::NumericalError,
            backend_status: QpBackendStatus::NotRun,
            n: 0,
            m_eq: 0,
            m_ineq: 0,
            iterations: 0,
            kkt: QpKktMetrics::invalid(),
            x: [0.0; MAX_QP_VARS],
            dual_eq: [0.0; MAX_QP_EQ],
            dual_ineq: [0.0; MAX_QP_INEQ],
            dual_lb: [0.0; MAX_QP_VARS],
            dual_ub: [0.0; MAX_QP_VARS],
        }
    }
}

impl QpSolution {
    #[inline]
    fn from_raw(raw: ffi::GobotQpSolution) -> Self {
        Self {
            status: QpStatus::from_raw(raw.qp_status),
            backend_status: QpBackendStatus::from_raw(raw.raw_backend_status),
            n: (raw.n as usize).min(MAX_QP_VARS),
            m_eq: (raw.m_eq as usize).min(MAX_QP_EQ),
            m_ineq: (raw.m_ineq as usize).min(MAX_QP_INEQ),
            iterations: raw.iterations as usize,
            kkt: QpKktMetrics::from_raw(raw.kkt),
            x: raw.x,
            dual_eq: raw.dual_eq,
            dual_ineq: raw.dual_ineq,
            dual_lb: raw.dual_lb,
            dual_ub: raw.dual_ub,
        }
    }

    #[inline]
    pub fn primal(&self) -> &[f64] {
        &self.x[..self.n]
    }

    #[inline]
    pub fn dual_eq(&self) -> &[f64] {
        &self.dual_eq[..self.m_eq]
    }

    #[inline]
    pub fn dual_ineq(&self) -> &[f64] {
        &self.dual_ineq[..self.m_ineq]
    }

    #[inline]
    pub fn dual_lb(&self) -> &[f64] {
        &self.dual_lb[..self.n]
    }

    #[inline]
    pub fn dual_ub(&self) -> &[f64] {
        &self.dual_ub[..self.n]
    }
}

/// Validates a row-major dense QP problem (finiteness, Hessian symmetry & SPD via
/// zero-allocation stack Cholesky, and trivial box / strictly-zero-row contradictions).
///
/// - Returns `Err(Error)` on C ABI, buffer-dimension, capacity, or FP-environment errors.
/// - Returns `Ok(Ok(()))` when the problem is mathematically well-posed.
/// - Returns `Ok(Err(QpStatus::Infeasible | QpStatus::NumericalError))` when rejected.
pub fn validate_qp(
    problem: &QpProblemView<'_>,
    settings: &QpSettings,
) -> Result<core::result::Result<(), QpStatus>> {
    ensure_control_profile_handshake()?;
    let raw_prob = problem.to_raw("gobot_qp_validate")?;
    let raw_set = settings.to_raw("gobot_qp_validate")?;
    let mut is_valid = 0u32;
    let mut reject = ffi::GOBOT_QP_STATUS_NUMERICAL_ERROR;
    // SAFETY: valid pointers to stack structs and live problem slices.
    let status = unsafe { ffi::gobot_qp_validate(&raw_prob, &raw_set, &mut is_valid, &mut reject) };
    check_status(status, "gobot_qp_validate")?;
    if is_valid != 0 {
        Ok(Ok(()))
    } else {
        Ok(Err(QpStatus::from_raw(reject)))
    }
}

/// Independently evaluates unscaled KKT metrics directly from the original QP definition
/// (with subnormal row pre-normalization and calling-thread FP-environment guard).
pub fn evaluate_kkt(
    problem: &QpProblemView<'_>,
    x: &[f64],
    dual_eq: &[f64],
    dual_ineq: &[f64],
    dual_lb: &[f64],
    dual_ub: &[f64],
) -> Result<QpKktMetrics> {
    ensure_control_profile_handshake()?;
    let raw_prob = problem.to_raw("gobot_qp_evaluate_kkt")?;
    let raw_duals = ffi::GobotQpDualView {
        struct_size: size_of::<ffi::GobotQpDualView>() as u32,
        reserved0: 0,
        dual_eq: dual_eq.as_ptr(),
        dual_eq_len: dual_eq.len() as u64,
        dual_ineq: dual_ineq.as_ptr(),
        dual_ineq_len: dual_ineq.len() as u64,
        dual_lb: dual_lb.as_ptr(),
        dual_lb_len: dual_lb.len() as u64,
        dual_ub: dual_ub.as_ptr(),
        dual_ub_len: dual_ub.len() as u64,
    };
    let mut out_kkt = ffi::GobotQpKktMetrics::default();
    // SAFETY: valid pointers to stack structs and live slices.
    let status = unsafe {
        ffi::gobot_qp_evaluate_kkt(
            &raw_prob,
            x.as_ptr(),
            x.len() as u64,
            &raw_duals,
            &mut out_kkt,
        )
    };
    check_status(status, "gobot_qp_evaluate_kkt")?;
    Ok(QpKktMetrics::from_raw(out_kkt))
}

/// Independently verifies a Farkas primal-infeasibility certificate using Gobot's
/// zero-allocation exact Shewchuk floating-point expansion certifier (`-ffp-contract=off`
/// with explicit `std::fma()`, zero heuristic tolerance on unbounded coordinates, and
/// active-thread IEEE-754 FP guard).
pub fn verify_primal_infeasibility_certificate(
    problem: &QpProblemView<'_>,
    dual_eq: &[f64],
    dual_ineq: &[f64],
    dual_lb: &[f64],
    dual_ub: &[f64],
) -> Result<bool> {
    ensure_control_profile_handshake()?;
    let raw_prob = problem.to_raw("gobot_qp_verify_farkas")?;
    let raw_duals = ffi::GobotQpDualView {
        struct_size: size_of::<ffi::GobotQpDualView>() as u32,
        reserved0: 0,
        dual_eq: dual_eq.as_ptr(),
        dual_eq_len: dual_eq.len() as u64,
        dual_ineq: dual_ineq.as_ptr(),
        dual_ineq_len: dual_ineq.len() as u64,
        dual_lb: dual_lb.as_ptr(),
        dual_lb_len: dual_lb.len() as u64,
        dual_ub: dual_ub.as_ptr(),
        dual_ub_len: dual_ub.len() as u64,
    };
    let mut certified = 0u32;
    // SAFETY: valid pointers to stack structs and live slices.
    let status = unsafe { ffi::gobot_qp_verify_farkas(&raw_prob, &raw_duals, &mut certified) };
    check_status(status, "gobot_qp_verify_farkas")?;
    Ok(certified != 0)
}

/// Pre-allocated dense ProxQP solver instance (`Send`, intentionally `!Sync`).
///
/// Construct once before entering the realtime control loop (`cap_n` fixed in `1..=24`,
/// `cap_eq <= 12`, `cap_ineq <= 96`). Every subsequent [`ProxQpSolver::solve`] whose
/// problem dimensions satisfy `problem.n == cap_n`, `m_eq <= cap_eq`, `m_ineq <= cap_ineq`
/// executes with zero Rust, C++, Eigen, or libc heap allocations.
///
/// # Thread Ownership Contract
/// `ProxQpSolver` implements `Send` so it may be created on a host thread and moved to a
/// dedicated realtime worker thread, and intentionally does **not** implement `Sync`
/// (`solve` / `reset` require `&mut self`). Every `solve` independently validates the
/// active executing thread's IEEE-754 FP control state (`FE_TONEAREST`, zero FTZ/DAZ).
///
/// ```compile_fail
/// fn assert_sync<T: Sync>() {}
/// assert_sync::<gobot::ProxQpSolver>();
/// ```
pub struct ProxQpSolver {
    handle: NonNull<ffi::GobotQpSolver>,
    cap_n: usize,
    cap_eq: usize,
    cap_ineq: usize,
    warm_start: bool,
    last_backend_status: QpBackendStatus,
}

// SAFETY: `gobot_qp_solver_t` owns all its buffers exclusively with no shared mutable globals,
// and `&mut self` prevents concurrent access to the same handle.
unsafe impl Send for ProxQpSolver {}

impl Drop for ProxQpSolver {
    fn drop(&mut self) {
        // SAFETY: `self.handle` was allocated by `gobot_qp_solver_create` and is destroyed once.
        unsafe { ffi::gobot_qp_solver_destroy(self.handle.as_ptr()) };
    }
}

impl ProxQpSolver {
    /// Connects via [`ControlSdk::connect`] and creates a pre-allocated warm-starting
    /// dense ProxQP solver.
    pub fn new(cap_n: usize, cap_eq: usize, cap_ineq: usize) -> Result<Self> {
        Self::with_warm_start(cap_n, cap_eq, cap_ineq, true)
    }

    /// Connects via [`ControlSdk::connect`] and creates a pre-allocated dense ProxQP
    /// solver with configurable warm-starting.
    pub fn with_warm_start(
        cap_n: usize,
        cap_eq: usize,
        cap_ineq: usize,
        warm_start: bool,
    ) -> Result<Self> {
        let _sdk = ControlSdk::connect()?;
        Self::new_unchecked_handshake(cap_n, cap_eq, cap_ineq, warm_start)
    }

    pub(crate) fn new_unchecked_handshake(
        cap_n: usize,
        cap_eq: usize,
        cap_ineq: usize,
        warm_start: bool,
    ) -> Result<Self> {
        let cap_n_u32 = u32::try_from(cap_n)
            .map_err(|_| Error::new(Status::CapacityExceeded, "gobot_qp_solver_create"))?;
        let cap_eq_u32 = u32::try_from(cap_eq)
            .map_err(|_| Error::new(Status::CapacityExceeded, "gobot_qp_solver_create"))?;
        let cap_ineq_u32 = u32::try_from(cap_ineq)
            .map_err(|_| Error::new(Status::CapacityExceeded, "gobot_qp_solver_create"))?;

        let mut raw_ptr: *mut ffi::GobotQpSolver = null_mut();
        // SAFETY: valid out-pointer; C ABI checks FP env and capacity bounds.
        let status = unsafe {
            ffi::gobot_qp_solver_create(
                cap_n_u32,
                cap_eq_u32,
                cap_ineq_u32,
                u32::from(warm_start),
                &mut raw_ptr,
            )
        };
        check_status(status, "gobot_qp_solver_create")?;
        let handle = NonNull::new(raw_ptr)
            .ok_or_else(|| Error::new(Status::InternalError, "gobot_qp_solver_create"))?;
        Ok(Self {
            handle,
            cap_n,
            cap_eq,
            cap_ineq,
            warm_start,
            last_backend_status: QpBackendStatus::NotRun,
        })
    }

    /// Fixed primal variable dimension and maximum equality/inequality capacities.
    #[inline]
    pub const fn capacity(&self) -> (usize, usize, usize) {
        (self.cap_n, self.cap_eq, self.cap_ineq)
    }

    /// Queries the native C ABI for this handle's verified `(cap_n, cap_eq, cap_ineq, warm_start)`.
    pub fn verified_capacity(&self) -> Result<(usize, usize, usize, bool)> {
        let mut n = 0u32;
        let mut eq = 0u32;
        let mut ineq = 0u32;
        let mut ws = 0u32;
        // SAFETY: `self.handle` is valid for the lifetime of `self`.
        let status = unsafe {
            ffi::gobot_qp_solver_capacity(self.handle.as_ptr(), &mut n, &mut eq, &mut ineq, &mut ws)
        };
        check_status(status, "gobot_qp_solver_capacity")?;
        Ok((n as usize, eq as usize, ineq as usize, ws != 0))
    }

    /// Whether warm-starting across consecutive `Optimal` solves is enabled.
    #[inline]
    pub const fn warm_start_enabled(&self) -> bool {
        self.warm_start
    }

    /// Raw ProxSuite backend termination status recorded during the most recent `solve()`.
    #[inline]
    pub const fn last_backend_status(&self) -> QpBackendStatus {
        self.last_backend_status
    }

    /// Explicitly clears internal warm-start and active-set solver history.
    pub fn reset(&mut self) -> Result<()> {
        // SAFETY: exclusive `&mut self` access to valid native solver handle.
        let status = unsafe { ffi::gobot_qp_solver_reset(self.handle.as_ptr()) };
        check_status(status, "gobot_qp_solver_reset")
    }

    /// Solves `problem` under `settings` with zero heap allocations and independent
    /// unscaled KKT / exact Shewchuk Farkas certification.
    ///
    /// - Returns `Err(Error)` on ABI, dimension, capacity, or executing-thread
    ///   IEEE-754 FP environment errors (`Status::FpEnvError`).
    /// - Returns `Ok(QpSolution)` for all mathematically evaluated outcomes with
    ///   strict failure output hygiene:
    ///   - `Optimal`: certified `primal()` and `dual_*()` plus diagnostics.
    ///   - `Infeasible`: `primal()` zeroed; certified Farkas `dual_*()` are retained when
    ///     proven by the backend (`backend_status == QpBackendStatus::PrimalInfeasible`),
    ///     whereas trivial box or strictly-zero-row contradictions rejected during
    ///     pre-validation (`backend_status == QpBackendStatus::NotRun`) leave `dual_*()`
    ///     zeroed because no backend Farkas vector is produced.
    ///   - `MaxIter` / `NumericalError`: both `primal()` and `dual_*()` zeroed (never leaks
    ///     prior warm-start iterates or uncertified duals); diagnostics retained.
    pub fn solve(
        &mut self,
        problem: &QpProblemView<'_>,
        settings: &QpSettings,
    ) -> Result<QpSolution> {
        let mut out = QpSolution::default();
        self.solve_into(problem, settings, &mut out)?;
        Ok(out)
    }

    /// Zero-copy variant of [`ProxQpSolver::solve`] writing into caller-provided `out`.
    ///
    /// On any `Err(Error)` (including `Status::FpEnvError`, `Status::DimensionMismatch`,
    /// or `Status::CapacityExceeded`), `out` is left completely unmodified.
    pub fn solve_into(
        &mut self,
        problem: &QpProblemView<'_>,
        settings: &QpSettings,
        out: &mut QpSolution,
    ) -> Result<()> {
        let raw_prob = problem.to_raw("gobot_qp_solver_solve")?;
        let raw_set = settings.to_raw("gobot_qp_solver_solve")?;
        let mut raw_sol = ffi::GobotQpSolution::default();
        // SAFETY: exclusive `&mut self` handle and valid stack descriptors/output.
        let status = unsafe {
            ffi::gobot_qp_solver_solve(self.handle.as_ptr(), &raw_prob, &raw_set, &mut raw_sol)
        };
        check_status(status, "gobot_qp_solver_solve")?;
        let sol = QpSolution::from_raw(raw_sol);
        self.last_backend_status = sol.backend_status;
        *out = sol;
        Ok(())
    }
}
