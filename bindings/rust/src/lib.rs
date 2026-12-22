//! Safe Rust SDK for Gobot standalone precision control algorithms (C ABI v1.0).
//!
//! # Guarantees
//! - Single Rust dependency hiding private C ABI bindings (`ffi.rs` is private).
//! - Built via Gobot's authoritative CMake `GOB_BUILD_PROFILE=control` (or linked against a
//!   prebuilt control SDK via `GOBOT_LIB_DIR`), defaulting to static `libgobot.a`.
//! - Enforces build-time dynamic-dependency/fast-math audits (in shared mode) and mandatory
//!   startup ABI, build-feature, FMA-contraction, and subnormal handshakes.
//! - Zero hot-loop heap allocations via caller-owned pre-allocated aligned workspaces.

mod error;
mod ffi;
mod handshake;
mod workspace;

pub use crate::error::{Error, Result, Status};
pub use crate::handshake::{
    abi_version, build_features, build_info, fma_probe, verify_fp_environment, verify_handshake,
    version_string, BuildInfo, Features, FmaProbeResult, HandshakeRequirements, LinkMode,
    ABI_MAJOR, ABI_MINOR, LINK_MODE,
};
pub use crate::workspace::{SpdSolveMetrics, SpdWorkspace, MAX_SPD_DIM};

use crate::error::check_status;

/// Verified handle to the linked Gobot standalone control SDK.
///
/// Constructing `ControlSdk` via [`ControlSdk::connect`] executes the mandatory
/// ABI major/minor check, control-profile build-feature check, and calling-thread
/// IEEE-754 FP environment probe (ADR 0062 §2–§3).
///
/// `ControlSdk` may be shared or moved across threads (e.g., initialized on a
/// 500 Hz host thread and used on a 250 Hz worker thread); every workspace
/// creation and numerical solve entry point independently verifies the active
/// executing thread's IEEE-754 FP control state (`FE_TONEAREST`, zero FTZ/DAZ)
/// before computing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ControlSdk {
    info: BuildInfo,
}

impl ControlSdk {
    /// Connects to `libgobot` using the strict `control`-profile handshake matching
    /// [`LINK_MODE`] (`Static` or `Shared`) and validates the IEEE-754 FP environment.
    pub fn connect() -> Result<Self> {
        Self::connect_with(&HandshakeRequirements::control_profile())
    }

    /// Connects to `libgobot` using explicit handshake requirements plus the IEEE-754
    /// FP environment probe.
    pub fn connect_with(req: &HandshakeRequirements) -> Result<Self> {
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
    ///
    /// Verifies the calling thread's IEEE-754 FP control state (`FE_TONEAREST`,
    /// zero FTZ/DAZ) on every call before solving; returns [`Status::FpEnvError`]
    /// if violated.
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
    ///
    /// Verifies the calling thread's IEEE-754 FP environment before allocating
    /// or initializing workspace memory; fails closed with [`Status::FpEnvError`]
    /// if the executing thread has FTZ/DAZ or a non-`FE_TONEAREST` rounding mode.
    pub fn create_spd_workspace(&self, max_dim: usize) -> Result<SpdWorkspace> {
        SpdWorkspace::new_unchecked_handshake(max_dim)
    }
}
