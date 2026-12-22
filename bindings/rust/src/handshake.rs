use core::ffi::CStr;
use core::fmt;
use core::hint::black_box;
use core::mem::size_of;
use core::ops::{BitAnd, BitOr};
use core::sync::atomic::{AtomicU8, Ordering};

use crate::error::{check_status, Error, Result, Status};
use crate::ffi;

static CONTROL_HANDSHAKE_VERIFIED: AtomicU8 = AtomicU8::new(0);

/// Compiled C ABI major version expected by this crate.
pub const ABI_MAJOR: u32 = ffi::GOBOT_CONTROL_ABI_MAJOR;
/// Minimum C ABI minor version expected by this crate.
pub const ABI_MINOR: u32 = ffi::GOBOT_CONTROL_ABI_MINOR;

/// Native linking mode compiled into this crate by `build.rs`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum LinkMode {
    Static,
    Shared,
}

/// Compile-time link mode active in this build of the `gobot` crate.
#[cfg(gobot_link_shared)]
pub const LINK_MODE: LinkMode = LinkMode::Shared;

/// Compile-time link mode active in this build of the `gobot` crate.
#[cfg(not(gobot_link_shared))]
pub const LINK_MODE: LinkMode = LinkMode::Static;

/// Whether the opt-in C++/Eigen allocation instrumentation (`alloc-check`) is
/// enabled in this build of the `gobot` crate.
#[cfg(gobot_alloc_check)]
pub const ALLOC_CHECK_ENABLED: bool = true;

/// Whether the opt-in C++/Eigen allocation instrumentation (`alloc-check`) is
/// enabled in this build of the `gobot` crate.
#[cfg(not(gobot_alloc_check))]
pub const ALLOC_CHECK_ENABLED: bool = false;

/// Bitmask of native build features reported by `gobot_build_features_mask()`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct Features(u64);

impl Features {
    pub const EMPTY: Self = Self(0);
    pub const CONTROL_F64: Self = Self(ffi::GOBOT_FEATURE_CONTROL_F64);
    pub const MUJOCO: Self = Self(ffi::GOBOT_FEATURE_MUJOCO);
    pub const RENDERING: Self = Self(ffi::GOBOT_FEATURE_RENDERING);
    pub const PYTHON: Self = Self(ffi::GOBOT_FEATURE_PYTHON);
    pub const CUDA: Self = Self(ffi::GOBOT_FEATURE_CUDA);
    pub const EDITOR: Self = Self(ffi::GOBOT_FEATURE_EDITOR);
    pub const ALLOC_CHECK: Self = Self(ffi::GOBOT_FEATURE_ALLOC_CHECK);
    pub const SHARED_LIB: Self = Self(ffi::GOBOT_FEATURE_SHARED_LIB);

    #[inline]
    pub const fn empty() -> Self {
        Self::EMPTY
    }

    #[inline]
    pub const fn from_bits_retain(bits: u64) -> Self {
        Self(bits)
    }

    #[inline]
    pub const fn bits(self) -> u64 {
        self.0
    }

    #[inline]
    pub const fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }

    #[inline]
    pub const fn intersects(self, other: Self) -> bool {
        (self.0 & other.0) != 0
    }

    #[inline]
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    #[inline]
    pub const fn intersection(self, other: Self) -> Self {
        Self(self.0 & other.0)
    }
}

impl BitOr for Features {
    type Output = Self;

    #[inline]
    fn bitor(self, rhs: Self) -> Self::Output {
        self.union(rhs)
    }
}

impl BitAnd for Features {
    type Output = Self;

    #[inline]
    fn bitand(self, rhs: Self) -> Self::Output {
        self.intersection(rhs)
    }
}

impl fmt::Display for Features {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "0x{:016x}", self.0)
    }
}

/// Native build metadata populated by `gobot_get_build_info()` / `gobot_verify_handshake()`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BuildInfo {
    pub abi_major: u32,
    pub abi_minor: u32,
    pub version: (u32, u32, u32),
    pub eigen_version: (u32, u32, u32),
    pub features: Features,
}

impl From<ffi::GobotBuildInfo> for BuildInfo {
    fn from(raw: ffi::GobotBuildInfo) -> Self {
        Self {
            abi_major: raw.abi_major,
            abi_minor: raw.abi_minor,
            version: (raw.version_major, raw.version_minor, raw.version_patch),
            eigen_version: (
                raw.eigen_world_version,
                raw.eigen_major_version,
                raw.eigen_minor_version,
            ),
            features: Features::from_bits_retain(raw.features_mask),
        }
    }
}

/// Handshake contract checked against the linked `libgobot` at startup (ADR 0062 §2).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HandshakeRequirements {
    pub expected_abi_major: u32,
    pub min_abi_minor: u32,
    pub required_features: Features,
    pub forbidden_features: Features,
}

impl HandshakeRequirements {
    /// Strict `control`-profile handshake matching the crate's compiled `LINK_MODE`
    /// and `ALLOC_CHECK_ENABLED`: requires `CONTROL_F64`, forbids
    /// `MUJOCO | RENDERING | PYTHON | CUDA | EDITOR`, enforces `SHARED_LIB` matches
    /// static vs. shared linkage, and enforces `ALLOC_CHECK` matches instrumentation.
    #[inline]
    pub const fn control_profile() -> Self {
        let base_forbidden = Features::MUJOCO
            .union(Features::RENDERING)
            .union(Features::PYTHON)
            .union(Features::CUDA)
            .union(Features::EDITOR);

        let (mut required_features, mut forbidden_features) = match LINK_MODE {
            LinkMode::Shared => (
                Features::CONTROL_F64.union(Features::SHARED_LIB),
                base_forbidden,
            ),
            LinkMode::Static => (
                Features::CONTROL_F64,
                base_forbidden.union(Features::SHARED_LIB),
            ),
        };

        if ALLOC_CHECK_ENABLED {
            required_features = required_features.union(Features::ALLOC_CHECK);
        } else {
            forbidden_features = forbidden_features.union(Features::ALLOC_CHECK);
        }

        Self {
            expected_abi_major: ABI_MAJOR,
            min_abi_minor: ABI_MINOR,
            required_features,
            forbidden_features,
        }
    }

    #[inline]
    pub const fn with_abi_version(mut self, expected_major: u32, min_minor: u32) -> Self {
        self.expected_abi_major = expected_major;
        self.min_abi_minor = min_minor;
        self
    }

    #[inline]
    pub const fn with_required_features(mut self, required: Features) -> Self {
        self.required_features = required;
        self
    }

    #[inline]
    pub const fn with_forbidden_features(mut self, forbidden: Features) -> Self {
        self.forbidden_features = forbidden;
        self
    }
}

/// Result of the IEEE-754 FMA vs. uncontracted multiply-add runtime probe.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FmaProbeResult {
    pub fma: f64,
    pub separated: f64,
}

/// Returns `(abi_major, abi_minor)` reported by the linked `libgobot`.
#[inline]
pub fn abi_version() -> (u32, u32) {
    // SAFETY: pure C getter taking no arguments.
    unsafe { (ffi::gobot_abi_version(), ffi::gobot_abi_minor_version()) }
}

/// Returns the native build-feature bitmask reported by `libgobot`.
#[inline]
pub fn build_features() -> Features {
    // SAFETY: pure C getter taking no arguments.
    Features::from_bits_retain(unsafe { ffi::gobot_build_features_mask() })
}

/// Returns the static version string embedded in `libgobot`.
pub fn version_string() -> &'static str {
    // SAFETY: `gobot_version_string` returns a static NUL-terminated string.
    let ptr = unsafe { ffi::gobot_version_string() };
    if ptr.is_null() {
        return "";
    }
    // SAFETY: `ptr` points to a valid static C string.
    unsafe { CStr::from_ptr(ptr) }.to_str().unwrap_or("")
}

/// Queries full native build metadata via `gobot_get_build_info()`.
pub fn build_info() -> Result<BuildInfo> {
    let mut raw = ffi::GobotBuildInfo::default();
    // SAFETY: `raw` is initialized with `struct_size == sizeof(gobot_build_info_t)`.
    let status = unsafe { ffi::gobot_get_build_info(&mut raw) };
    check_status(status, "gobot_get_build_info")?;
    Ok(BuildInfo::from(raw))
}

/// Executes the mandatory ABI and build-feature handshake against `libgobot`.
///
/// This is a low-level diagnostic verifier that checks the exact requirements passed in
/// `req` without applying any implicit floor; application code should use
/// [`crate::ControlSdk::connect`] or [`crate::ControlSdk::connect_with`].
pub fn verify_handshake(req: &HandshakeRequirements) -> Result<BuildInfo> {
    let raw_req = ffi::GobotHandshakeRequirements {
        struct_size: size_of::<ffi::GobotHandshakeRequirements>() as u32,
        expected_abi_major: req.expected_abi_major,
        min_abi_minor: req.min_abi_minor,
        reserved0: 0,
        required_features: req.required_features.bits(),
        forbidden_features: req.forbidden_features.bits(),
    };
    let mut raw_info = ffi::GobotBuildInfo::default();
    // SAFETY: both structs are valid `#[repr(C)]` descriptors with matching `struct_size`.
    let status = unsafe { ffi::gobot_verify_handshake(&raw_req, &mut raw_info) };
    check_status(status, "gobot_verify_handshake")?;
    Ok(BuildInfo::from(raw_info))
}

/// Enforces the mandatory compile-time `control`-profile ABI and build-feature handshake
/// (`HandshakeRequirements::control_profile()`), caching a verified pass for the lifetime
/// of the process (native ABI version and build features are immutable binary constants).
///
/// - Zero heap allocations on both cold and fast paths.
/// - Failures are never cached.
/// - Does **not** cache executing-thread IEEE-754 FP environment checks, which remain
///   per-call in native code and [`verify_fp_environment`].
#[inline]
pub(crate) fn ensure_control_profile_handshake() -> Result<()> {
    if CONTROL_HANDSHAKE_VERIFIED.load(Ordering::Acquire) == 1 {
        return Ok(());
    }
    verify_handshake(&HandshakeRequirements::control_profile())?;
    CONTROL_HANDSHAKE_VERIFIED.store(1, Ordering::Release);
    Ok(())
}

#[inline]
pub(crate) fn fma_probe_raw(a: f64, b: f64, c: f64) -> Result<FmaProbeResult> {
    let mut fma_out = 0.0_f64;
    let mut sep_out = 0.0_f64;
    // SAFETY: valid non-null stack output pointers.
    let status = unsafe { ffi::gobot_control_fma_probe(a, b, c, &mut fma_out, &mut sep_out) };
    check_status(status, "gobot_control_fma_probe")?;
    Ok(FmaProbeResult {
        fma: fma_out,
        separated: sep_out,
    })
}

/// Evaluates explicit `std::fma(a, b, c)` and uncontracted `(a * b) + c` inside
/// Gobot's `-ffp-contract=off` translation unit after verifying the mandatory
/// compile-time `control`-profile handshake.
pub fn fma_probe(a: f64, b: f64, c: f64) -> Result<FmaProbeResult> {
    ensure_control_profile_handshake()?;
    fma_probe_raw(a, b, c)
}

const SUBNORMAL_HALF_MIN_BITS: u64 = 0x0008_0000_0000_0000; // 2^-1023

/// Pure behavioral Rust-side IEEE-754 `f64` FP-environment check on the calling
/// thread: verifies `FE_TONEAREST` rounding, ties-to-even, subnormal output
/// preservation (no FTZ), and subnormal input preservation (no DAZ).
pub(crate) fn verify_host_fp_environment() -> Result<()> {
    let one = black_box(1.0_f64);
    let neg_one = black_box(-1.0_f64);
    let tiny = black_box(f64::from_bits(0x3C30_0000_0000_0000)); // 2^-60
    if (one + tiny).to_bits() != 1.0_f64.to_bits()
        || (one - tiny).to_bits() != 1.0_f64.to_bits()
        || (neg_one - tiny).to_bits() != (-1.0_f64).to_bits()
        || (neg_one + tiny).to_bits() != (-1.0_f64).to_bits()
    {
        return Err(Error::new(
            Status::FpEnvError,
            "verify_fp_environment(host_rounding_mode)",
        ));
    }

    let half_ulp = black_box(f64::from_bits(0x3CA0_0000_0000_0000)); // 2^-53
    let one_plus_ulp = black_box(f64::from_bits(0x3FF0_0000_0000_0001)); // 1 + 2^-52
    let one_plus_two_ulp = f64::from_bits(0x3FF0_0000_0000_0002); // 1 + 2^-51
    if (one + half_ulp).to_bits() != 1.0_f64.to_bits()
        || (one_plus_ulp + half_ulp).to_bits() != one_plus_two_ulp.to_bits()
    {
        return Err(Error::new(
            Status::FpEnvError,
            "verify_fp_environment(host_ties_to_even)",
        ));
    }

    // FTZ check: normal * normal -> exact subnormal 2^-1023.
    let sub = black_box(f64::MIN_POSITIVE) * black_box(0.5_f64);
    if sub.to_bits() != SUBNORMAL_HALF_MIN_BITS || !sub.is_subnormal() {
        return Err(Error::new(
            Status::FpEnvError,
            "verify_fp_environment(host_subnormal_ftz)",
        ));
    }

    // DAZ check: subnormal input * 2.0 -> MIN_POSITIVE (catches DAZ even when FTZ == 0).
    let sub_in = black_box(f64::from_bits(SUBNORMAL_HALF_MIN_BITS));
    let restored = sub_in * black_box(2.0_f64);
    if restored.to_bits() != f64::MIN_POSITIVE.to_bits() {
        return Err(Error::new(
            Status::FpEnvError,
            "verify_fp_environment(host_subnormal_daz)",
        ));
    }

    Ok(())
}

/// Verifies on the calling thread at runtime that:
/// 1. Native `libgobot` hardware FP control registers and behavioral checks
///    confirm strict `FE_TONEAREST` rounding and zero FTZ/DAZ contamination.
/// 2. Rust host-side arithmetic enforces `FE_TONEAREST`, ties-to-even, and
///    preserves subnormal inputs and outputs (no FTZ/DAZ).
/// 3. Explicit `std::fma` preserves exact `-2^-54` residual while uncontracted
///    `(a * b) + c` rounds intermediate products (`-ffp-contract=off` active).
pub fn verify_fp_environment() -> Result<()> {
    // SAFETY: pure C probe taking no pointer arguments.
    let native_status = unsafe { ffi::gobot_verify_fp_environment() };
    check_status(native_status, "gobot_verify_fp_environment")?;

    verify_host_fp_environment()?;

    let eps = f64::from_bits(0x3E40_0000_0000_0000); // 2^-27
    let expected_fma = -f64::from_bits(0x3C90_0000_0000_0000); // -2^-54
    let probe = fma_probe_raw(1.0 + eps, 1.0 - eps, -1.0)?;
    if probe.fma.to_bits() != expected_fma.to_bits() || probe.separated.to_bits() != 0u64 {
        return Err(Error::new(
            Status::FpEnvError,
            "verify_fp_environment(fma_contraction)",
        ));
    }

    let sub_probe = fma_probe_raw(f64::MIN_POSITIVE, 0.5, 0.0)?;
    if sub_probe.fma.to_bits() != SUBNORMAL_HALF_MIN_BITS
        || sub_probe.separated.to_bits() != SUBNORMAL_HALF_MIN_BITS
    {
        return Err(Error::new(
            Status::FpEnvError,
            "verify_fp_environment(native_subnormal_flushed)",
        ));
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::ffi::c_int;
    use std::thread;

    extern "C" {
        fn fesetround(round: c_int) -> c_int;
        fn fegetround() -> c_int;
    }

    #[cfg(target_arch = "x86_64")]
    const FE_TONEAREST: c_int = 0x0000;
    #[cfg(target_arch = "x86_64")]
    const FE_DOWNWARD: c_int = 0x0400;
    #[cfg(target_arch = "x86_64")]
    const FE_UPWARD: c_int = 0x0800;
    #[cfg(target_arch = "x86_64")]
    const FE_TOWARDZERO: c_int = 0x0C00;

    #[cfg(target_arch = "aarch64")]
    const FE_TONEAREST: c_int = 0x0000_0000;
    #[cfg(target_arch = "aarch64")]
    const FE_UPWARD: c_int = 0x0040_0000;
    #[cfg(target_arch = "aarch64")]
    const FE_DOWNWARD: c_int = 0x0080_0000;
    #[cfg(target_arch = "aarch64")]
    const FE_TOWARDZERO: c_int = 0x00C0_0000;

    #[cfg(target_arch = "x86_64")]
    unsafe fn get_mxcsr() -> u32 {
        let mut val: u32 = 0;
        core::arch::asm!("stmxcsr [{}]", in(reg) &mut val, options(nostack, preserves_flags));
        val
    }

    #[cfg(target_arch = "x86_64")]
    unsafe fn set_mxcsr(val: u32) {
        core::arch::asm!("ldmxcsr [{}]", in(reg) &val, options(nostack, preserves_flags));
    }

    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    #[test]
    fn host_behavioral_probe_catches_all_rounding_and_subnormal_corruptions() {
        // Isolate all FP-environment mutations on a dedicated worker thread.
        thread::spawn(|| {
            assert!(verify_host_fp_environment().is_ok());

            // 1. Non-default rounding modes via standard fesetround.
            // SAFETY: executed on isolated worker thread and restored immediately.
            let orig_round = unsafe { fegetround() };
            assert_eq!(orig_round, FE_TONEAREST);
            for mode in [FE_UPWARD, FE_DOWNWARD, FE_TOWARDZERO] {
                assert_eq!(unsafe { fesetround(mode) }, 0);
                let err = verify_host_fp_environment()
                    .expect_err("behavioral check must reject non-FE_TONEAREST rounding");
                assert_eq!(err.status(), Status::FpEnvError);
                assert_eq!(unsafe { fesetround(orig_round) }, 0);
                assert!(verify_host_fp_environment().is_ok());
            }

            // 2. Architecture-specific FTZ-only, DAZ-only, FTZ+DAZ, and direct MXCSR RC.
            #[cfg(target_arch = "x86_64")]
            unsafe {
                let orig_mxcsr = get_mxcsr();
                for bad_bits in [
                    0x8000_u32, // FTZ only
                    0x0040_u32, // DAZ only
                    0x8040_u32, // FTZ + DAZ
                    0x2000_u32, // MXCSR RC downward (without touching x87 CW)
                    0x4000_u32, // MXCSR RC upward (without touching x87 CW)
                    0x6000_u32, // MXCSR RC toward-zero (without touching x87 CW)
                ] {
                    set_mxcsr((orig_mxcsr & !0xE040_u32) | bad_bits);
                    let err = verify_host_fp_environment()
                        .expect_err("behavioral check must reject MXCSR FTZ/DAZ/RC corruption");
                    assert_eq!(err.status(), Status::FpEnvError);
                    set_mxcsr(orig_mxcsr);
                    assert!(verify_host_fp_environment().is_ok());
                }
            }
        })
        .join()
        .expect("isolated FP worker thread must not panic");
    }
}
