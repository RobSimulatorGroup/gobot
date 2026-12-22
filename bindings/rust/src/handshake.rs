use core::ffi::CStr;
use core::fmt;
use core::hint::black_box;
use core::mem::size_of;
use core::ops::{BitAnd, BitOr};

use crate::error::{check_status, Error, Result, Status};
use crate::ffi;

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
    /// Strict `control`-profile handshake matching the crate's compiled `LINK_MODE`:
    /// requires `CONTROL_F64`, forbids `MUJOCO | RENDERING | PYTHON | CUDA | EDITOR`,
    /// and enforces `SHARED_LIB` matches static vs. shared linkage.
    #[inline]
    pub const fn control_profile() -> Self {
        let base_forbidden = Features::MUJOCO
            .union(Features::RENDERING)
            .union(Features::PYTHON)
            .union(Features::CUDA)
            .union(Features::EDITOR);

        let (required_features, forbidden_features) = match LINK_MODE {
            LinkMode::Shared => (
                Features::CONTROL_F64.union(Features::SHARED_LIB),
                base_forbidden,
            ),
            LinkMode::Static => (
                Features::CONTROL_F64,
                base_forbidden.union(Features::SHARED_LIB),
            ),
        };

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

/// Evaluates explicit `std::fma(a, b, c)` and uncontracted `(a * b) + c` inside
/// Gobot's `-ffp-contract=off` translation unit.
pub fn fma_probe(a: f64, b: f64, c: f64) -> Result<FmaProbeResult> {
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

/// Verifies at runtime that:
/// 1. Explicit `std::fma` preserves exact `-2^-54` residual while uncontracted `(a*b)+c`
///    rounds intermediate products (`-ffp-contract=off` active).
/// 2. Subnormal arithmetic (`f64::MIN_POSITIVE * 0.5`) is preserved in both Rust and
///    `libgobot` (no `crtfastmath.o` FTZ/DAZ contamination).
pub fn verify_fp_environment() -> Result<()> {
    let eps = f64::from_bits(0x3E40_0000_0000_0000); // 2^-27
    let expected_fma = -f64::from_bits(0x3C90_0000_0000_0000); // -2^-54
    let probe = fma_probe(1.0 + eps, 1.0 - eps, -1.0)?;
    if probe.fma != expected_fma || probe.separated != 0.0 {
        return Err(Error::new(
            Status::NumericalError,
            "verify_fp_environment(fma_contraction)",
        ));
    }

    let sub = black_box(f64::MIN_POSITIVE) * black_box(0.5_f64);
    if !sub.is_subnormal() || sub.is_sign_negative() {
        return Err(Error::new(
            Status::NumericalError,
            "verify_fp_environment(host_subnormal_flushed)",
        ));
    }

    let sub_probe = fma_probe(f64::MIN_POSITIVE, 0.5, 0.0)?;
    if sub_probe.fma != sub
        || sub_probe.separated != sub
        || !sub_probe.fma.is_subnormal()
        || !sub_probe.separated.is_subnormal()
    {
        return Err(Error::new(
            Status::NumericalError,
            "verify_fp_environment(native_subnormal_flushed)",
        ));
    }

    Ok(())
}
