//! Private raw C ABI bindings matching `include/gobot/control/c_api.h` (v1.0).
//!
//! This module is intentionally private to the `gobot` crate so external Rust
//! consumers interact solely through the safe Rust API surface.

use core::ffi::{c_char, c_void};
use core::mem::{align_of, offset_of, size_of};

pub(crate) const GOBOT_CONTROL_ABI_MAJOR: u32 = 1;
pub(crate) const GOBOT_CONTROL_ABI_MINOR: u32 = 0;
pub(crate) const GOBOT_CONTROL_MAX_SPD_DIM: u32 = 64;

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

// Compile-time ABI layout verification matching static_asserts in control_sdk.cpp.
const _: () = {
    assert!(size_of::<GobotStatus>() == 4);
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
    }
};

extern "C" {
    pub(crate) fn gobot_abi_version() -> u32;
    pub(crate) fn gobot_abi_minor_version() -> u32;
    pub(crate) fn gobot_build_features_mask() -> u64;
    pub(crate) fn gobot_version_string() -> *const c_char;
    pub(crate) fn gobot_status_string(status: GobotStatus) -> *const c_char;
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
}
