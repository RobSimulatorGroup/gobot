use core::ffi::c_void;
use core::mem::size_of;
use core::ptr::NonNull;
use std::alloc::{alloc_zeroed, dealloc, Layout};

use crate::error::{check_status, Error, Result, Status};
use crate::ffi;
use crate::handshake::{verify_fp_environment, verify_handshake, HandshakeRequirements};

/// Maximum dimension supported by `SpdWorkspace` in C ABI v1.0.
pub const MAX_SPD_DIM: usize = ffi::GOBOT_CONTROL_MAX_SPD_DIM as usize;

/// Diagnostics returned by [`SpdWorkspace::solve`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SpdSolveMetrics {
    pub min_pivot: f64,
    pub max_abs_residual: f64,
}

/// Owned, over-aligned byte buffer backing a caller-owned Gobot C ABI workspace.
struct AlignedBuffer {
    ptr: NonNull<u8>,
    layout: Layout,
}

impl AlignedBuffer {
    fn new_zeroed(size: usize, align: usize) -> Result<Self> {
        if size == 0 || !align.is_power_of_two() {
            return Err(Error::new(
                Status::InvalidArgument,
                "AlignedBuffer::new_zeroed",
            ));
        }
        let layout = Layout::from_size_align(size, align)
            .map_err(|_| Error::new(Status::InvalidArgument, "AlignedBuffer::layout"))?;
        // SAFETY: `size > 0` and `align` is a valid power of two validated by `Layout`.
        let raw = unsafe { alloc_zeroed(layout) };
        let ptr = NonNull::new(raw)
            .ok_or_else(|| Error::new(Status::InternalError, "AlignedBuffer::alloc_zeroed"))?;
        Ok(Self { ptr, layout })
    }

    #[inline]
    fn as_mut_ptr(&mut self) -> *mut c_void {
        self.ptr.as_ptr().cast::<c_void>()
    }

    #[inline]
    fn as_ptr(&self) -> *const c_void {
        self.ptr.as_ptr().cast::<c_void>()
    }

    #[inline]
    fn len(&self) -> usize {
        self.layout.size()
    }

    #[inline]
    fn align(&self) -> usize {
        self.layout.align()
    }
}

impl Drop for AlignedBuffer {
    fn drop(&mut self) {
        // SAFETY: `self.ptr` was allocated with `alloc_zeroed(self.layout)`.
        unsafe {
            dealloc(self.ptr.as_ptr(), self.layout);
        }
    }
}

// SAFETY: `AlignedBuffer` exclusively owns its heap block with no interior mutability
// or thread-local state; exclusive `&mut` is required to mutate its bytes.
unsafe impl Send for AlignedBuffer {}
// SAFETY: shared `&AlignedBuffer` permits only read-only inspection (`capacity`, `len`, `align`).
unsafe impl Sync for AlignedBuffer {}

/// Caller-owned, pre-allocated workspace for solving dense `f64` SPD systems
/// `A * x = b` (`1 <= dim <= max_dim <= MAX_SPD_DIM`) with zero hot-loop heap
/// allocations.
pub struct SpdWorkspace {
    buffer: AlignedBuffer,
    max_dim: usize,
}

impl SpdWorkspace {
    /// Allocates and initializes a workspace sized for systems up to `max_dim`.
    ///
    /// Enforces the `control`-profile ABI/feature handshake and calling-thread
    /// IEEE-754 FP environment check before allocating or initializing memory.
    pub fn new(max_dim: usize) -> Result<Self> {
        verify_handshake(&HandshakeRequirements::control_profile())?;
        Self::new_unchecked_handshake(max_dim)
    }

    pub(crate) fn new_unchecked_handshake(max_dim: usize) -> Result<Self> {
        verify_fp_environment()?;
        let max_dim_u32 = u32::try_from(max_dim)
            .map_err(|_| Error::new(Status::CapacityExceeded, "SpdWorkspace::new"))?;

        let mut layout = ffi::GobotWorkspaceLayout::default();
        // SAFETY: `layout` has valid `struct_size`.
        let layout_status = unsafe { ffi::gobot_spd_workspace_layout(max_dim_u32, &mut layout) };
        check_status(layout_status, "gobot_spd_workspace_layout")?;

        let size_bytes = usize::try_from(layout.size_bytes)
            .map_err(|_| Error::new(Status::InternalError, "SpdWorkspace::size_bytes"))?;
        let align_bytes = usize::try_from(layout.align_bytes)
            .map_err(|_| Error::new(Status::InternalError, "SpdWorkspace::align_bytes"))?;

        let mut buffer = AlignedBuffer::new_zeroed(size_bytes, align_bytes)?;
        let ws = ffi::GobotWorkspace {
            struct_size: size_of::<ffi::GobotWorkspace>() as u32,
            reserved0: 0,
            data: buffer.as_mut_ptr(),
            size_bytes: layout.size_bytes,
        };
        // SAFETY: `buffer` satisfies the exact size and alignment returned by `layout`.
        let init_status = unsafe { ffi::gobot_spd_workspace_init(max_dim_u32, ws) };
        check_status(init_status, "gobot_spd_workspace_init")?;

        Ok(Self { buffer, max_dim })
    }

    /// Maximum matrix dimension this workspace was initialized for.
    #[inline]
    pub const fn capacity(&self) -> usize {
        self.max_dim
    }

    /// Queries the native C ABI to validate the workspace header and return its capacity.
    pub fn verified_capacity(&self) -> Result<usize> {
        let ws = ffi::GobotWorkspace {
            struct_size: size_of::<ffi::GobotWorkspace>() as u32,
            reserved0: 0,
            data: self.buffer.as_ptr() as *mut c_void,
            size_bytes: self.buffer.len() as u64,
        };
        let mut cap = 0u32;
        // SAFETY: `gobot_spd_workspace_capacity` takes a `const gobot_workspace_t*` and only reads.
        let status = unsafe { ffi::gobot_spd_workspace_capacity(&ws, &mut cap) };
        check_status(status, "gobot_spd_workspace_capacity")?;
        Ok(cap as usize)
    }

    /// Byte size of the caller-owned aligned buffer.
    #[inline]
    pub fn buffer_len_bytes(&self) -> usize {
        self.buffer.len()
    }

    /// Alignment in bytes of the caller-owned buffer.
    #[inline]
    pub fn buffer_align_bytes(&self) -> usize {
        self.buffer.align()
    }

    /// Solves a symmetric positive-definite system `A * x = b` in strict IEEE-754 `f64`
    /// using this pre-allocated workspace with **zero heap allocations**.
    ///
    /// - Verifies the executing thread's IEEE-754 FP control state (`FE_TONEAREST`,
    ///   no FTZ/DAZ) on every call before solving; returns [`Status::FpEnvError`]
    ///   without modifying `x_out` if violated (safe across thread moves and
    ///   mid-flight FP-environment mutations).
    /// - `a_col_major` must have length `dim * dim` (column-major storage).
    /// - `b` and `x_out` must each have length `dim`.
    /// - On any error, `x_out` is left unmodified.
    pub fn solve(
        &mut self,
        dim: usize,
        a_col_major: &[f64],
        b: &[f64],
        x_out: &mut [f64],
    ) -> Result<SpdSolveMetrics> {
        let dim_u32 = u32::try_from(dim)
            .map_err(|_| Error::new(Status::CapacityExceeded, "SpdWorkspace::solve"))?;

        let mut ws = ffi::GobotWorkspace {
            struct_size: size_of::<ffi::GobotWorkspace>() as u32,
            reserved0: 0,
            data: self.buffer.as_mut_ptr(),
            size_bytes: self.buffer.len() as u64,
        };
        let desc = ffi::GobotSpdSolveDesc {
            struct_size: size_of::<ffi::GobotSpdSolveDesc>() as u32,
            dim: dim_u32,
            a_col_major: a_col_major.as_ptr(),
            a_len: a_col_major.len() as u64,
            b: b.as_ptr(),
            b_len: b.len() as u64,
            x_out: x_out.as_mut_ptr(),
            x_len: x_out.len() as u64,
        };
        let mut metrics = ffi::GobotSpdSolveMetrics::default();

        // SAFETY: `&mut self` guarantees exclusive workspace access; Rust's borrow rules
        // guarantee `x_out` does not alias `a_col_major`, `b`, or `self.buffer`.
        let status = unsafe { ffi::gobot_spd_solve(&mut ws, &desc, &mut metrics) };
        check_status(status, "gobot_spd_solve")?;

        Ok(SpdSolveMetrics {
            min_pivot: metrics.min_pivot,
            max_abs_residual: metrics.max_abs_residual,
        })
    }
}
