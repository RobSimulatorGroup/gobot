//! Safe Rust interface to Gobot's opt-in C++ `operator new`/`delete` and Eigen
//! `EIGEN_NO_MALLOC` allocation instrumentation (`GOB_CONTROL_ALLOC_CHECK=ON`).
//!
//! When built without the `alloc-check` feature (`GOB_CONTROL_ALLOC_CHECK=OFF`),
//! [`alloc_check_is_enabled`] returns `false` and all counter/probe calls fail
//! closed with [`crate::Status::Unsupported`].

use crate::error::{check_status, Error, Result, Status};
use crate::ffi;
use crate::handshake::{ensure_control_profile_handshake, ALLOC_CHECK_ENABLED};

#[inline]
fn ensure_alloc_check_enabled(context: &'static str) -> Result<()> {
    if !ALLOC_CHECK_ENABLED {
        return Err(Error::new(Status::Unsupported, context));
    }
    ensure_control_profile_handshake()
}

/// Snapshot of C++ `operator new` / `operator delete` and Eigen `EIGEN_NO_MALLOC`
/// instrumentation counters.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AllocCounts {
    pub cpp_new_count: u64,
    pub cpp_delete_count: u64,
    pub eigen_malloc_count: u64,
}

impl AllocCounts {
    #[inline]
    fn from_raw(raw: ffi::GobotAllocCounts) -> Self {
        Self {
            cpp_new_count: raw.cpp_new_count,
            cpp_delete_count: raw.cpp_delete_count,
            eigen_malloc_count: raw.eigen_malloc_count,
        }
    }

    #[inline]
    pub const fn total_allocs(self) -> u64 {
        self.cpp_new_count + self.eigen_malloc_count
    }

    #[inline]
    pub const fn is_zero(self) -> bool {
        self.cpp_new_count == 0 && self.cpp_delete_count == 0 && self.eigen_malloc_count == 0
    }
}

/// Returns `true` iff the linked `libgobot` was compiled with `GOB_CONTROL_ALLOC_CHECK=ON`.
#[inline]
pub fn alloc_check_is_enabled() -> bool {
    // SAFETY: pure C getter taking no arguments.
    unsafe { ffi::gobot_alloc_check_is_enabled() != 0 }
}

/// Enables or disables thread-local C++/Eigen allocation counting outside automatic
/// `SolveAllocScope` kernels (useful when counting companion C++ libraries linked
/// against Gobot's single global allocator owner).
pub fn set_thread_alloc_counting(enabled: bool) -> Result<()> {
    ensure_alloc_check_enabled("gobot_alloc_check_set_thread_enabled")?;
    // SAFETY: pure C setter with boolean 0/1 argument.
    let status = unsafe { ffi::gobot_alloc_check_set_thread_enabled(u32::from(enabled)) };
    check_status(status, "gobot_alloc_check_set_thread_enabled")
}

/// Resets the calling thread's C++ `operator new`/`delete` and Eigen counters.
pub fn reset_thread_alloc_counts() -> Result<()> {
    ensure_alloc_check_enabled("gobot_alloc_check_reset_thread")?;
    // SAFETY: pure C reset call with no pointers.
    let status = unsafe { ffi::gobot_alloc_check_reset_thread() };
    check_status(status, "gobot_alloc_check_reset_thread")
}

/// Reads the calling thread's C++ `operator new`/`delete` and Eigen counters.
pub fn thread_alloc_counts() -> Result<AllocCounts> {
    ensure_alloc_check_enabled("gobot_alloc_check_get_thread")?;
    let mut raw = ffi::GobotAllocCounts::default();
    // SAFETY: `raw` is initialized with matching `struct_size`.
    let status = unsafe { ffi::gobot_alloc_check_get_thread(&mut raw) };
    check_status(status, "gobot_alloc_check_get_thread")?;
    Ok(AllocCounts::from_raw(raw))
}

/// Enables or disables process-wide atomic C++ `operator new`/`delete` and Eigen counting.
pub fn set_global_alloc_counting(enabled: bool) -> Result<()> {
    ensure_alloc_check_enabled("gobot_alloc_check_set_global_enabled")?;
    // SAFETY: pure C atomic setter with 0/1 argument.
    let status = unsafe { ffi::gobot_alloc_check_set_global_enabled(u32::from(enabled)) };
    check_status(status, "gobot_alloc_check_set_global_enabled")
}

/// Resets process-wide atomic C++ `operator new`/`delete` and Eigen counters.
pub fn reset_global_alloc_counts() -> Result<()> {
    ensure_alloc_check_enabled("gobot_alloc_check_reset_global")?;
    // SAFETY: pure C atomic reset call.
    let status = unsafe { ffi::gobot_alloc_check_reset_global() };
    check_status(status, "gobot_alloc_check_reset_global")
}

/// Reads process-wide atomic C++ `operator new`/`delete` and Eigen counters.
pub fn global_alloc_counts() -> Result<AllocCounts> {
    ensure_alloc_check_enabled("gobot_alloc_check_get_global")?;
    let mut raw = ffi::GobotAllocCounts::default();
    // SAFETY: `raw` is initialized with matching `struct_size`.
    let status = unsafe { ffi::gobot_alloc_check_get_global(&mut raw) };
    check_status(status, "gobot_alloc_check_get_global")?;
    Ok(AllocCounts::from_raw(raw))
}

/// Positive-control probe: intentionally allocates an `Eigen::VectorXd` inside `SolveAllocScope`.
pub fn probe_trigger_eigen_alloc() -> Result<f64> {
    ensure_alloc_check_enabled("gobot_alloc_check_probe_eigen")?;
    let mut out = 0.0_f64;
    // SAFETY: valid non-null stack output pointer.
    let status = unsafe { ffi::gobot_alloc_check_probe_eigen(&mut out) };
    check_status(status, "gobot_alloc_check_probe_eigen")?;
    Ok(out)
}

/// Positive-control probe: intentionally allocates/frees scalar and array via C++ `new`/`delete`.
pub fn probe_trigger_cpp_new_alloc() -> Result<f64> {
    ensure_alloc_check_enabled("gobot_alloc_check_probe_cpp_new")?;
    let mut out = 0.0_f64;
    // SAFETY: valid non-null stack output pointer.
    let status = unsafe { ffi::gobot_alloc_check_probe_cpp_new(&mut out) };
    check_status(status, "gobot_alloc_check_probe_cpp_new")?;
    Ok(out)
}

/// Positive-control probe: intentionally allocates/frees aligned storage via `std::align_val_t`.
pub fn probe_trigger_cpp_new_aligned_alloc(align_bytes: usize) -> Result<f64> {
    ensure_alloc_check_enabled("gobot_alloc_check_probe_cpp_new_aligned")?;
    let mut out = 0.0_f64;
    // SAFETY: valid non-null stack output pointer.
    let status =
        unsafe { ffi::gobot_alloc_check_probe_cpp_new_aligned(align_bytes as u64, &mut out) };
    check_status(status, "gobot_alloc_check_probe_cpp_new_aligned")?;
    Ok(out)
}

/// Positive-control probe: intentionally allocates/frees via `new (std::nothrow)`.
pub fn probe_trigger_cpp_new_nothrow_alloc() -> Result<f64> {
    ensure_alloc_check_enabled("gobot_alloc_check_probe_cpp_new_nothrow")?;
    let mut out = 0.0_f64;
    // SAFETY: valid non-null stack output pointer.
    let status = unsafe { ffi::gobot_alloc_check_probe_cpp_new_nothrow(&mut out) };
    check_status(status, "gobot_alloc_check_probe_cpp_new_nothrow")?;
    Ok(out)
}
