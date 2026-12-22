use core::ffi::CStr;
use core::fmt;

use crate::ffi;

/// Stable status codes mirroring `gobot_status_t` in `include/gobot/control/c_api.h`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Status {
    Ok,
    InvalidArgument,
    NonFinite,
    NumericalError,
    Unsupported,
    AbiMismatch,
    FeatureMismatch,
    BufferTooSmall,
    MisalignedBuffer,
    CapacityExceeded,
    DimensionMismatch,
    InternalError,
    FpEnvError,
    Unknown(i32),
}

impl Status {
    #[inline]
    pub const fn from_raw(raw: i32) -> Self {
        match raw {
            ffi::GOBOT_STATUS_OK => Self::Ok,
            ffi::GOBOT_STATUS_INVALID_ARGUMENT => Self::InvalidArgument,
            ffi::GOBOT_STATUS_NON_FINITE => Self::NonFinite,
            ffi::GOBOT_STATUS_NUMERICAL_ERROR => Self::NumericalError,
            ffi::GOBOT_STATUS_UNSUPPORTED => Self::Unsupported,
            ffi::GOBOT_STATUS_ABI_MISMATCH => Self::AbiMismatch,
            ffi::GOBOT_STATUS_FEATURE_MISMATCH => Self::FeatureMismatch,
            ffi::GOBOT_STATUS_BUFFER_TOO_SMALL => Self::BufferTooSmall,
            ffi::GOBOT_STATUS_MISALIGNED_BUFFER => Self::MisalignedBuffer,
            ffi::GOBOT_STATUS_CAPACITY_EXCEEDED => Self::CapacityExceeded,
            ffi::GOBOT_STATUS_DIMENSION_MISMATCH => Self::DimensionMismatch,
            ffi::GOBOT_STATUS_INTERNAL_ERROR => Self::InternalError,
            ffi::GOBOT_STATUS_FP_ENV_ERROR => Self::FpEnvError,
            other => Self::Unknown(other),
        }
    }

    #[inline]
    pub const fn to_raw(self) -> i32 {
        match self {
            Self::Ok => ffi::GOBOT_STATUS_OK,
            Self::InvalidArgument => ffi::GOBOT_STATUS_INVALID_ARGUMENT,
            Self::NonFinite => ffi::GOBOT_STATUS_NON_FINITE,
            Self::NumericalError => ffi::GOBOT_STATUS_NUMERICAL_ERROR,
            Self::Unsupported => ffi::GOBOT_STATUS_UNSUPPORTED,
            Self::AbiMismatch => ffi::GOBOT_STATUS_ABI_MISMATCH,
            Self::FeatureMismatch => ffi::GOBOT_STATUS_FEATURE_MISMATCH,
            Self::BufferTooSmall => ffi::GOBOT_STATUS_BUFFER_TOO_SMALL,
            Self::MisalignedBuffer => ffi::GOBOT_STATUS_MISALIGNED_BUFFER,
            Self::CapacityExceeded => ffi::GOBOT_STATUS_CAPACITY_EXCEEDED,
            Self::DimensionMismatch => ffi::GOBOT_STATUS_DIMENSION_MISMATCH,
            Self::InternalError => ffi::GOBOT_STATUS_INTERNAL_ERROR,
            Self::FpEnvError => ffi::GOBOT_STATUS_FP_ENV_ERROR,
            Self::Unknown(raw) => raw,
        }
    }

    /// Returns the static ASCII status name reported by the native C ABI.
    pub fn as_str(self) -> &'static str {
        // SAFETY: `gobot_status_string` always returns a static NUL-terminated ASCII string.
        let ptr = unsafe { ffi::gobot_status_string(self.to_raw()) };
        if ptr.is_null() {
            return "UNKNOWN";
        }
        // SAFETY: `ptr` points to a valid static C string with `'static` lifetime.
        unsafe { CStr::from_ptr(ptr) }.to_str().unwrap_or("UNKNOWN")
    }
}

impl fmt::Display for Status {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::Unknown(code) => write!(f, "UNKNOWN({code})"),
            other => f.write_str(other.as_str()),
        }
    }
}

/// Zero-allocation error type returned by all fallible Gobot Rust SDK APIs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Error {
    status: Status,
    context: &'static str,
}

impl Error {
    #[inline]
    pub const fn new(status: Status, context: &'static str) -> Self {
        Self { status, context }
    }

    #[inline]
    pub const fn status(self) -> Status {
        self.status
    }

    #[inline]
    pub const fn context(self) -> &'static str {
        self.context
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "gobot {}: {}", self.context, self.status)
    }
}

impl std::error::Error for Error {}

pub type Result<T> = core::result::Result<T, Error>;

#[inline]
pub(crate) fn check_status(raw: ffi::GobotStatus, context: &'static str) -> Result<()> {
    let status = Status::from_raw(raw);
    if status == Status::Ok {
        Ok(())
    } else {
        Err(Error::new(status, context))
    }
}
