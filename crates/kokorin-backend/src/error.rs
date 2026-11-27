use thiserror::Error;

/// Errors emitted by the backend ring-safety machinery and GPU execution guard.
#[derive(Error, Debug, PartialEq, Eq, Clone)]
pub enum BackendError {
    #[error(
        "Unbounded full-frame dispatch rejected: height {height} >= 128 (width {width}) \
         requires band or tile decomposition — every dispatch must stay bounded"
    )]
    UnboundedFullFrame { height: u32, width: u32 },

    #[error("Invalid tile bounds: {reason}")]
    InvalidTileBounds { reason: String },

    #[error("Dispatch rejected: {0}")]
    DispatchRejected(String),

    #[error("HIP runtime error ({code}): {message}")]
    HipError { code: i32, message: String },

    #[error("Device not found: id {id}")]
    DeviceNotFound { id: usize },

    #[error("Invalid dimension: {0}")]
    InvalidDimensions(String),

    #[error("Memory allocation failed ({bytes} bytes): {reason}")]
    AllocationFailed { bytes: usize, reason: String },

    #[error("Buffer size mismatch: expected {expected} elements, found {actual}")]
    BufferSizeMismatch { expected: usize, actual: usize },
}

/// Alias for `BackendError` when specifically referring to ring-safety violations.
pub type RingSafetyError = BackendError;
