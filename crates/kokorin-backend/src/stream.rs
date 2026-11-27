use crate::error::BackendError;
use crate::ffi::{
    check_hip_status, kokorin_hip_stream_create, kokorin_hip_stream_create_non_blocking,
    kokorin_hip_stream_destroy, kokorin_hip_stream_synchronize,
};
use std::ffi::c_void;

/// RAII wrapper for an asynchronous HIP stream.
#[derive(Debug)]
pub struct HipStream {
    raw: *mut c_void,
}

unsafe impl Send for HipStream {}
unsafe impl Sync for HipStream {}

impl HipStream {
    /// Creates a standard blocking HIP stream.
    pub fn create() -> Result<Self, BackendError> {
        let mut raw = std::ptr::null_mut();
        let status = unsafe { kokorin_hip_stream_create(&mut raw) };
        check_hip_status(status, "kokorin_hip_stream_create")?;
        Ok(Self { raw })
    }

    /// Creates a non-blocking HIP stream (does not synchronize with stream 0).
    pub fn create_non_blocking() -> Result<Self, BackendError> {
        let mut raw = std::ptr::null_mut();
        let status = unsafe { kokorin_hip_stream_create_non_blocking(&mut raw) };
        check_hip_status(status, "kokorin_hip_stream_create_non_blocking")?;
        Ok(Self { raw })
    }

    /// Synchronizes the stream, blocking until all work submitted to it completes.
    pub fn synchronize(&self) -> Result<(), BackendError> {
        let status = unsafe { kokorin_hip_stream_synchronize(self.raw) };
        check_hip_status(status, "kokorin_hip_stream_synchronize")
    }

    /// Returns the underlying raw stream pointer.
    pub fn as_raw(&self) -> *mut c_void {
        self.raw
    }
}

impl Drop for HipStream {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            unsafe {
                kokorin_hip_stream_destroy(self.raw);
            }
            self.raw = std::ptr::null_mut();
        }
    }
}
