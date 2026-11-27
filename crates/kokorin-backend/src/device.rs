use crate::error::BackendError;
use crate::ffi::{
    check_hip_status, kokorin_hip_device_synchronize, kokorin_hip_get_device_count,
    kokorin_hip_get_device_info, kokorin_hip_set_device,
};
use std::ffi::{c_char, c_int};

/// Represents a detected AMD GPU device under HIP/ROCm.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HipDevice {
    /// Device ID index (0-based).
    pub id: usize,
    /// Marketing or product name (e.g. "AMD Radeon RX 9070 XT").
    pub name: String,
    /// GCN architecture name (e.g. "gfx1201").
    pub gcn_arch: String,
    /// Total device VRAM in bytes.
    pub total_memory_bytes: usize,
    /// Currently available/free VRAM in bytes.
    pub free_memory_bytes: usize,
    /// Hardware warp/wavefront size (32 on RDNA).
    pub warp_size: usize,
    /// Number of compute units / multiprocessors.
    pub multiprocessor_count: usize,
}

impl HipDevice {
    /// Returns the number of accessible HIP GPU devices.
    pub fn count() -> Result<usize, BackendError> {
        let mut count: c_int = 0;
        let status = unsafe { kokorin_hip_get_device_count(&mut count) };
        check_hip_status(status, "kokorin_hip_get_device_count")?;
        Ok(count.max(0) as usize)
    }

    /// Queries properties for the given device ID.
    pub fn get(id: usize) -> Result<Self, BackendError> {
        let count = Self::count()?;
        if id >= count {
            return Err(BackendError::DeviceNotFound { id });
        }

        let mut name_buf = [0 as c_char; 256];
        let mut gcn_buf = [0 as c_char; 64];
        let mut total_mem: usize = 0;
        let mut free_mem: usize = 0;
        let mut warp_size: c_int = 0;
        let mut mp_count: c_int = 0;

        let status = unsafe {
            kokorin_hip_get_device_info(
                id as c_int,
                name_buf.as_mut_ptr(),
                name_buf.len() as c_int,
                gcn_buf.as_mut_ptr(),
                gcn_buf.len() as c_int,
                &mut total_mem,
                &mut free_mem,
                &mut warp_size,
                &mut mp_count,
            )
        };
        check_hip_status(status, "kokorin_hip_get_device_info")?;

        let name = unsafe {
            std::ffi::CStr::from_ptr(name_buf.as_ptr())
                .to_string_lossy()
                .into_owned()
        };
        let gcn_arch = unsafe {
            std::ffi::CStr::from_ptr(gcn_buf.as_ptr())
                .to_string_lossy()
                .into_owned()
        };

        Ok(Self {
            id,
            name,
            gcn_arch,
            total_memory_bytes: total_mem,
            free_memory_bytes: free_mem,
            warp_size: warp_size.max(0) as usize,
            multiprocessor_count: mp_count.max(0) as usize,
        })
    }

    /// Convenience method to retrieve the primary device (ID 0).
    pub fn first() -> Result<Self, BackendError> {
        Self::get(0)
    }

    /// Sets this device as the active HIP device for the current host thread.
    pub fn set_current(&self) -> Result<(), BackendError> {
        let status = unsafe { kokorin_hip_set_device(self.id as c_int) };
        check_hip_status(status, "kokorin_hip_set_device")
    }

    /// Synchronizes the active device, blocking until all preceding operations complete.
    pub fn synchronize(&self) -> Result<(), BackendError> {
        self.set_current()?;
        let status = unsafe { kokorin_hip_device_synchronize() };
        check_hip_status(status, "kokorin_hip_device_synchronize")
    }
}
