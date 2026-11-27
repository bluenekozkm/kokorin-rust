use crate::error::BackendError;
use crate::ffi::{
    check_hip_status, host_free_pinned_or_fallback, host_malloc_pinned_or_fallback,
    kokorin_hip_free, kokorin_hip_get_device_memory, kokorin_hip_malloc, kokorin_hip_memcpy_d2d,
    kokorin_hip_memcpy_d2h, kokorin_hip_memcpy_h2d, kokorin_hip_tracked_device_bytes,
    HostAllocKind,
};
use crate::stream::HipStream;
use crate::tile::MAX_ELEMS_PER_DISPATCH;
use std::ffi::c_void;
use std::marker::PhantomData;
use std::ops::{Deref, DerefMut};

/// Strongly typed, RAII-managed device memory buffer on the active HIP GPU.
#[derive(Debug)]
pub struct GpuBuffer<T: Copy> {
    ptr: *mut T,
    len: usize,
    _marker: PhantomData<T>,
}

unsafe impl<T: Copy + Send> Send for GpuBuffer<T> {}
unsafe impl<T: Copy + Sync> Sync for GpuBuffer<T> {}

impl<T: Copy> GpuBuffer<T> {
    /// Allocates an uninitialized buffer on the active HIP device with space for `len` elements.
    pub fn alloc(len: usize) -> Result<Self, BackendError> {
        if len == 0 {
            return Ok(Self {
                ptr: std::ptr::null_mut(),
                len: 0,
                _marker: PhantomData,
            });
        }

        let bytes = len.checked_mul(std::mem::size_of::<T>()).ok_or_else(|| {
            BackendError::AllocationFailed {
                bytes: usize::MAX,
                reason: "Element size multiplication overflow".to_string(),
            }
        })?;

        let mut raw_ptr: *mut c_void = std::ptr::null_mut();
        let status = unsafe { kokorin_hip_malloc(&mut raw_ptr, bytes) };
        if status != 0 {
            return Err(BackendError::AllocationFailed {
                bytes,
                reason: format!("hipMalloc returned error code {status}"),
            });
        }

        Ok(Self {
            ptr: raw_ptr as *mut T,
            len,
            _marker: PhantomData,
        })
    }

    /// Allocates device memory and copies data synchronously from a host slice.
    pub fn from_host_slice(slice: &[T]) -> Result<Self, BackendError> {
        let mut buf = Self::alloc(slice.len())?;
        if !slice.is_empty() {
            buf.copy_from_host(slice)?;
        }
        Ok(buf)
    }

    /// Allocates device memory and copies data asynchronously from a host slice on the given stream.
    pub fn from_host_slice_async(slice: &[T], stream: &HipStream) -> Result<Self, BackendError> {
        let mut buf = Self::alloc(slice.len())?;
        if !slice.is_empty() {
            buf.copy_from_host_async(slice, stream)?;
        }
        Ok(buf)
    }

    /// Copies data synchronously from a host slice into this device buffer.
    pub fn copy_from_host(&mut self, slice: &[T]) -> Result<(), BackendError> {
        if slice.len() != self.len {
            return Err(BackendError::BufferSizeMismatch {
                expected: self.len,
                actual: slice.len(),
            });
        }
        if self.len == 0 {
            return Ok(());
        }

        let bytes = self.byte_size();
        let status = unsafe {
            kokorin_hip_memcpy_h2d(
                self.ptr as *mut c_void,
                slice.as_ptr() as *const c_void,
                bytes,
                std::ptr::null_mut(),
            )
        };
        check_hip_status(status, "kokorin_hip_memcpy_h2d")
    }

    /// Copies data asynchronously from a host slice into this device buffer.
    pub fn copy_from_host_async(
        &mut self,
        slice: &[T],
        stream: &HipStream,
    ) -> Result<(), BackendError> {
        if slice.len() != self.len {
            return Err(BackendError::BufferSizeMismatch {
                expected: self.len,
                actual: slice.len(),
            });
        }
        if self.len == 0 {
            return Ok(());
        }

        let bytes = self.byte_size();
        let status = unsafe {
            kokorin_hip_memcpy_h2d(
                self.ptr as *mut c_void,
                slice.as_ptr() as *const c_void,
                bytes,
                stream.as_raw(),
            )
        };
        check_hip_status(status, "kokorin_hip_memcpy_h2d_async")
    }

    /// Copies data synchronously from this device buffer into a destination host slice.
    pub fn copy_to_host(&self, out: &mut [T]) -> Result<(), BackendError> {
        if out.len() != self.len {
            return Err(BackendError::BufferSizeMismatch {
                expected: self.len,
                actual: out.len(),
            });
        }
        if self.len == 0 {
            return Ok(());
        }

        let bytes = self.byte_size();
        let status = unsafe {
            kokorin_hip_memcpy_d2h(
                out.as_mut_ptr() as *mut c_void,
                self.ptr as *const c_void,
                bytes,
                std::ptr::null_mut(),
            )
        };
        check_hip_status(status, "kokorin_hip_memcpy_d2h")
    }

    /// Copies a contiguous element range `[offset, offset + count)` of this
    /// device buffer into a host slice. Lets a caller read back only the rows it
    /// actually consumes instead of the whole buffer.
    pub fn copy_range_to_host(
        &self,
        offset: usize,
        count: usize,
        out: &mut [T],
        stream: Option<&HipStream>,
    ) -> Result<(), BackendError> {
        if out.len() != count {
            return Err(BackendError::BufferSizeMismatch {
                expected: count,
                actual: out.len(),
            });
        }
        if offset + count > self.len {
            return Err(BackendError::BufferSizeMismatch {
                expected: self.len,
                actual: offset + count,
            });
        }
        if count == 0 {
            return Ok(());
        }

        let elem_bytes = std::mem::size_of::<T>();
        let bytes = count * elem_bytes;
        let src = unsafe { (self.ptr as *const u8).add(offset * elem_bytes) as *const c_void };
        let stream_raw = stream.map_or(std::ptr::null_mut(), |s| s.as_raw());
        let status = unsafe {
            kokorin_hip_memcpy_d2h(out.as_mut_ptr() as *mut c_void, src, bytes, stream_raw)
        };
        check_hip_status(status, "kokorin_hip_memcpy_d2h_range")
    }

    /// Copies data synchronously from another device buffer into this buffer.
    pub fn copy_from_device(&mut self, other: &Self) -> Result<(), BackendError> {
        if other.len != self.len {
            return Err(BackendError::BufferSizeMismatch {
                expected: self.len,
                actual: other.len,
            });
        }
        if self.len == 0 {
            return Ok(());
        }

        let bytes = self.byte_size();
        let status = unsafe {
            kokorin_hip_memcpy_d2d(
                self.ptr as *mut c_void,
                other.ptr as *const c_void,
                bytes,
                std::ptr::null_mut(),
            )
        };
        check_hip_status(status, "kokorin_hip_memcpy_d2d")
    }

    /// Copies data asynchronously from another device buffer into this buffer.
    pub fn copy_from_device_async(
        &mut self,
        other: &Self,
        stream: &HipStream,
    ) -> Result<(), BackendError> {
        if other.len != self.len {
            return Err(BackendError::BufferSizeMismatch {
                expected: self.len,
                actual: other.len,
            });
        }
        if self.len == 0 {
            return Ok(());
        }

        let bytes = self.byte_size();
        let status = unsafe {
            kokorin_hip_memcpy_d2d(
                self.ptr as *mut c_void,
                other.ptr as *const c_void,
                bytes,
                stream.as_raw(),
            )
        };
        check_hip_status(status, "kokorin_hip_memcpy_d2d_async")
    }

    /// Copies a contiguous element range `[src_offset, src_offset + count)`
    /// of another device buffer into `[dst_offset, dst_offset + count)` of
    /// this one, asynchronously on the given stream.
    ///
    /// Prefix KV-cache staging shape: the per-layer cache holds a layer's
    /// prefix K/V rows and the decode steps scatter them into the head of the
    /// full-sequence staging buffers (or scatter fresh target rows into the
    /// tail). One bounded `hipMemcpyDtoD` per call — a transfer, not a kernel
    /// dispatch, consistent with the existing upload/download paths —
    /// chunked at [`MAX_ELEMS_PER_DISPATCH`] so a single call can never move
    /// unbounded work (the cache rows at the reference class are far below
    /// one chunk).
    pub fn copy_range_from_device_async(
        &mut self,
        src: &Self,
        src_offset: usize,
        dst_offset: usize,
        count: usize,
        stream: Option<&HipStream>,
    ) -> Result<(), BackendError> {
        if src_offset + count > src.len || dst_offset + count > self.len {
            return Err(BackendError::BufferSizeMismatch {
                expected: (src_offset + count).max(dst_offset + count),
                actual: src.len.min(self.len),
            });
        }
        if count == 0 {
            return Ok(());
        }
        let elem_bytes = std::mem::size_of::<T>();
        let stream_raw = stream.map_or(std::ptr::null_mut(), |s| s.as_raw());
        for chunk_start in (0..count).step_by(MAX_ELEMS_PER_DISPATCH) {
            let chunk = MAX_ELEMS_PER_DISPATCH.min(count - chunk_start);
            let bytes = chunk * elem_bytes;
            let src_ptr =
                unsafe { (src.ptr as *const u8).add((src_offset + chunk_start) * elem_bytes) };
            let dst_ptr =
                unsafe { (self.ptr as *mut u8).add((dst_offset + chunk_start) * elem_bytes) };
            let status = unsafe {
                kokorin_hip_memcpy_d2d(
                    dst_ptr as *mut c_void,
                    src_ptr as *const c_void,
                    bytes,
                    stream_raw,
                )
            };
            check_hip_status(status, "kokorin_hip_memcpy_d2d_range_async")?;
        }
        Ok(())
    }

    /// Copies `count` elements from a host slice into
    /// `[dst_offset, dst_offset + count)` of this buffer, asynchronously on
    /// the given stream.
    ///
    /// Host-pinned prefix KV-cache shape: the per-layer cache lives in pinned
    /// host RAM and each decode step streams a layer's prefix K/V rows back
    /// into the head of the full-sequence staging buffers. One bounded
    /// `hipMemcpyHtoD` per chunk — a transfer, not a kernel dispatch —
    /// chunked at [`MAX_ELEMS_PER_DISPATCH`] like
    /// [`GpuBuffer::copy_range_from_device_async`]. The copy source must stay
    /// valid until the stream drains (a `PinnedHostBuffer` satisfies that for
    /// the usual enqueue-then-consume-later pattern; a pageable slice makes
    /// the driver stage the copy internally, correct but slower).
    pub fn copy_range_from_host_async(
        &mut self,
        src: &[T],
        dst_offset: usize,
        count: usize,
        stream: Option<&HipStream>,
    ) -> Result<(), BackendError> {
        if count > src.len() || dst_offset + count > self.len {
            return Err(BackendError::BufferSizeMismatch {
                expected: count.max(dst_offset + count),
                actual: src.len().min(self.len),
            });
        }
        if count == 0 {
            return Ok(());
        }
        let elem_bytes = std::mem::size_of::<T>();
        let stream_raw = stream.map_or(std::ptr::null_mut(), |s| s.as_raw());
        for chunk_start in (0..count).step_by(MAX_ELEMS_PER_DISPATCH) {
            let chunk = MAX_ELEMS_PER_DISPATCH.min(count - chunk_start);
            let bytes = chunk * elem_bytes;
            let src_ptr = unsafe { (src.as_ptr() as *const u8).add(chunk_start * elem_bytes) };
            let dst_ptr =
                unsafe { (self.ptr as *mut u8).add((dst_offset + chunk_start) * elem_bytes) };
            let status = unsafe {
                kokorin_hip_memcpy_h2d(
                    dst_ptr as *mut c_void,
                    src_ptr as *const c_void,
                    bytes,
                    stream_raw,
                )
            };
            check_hip_status(status, "kokorin_hip_memcpy_h2d_range_async")?;
        }
        Ok(())
    }

    /// Reads this entire buffer back to host into a newly allocated `Vec<T>`.
    pub fn to_vec(&self) -> Result<Vec<T>, BackendError> {
        if self.len == 0 {
            return Ok(Vec::new());
        }
        let mut uninit = vec![std::mem::MaybeUninit::<T>::uninit(); self.len];
        let bytes = self.byte_size();
        let status = unsafe {
            kokorin_hip_memcpy_d2h(
                uninit.as_mut_ptr() as *mut c_void,
                self.ptr as *const c_void,
                bytes,
                std::ptr::null_mut(),
            )
        };
        check_hip_status(status, "kokorin_hip_memcpy_d2h")?;
        Ok(unsafe {
            let mut manual = std::mem::ManuallyDrop::new(uninit);
            Vec::from_raw_parts(
                manual.as_mut_ptr() as *mut T,
                manual.len(),
                manual.capacity(),
            )
        })
    }

    /// Number of elements in this buffer.
    pub fn len(&self) -> usize {
        self.len
    }

    /// Returns true if this buffer has length 0.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Total size in bytes of the allocated device buffer.
    pub fn byte_size(&self) -> usize {
        self.len * std::mem::size_of::<T>()
    }

    /// Raw pointer to device memory.
    pub fn as_ptr(&self) -> *const T {
        self.ptr
    }

    /// Raw mutable pointer to device memory.
    pub fn as_mut_ptr(&mut self) -> *mut T {
        self.ptr
    }

    /// Raw void pointer to device memory.
    pub fn as_raw_ptr(&self) -> *const c_void {
        self.ptr as *const c_void
    }

    /// Raw mutable void pointer to device memory.
    pub fn as_raw_mut_ptr(&mut self) -> *mut c_void {
        self.ptr as *mut c_void
    }

    /// Returns a raw pointer offset into this buffer with bounds checking.
    pub fn slice_offset(&self, offset: usize, count: usize) -> Result<*const T, BackendError> {
        if offset + count > self.len {
            return Err(BackendError::BufferSizeMismatch {
                expected: offset + count,
                actual: self.len,
            });
        }
        Ok(unsafe { self.ptr.add(offset) })
    }

    /// Returns a raw mutable pointer offset into this buffer with bounds checking.
    pub fn slice_mut_offset(
        &mut self,
        offset: usize,
        count: usize,
    ) -> Result<*mut T, BackendError> {
        if offset + count > self.len {
            return Err(BackendError::BufferSizeMismatch {
                expected: offset + count,
                actual: self.len,
            });
        }
        Ok(unsafe { self.ptr.add(offset) })
    }
}

impl<T: Copy> Drop for GpuBuffer<T> {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe {
                kokorin_hip_free(self.ptr as *mut c_void);
            }
            self.ptr = std::ptr::null_mut();
            self.len = 0;
        }
    }
}

/// Strongly typed, RAII-managed pinned (or page-aligned fallback) host memory buffer.
/// Suitable for zero-copy access or fast asynchronous H2D / D2H memory transfers.
#[derive(Debug)]
pub struct PinnedHostBuffer<T: Copy> {
    ptr: *mut T,
    len: usize,
    kind: HostAllocKind,
    _marker: PhantomData<T>,
}

unsafe impl<T: Copy + Send> Send for PinnedHostBuffer<T> {}
unsafe impl<T: Copy + Sync> Sync for PinnedHostBuffer<T> {}

impl<T: Copy> PinnedHostBuffer<T> {
    /// Allocates uninitialized host memory with space for `len` elements,
    /// preferring HIP pinned host memory and falling back to page-aligned host memory.
    pub fn alloc(len: usize) -> Result<Self, BackendError> {
        Self::alloc_internal(len, true)
    }

    /// Allocates uninitialized host memory with space for `len` elements,
    /// explicitly using POSIX page-aligned memory (CPU-only / fallback mode).
    pub fn alloc_fallback(len: usize) -> Result<Self, BackendError> {
        Self::alloc_internal(len, false)
    }

    fn alloc_internal(len: usize, prefer_hip: bool) -> Result<Self, BackendError> {
        if len == 0 {
            return Ok(Self {
                ptr: std::ptr::null_mut(),
                len: 0,
                kind: HostAllocKind::PosixMemalign,
                _marker: PhantomData,
            });
        }

        let bytes = len.checked_mul(std::mem::size_of::<T>()).ok_or_else(|| {
            BackendError::AllocationFailed {
                bytes: usize::MAX,
                reason: "Element size multiplication overflow".to_string(),
            }
        })?;

        let (raw_ptr, kind) = unsafe { host_malloc_pinned_or_fallback(bytes, prefer_hip)? };

        Ok(Self {
            ptr: raw_ptr as *mut T,
            len,
            kind,
            _marker: PhantomData,
        })
    }

    /// Allocates pinned host memory and copies data from a slice.
    pub fn from_slice(slice: &[T]) -> Result<Self, BackendError> {
        let buf = Self::alloc(slice.len())?;
        if !slice.is_empty() {
            unsafe {
                std::ptr::copy_nonoverlapping(slice.as_ptr(), buf.ptr, slice.len());
            }
        }
        Ok(buf)
    }

    /// Number of elements in this buffer.
    pub fn len(&self) -> usize {
        self.len
    }

    /// Returns true if this buffer has length 0.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Total size in bytes of the allocated host buffer.
    pub fn byte_size(&self) -> usize {
        self.len * std::mem::size_of::<T>()
    }

    /// Returns the allocation kind (HIP pinned vs POSIX memalign).
    pub fn kind(&self) -> HostAllocKind {
        self.kind
    }

    /// Returns true if this buffer was allocated in HIP pinned memory.
    pub fn is_hip_pinned(&self) -> bool {
        self.kind == HostAllocKind::HipPinned
    }

    /// View as slice.
    pub fn as_slice(&self) -> &[T] {
        if self.len == 0 || self.ptr.is_null() {
            &[]
        } else {
            unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
        }
    }

    /// View as mutable slice.
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        if self.len == 0 || self.ptr.is_null() {
            &mut []
        } else {
            unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
        }
    }

    /// Raw pointer to host memory.
    pub fn as_ptr(&self) -> *const T {
        self.ptr
    }

    /// Raw mutable pointer to host memory.
    pub fn as_mut_ptr(&mut self) -> *mut T {
        self.ptr
    }

    /// Raw void pointer to host memory.
    pub fn as_raw_ptr(&self) -> *const c_void {
        self.ptr as *const c_void
    }

    /// Raw mutable void pointer to host memory.
    pub fn as_raw_mut_ptr(&mut self) -> *mut c_void {
        self.ptr as *mut c_void
    }
}

impl<T: Copy> Deref for PinnedHostBuffer<T> {
    type Target = [T];

    fn deref(&self) -> &Self::Target {
        self.as_slice()
    }
}

impl<T: Copy> DerefMut for PinnedHostBuffer<T> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.as_mut_slice()
    }
}

impl<T: Copy> Drop for PinnedHostBuffer<T> {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe {
                host_free_pinned_or_fallback(self.ptr as *mut c_void, self.kind);
            }
            self.ptr = std::ptr::null_mut();
            self.len = 0;
        }
    }
}

/// Device memory status queried from HIP runtime.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DeviceMemoryInfo {
    pub free_bytes: usize,
    pub total_bytes: usize,
}

impl DeviceMemoryInfo {
    pub fn used_bytes(&self) -> usize {
        self.total_bytes.saturating_sub(self.free_bytes)
    }

    pub fn free_gib(&self) -> f64 {
        self.free_bytes as f64 / (1024.0 * 1024.0 * 1024.0)
    }

    pub fn total_gib(&self) -> f64 {
        self.total_bytes as f64 / (1024.0 * 1024.0 * 1024.0)
    }

    pub fn used_gib(&self) -> f64 {
        self.used_bytes() as f64 / (1024.0 * 1024.0 * 1024.0)
    }
}

/// Queries the free and total GPU VRAM in bytes via HIP runtime.
pub fn get_device_memory() -> Result<(usize, usize), BackendError> {
    let mut free_bytes = 0usize;
    let mut total_bytes = 0usize;
    let status = unsafe { kokorin_hip_get_device_memory(&mut free_bytes, &mut total_bytes) };
    check_hip_status(status, "kokorin_hip_get_device_memory")?;
    Ok((free_bytes, total_bytes))
}

/// Queries device memory information struct.
pub fn query_device_memory() -> Result<DeviceMemoryInfo, BackendError> {
    let (free_bytes, total_bytes) = get_device_memory()?;
    Ok(DeviceMemoryInfo {
        free_bytes,
        total_bytes,
    })
}

/// Live device bytes this process allocated through `GpuBuffer` (and released
/// again), i.e. everything the process owns — excluding third-party library
/// state and other processes' allocations.
pub fn tracked_device_bytes() -> usize {
    unsafe { kokorin_hip_tracked_device_bytes() }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_pinned_host_buffer_alloc_and_slice() {
        let mut buf = PinnedHostBuffer::<f32>::alloc(1024).expect("alloc failed");
        assert_eq!(buf.len(), 1024);
        assert_eq!(buf.byte_size(), 1024 * 4);
        assert!(!buf.is_empty());

        buf[0] = 42.0;
        buf[1023] = 99.5;
        assert_eq!(buf.as_slice()[0], 42.0);
        assert_eq!(buf.as_slice()[1023], 99.5);
    }

    #[test]
    fn test_pinned_host_buffer_fallback_alloc() {
        let mut buf = PinnedHostBuffer::<u8>::alloc_fallback(512).expect("alloc_fallback failed");
        assert_eq!(buf.len(), 512);
        assert_eq!(buf.kind(), HostAllocKind::PosixMemalign);
        assert!(!buf.is_hip_pinned());
        buf[10] = 255;
        assert_eq!(buf[10], 255);
    }

    #[test]
    fn test_pinned_host_buffer_from_slice() {
        let data = vec![1.0f32, 2.0, 3.5, -4.25];
        let buf = PinnedHostBuffer::from_slice(&data).expect("from_slice failed");
        assert_eq!(buf.len(), 4);
        assert_eq!(&buf[..], &data[..]);
    }

    #[test]
    fn test_pinned_host_buffer_empty() {
        let buf = PinnedHostBuffer::<i32>::alloc(0).expect("zero-length alloc");
        assert_eq!(buf.len(), 0);
        assert!(buf.is_empty());
        assert_eq!(buf.byte_size(), 0);
        assert!(buf.as_slice().is_empty());
    }

    #[test]
    fn test_device_memory_info_math() {
        let info = DeviceMemoryInfo {
            free_bytes: 8 * 1024 * 1024 * 1024,
            total_bytes: 16 * 1024 * 1024 * 1024,
        };
        assert_eq!(info.used_bytes(), 8 * 1024 * 1024 * 1024);
        assert!((info.free_gib() - 8.0).abs() < 1e-6);
        assert!((info.total_gib() - 16.0).abs() < 1e-6);
        assert!((info.used_gib() - 8.0).abs() < 1e-6);
    }
}
