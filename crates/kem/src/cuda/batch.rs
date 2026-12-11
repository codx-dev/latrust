use alloc::vec::Vec;
use core::{mem::size_of_val, ptr};

use bytes::Bytes;

use super::{CudaError, CudaKem, check, ffi, select};

pub(super) struct DeviceBuffer {
    pub device: i32,
    pub ptr: *mut u8,
    capacity: usize,
}

impl DeviceBuffer {
    pub fn empty(device: i32) -> Self {
        Self {
            device,
            ptr: ptr::null_mut(),
            capacity: 0,
        }
    }

    // The caller has selected this buffer's device.
    pub fn reserve(&mut self, size: usize) -> Result<(), CudaError> {
        if size > self.capacity {
            let mut ptr = ptr::null_mut();
            check(unsafe { ffi::cudaMalloc(&mut ptr, size) })?;
            *self = Self {
                device: self.device,
                ptr: ptr.cast(),
                capacity: size,
            };
        }
        Ok(())
    }
}

impl Drop for DeviceBuffer {
    fn drop(&mut self) {
        if !self.ptr.is_null() && select(self.device).is_ok() {
            unsafe { ffi::cudaFree(self.ptr.cast()) };
        }
    }
}

enum Layout {
    Uniform(usize),
    Packed {
        items: Vec<ffi::Span>,
        offsets: DeviceBuffer,
    },
}

/// A batch of byte strings on one CUDA device. Pass it directly to subsequent operations.
pub struct CudaByteBatch {
    pub(super) data: DeviceBuffer,
    count: usize,
    layout: Layout,
}

fn stride(len: usize) -> Result<usize, CudaError> {
    len.checked_add(7)
        .map(|n| n & !7)
        .ok_or(CudaError::TooLarge)
}

fn host_buffer(size: usize) -> Result<Vec<u8>, CudaError> {
    let mut bytes = Vec::new();
    bytes
        .try_reserve_exact(size)
        .map_err(|_| CudaError::TooLarge)?;
    bytes.resize(size, 0);
    Ok(bytes)
}

impl CudaByteBatch {
    pub fn len(&self) -> usize {
        self.count
    }

    pub fn is_empty(&self) -> bool {
        self.count == 0
    }

    fn span(&self, i: usize) -> ffi::Span {
        match &self.layout {
            Layout::Uniform(len) => ffi::Span {
                offset: i * ((len + 7) & !7),
                len: *len,
            },
            Layout::Packed { items, .. } => items[i],
        }
    }

    pub(super) fn hash_layout(&self) -> (*const ffi::Span, usize) {
        match &self.layout {
            Layout::Uniform(len) => (ptr::null(), *len),
            Layout::Packed { offsets, .. } => (offsets.ptr.cast(), 0),
        }
    }

    pub(super) fn require_size(&self, size: usize) -> Result<(), CudaError> {
        // Uploads with equal lengths always use the uniform layout.
        if self.is_empty() || matches!(self.layout, Layout::Uniform(len) if len == size) {
            Ok(())
        } else {
            Err(CudaError::ItemLength)
        }
    }

    pub(super) fn prepare(&mut self, len: usize) -> Result<(), CudaError> {
        if self.count != 0 {
            let size = stride(len)?
                .checked_mul(self.count)
                .ok_or(CudaError::TooLarge)?;
            self.data.reserve(size)?;
        }
        // Publish the new lengths only after the kernel has completed successfully.
        self.layout = Layout::Uniform(0);
        Ok(())
    }

    pub(super) fn finish(&mut self, len: usize) {
        self.layout = Layout::Uniform(len);
    }

    pub(super) fn prepare_pair(
        &mut self,
        len: usize,
        other: &mut Self,
        other_len: usize,
    ) -> Result<(), CudaError> {
        self.prepare(len)?;
        // A failed second allocation must also invalidate the other half of the pair.
        other.prepare(other_len).inspect_err(|_| other.finish(0))
    }
}

impl CudaKem {
    /// Create a batch of empty output slots. Operations size and reuse the device allocation.
    pub fn batch(&self, count: usize) -> CudaByteBatch {
        CudaByteBatch {
            data: DeviceBuffer::empty(self.device),
            count,
            layout: Layout::Uniform(0),
        }
    }

    /// Copy host byte strings to the device, preserving their individual lengths.
    pub fn upload(&self, input: &[Bytes]) -> Result<CudaByteBatch, CudaError> {
        let mut batch = self.batch(input.len());
        self.check_batches(&[&batch])?;
        let len = input.first().map_or(0, Bytes::len);
        let size = if input.iter().all(|item| item.len() == len) {
            batch.layout = Layout::Uniform(len);
            stride(len)?
                .checked_mul(input.len())
                .ok_or(CudaError::TooLarge)?
        } else {
            let mut items = Vec::with_capacity(input.len());
            let mut size = 0usize;
            for item in input {
                items.push(ffi::Span {
                    offset: size,
                    len: item.len(),
                });
                size = size
                    .checked_add(stride(item.len())?)
                    .ok_or(CudaError::TooLarge)?;
            }
            let mut offsets = DeviceBuffer::empty(self.device);
            let metadata_size = size_of_val(items.as_slice());
            offsets.reserve(metadata_size)?;
            self.copy_to_device(offsets.ptr, items.as_ptr().cast(), metadata_size)?;
            batch.layout = Layout::Packed { items, offsets };
            size
        };
        batch.data.reserve(size)?;
        let mut packed = host_buffer(size)?;
        for (i, item) in input.iter().enumerate() {
            let start = batch.span(i).offset;
            packed[start..start + item.len()].copy_from_slice(item);
        }
        self.copy_to_device(batch.data.ptr, packed.as_ptr(), size)?;
        Ok(batch)
    }

    fn copy_to_device(&self, dst: *mut u8, src: *const u8, size: usize) -> Result<(), CudaError> {
        if size != 0 {
            // cudaMemcpyHostToDevice. Keep the host source alive until the stream completes.
            check(unsafe { ffi::cudaMemcpyAsync(dst.cast(), src.cast(), size, 1, self.stream) })?;
            check(unsafe { ffi::cudaStreamSynchronize(self.stream) })?;
        }
        Ok(())
    }

    /// Copy the contents of a device batch back to the host.
    pub fn download(&self, batch: &CudaByteBatch) -> Result<Vec<Bytes>, CudaError> {
        self.check_batches(&[batch])?;
        if batch.is_empty() {
            return Ok(Vec::new());
        }
        let last = batch.span(batch.count - 1);
        let size = last.offset + last.len;
        let mut packed = host_buffer(size)?;
        if size != 0 {
            // cudaMemcpyDeviceToHost
            check(unsafe {
                ffi::cudaMemcpyAsync(
                    packed.as_mut_ptr().cast(),
                    batch.data.ptr.cast(),
                    size,
                    2,
                    self.stream,
                )
            })?;
            check(unsafe { ffi::cudaStreamSynchronize(self.stream) })?;
        }
        let bytes = Bytes::from(packed);
        Ok((0..batch.count)
            .map(|i| {
                let item = batch.span(i);
                bytes.slice(item.offset..item.offset + item.len)
            })
            .collect())
    }
}
