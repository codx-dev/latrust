//! Device-resident ML-KEM-768 and SHA-3/SHAKE using NVIDIA cuPQC.

use core::ptr;

use crate::Kem;

mod batch;
mod ffi;

pub use batch::CudaByteBatch;
use batch::DeviceBuffer;

#[derive(Debug, Clone, Copy, Eq, PartialEq)]
pub enum CudaError {
    BatchLength,
    ItemLength,
    WrongDevice,
    TooLarge,
    InvalidKey,
    CuPqc,
    /// A CUDA Runtime API error code (`cudaError_t`).
    Runtime(i32),
}

fn check(status: i32) -> Result<(), CudaError> {
    match status {
        0 => Ok(()),
        -1 => Err(CudaError::InvalidKey),
        -2 => Err(CudaError::CuPqc),
        code => Err(CudaError::Runtime(code)),
    }
}

fn select(device: i32) -> Result<(), CudaError> {
    check(unsafe { ffi::cudaSetDevice(device) })
}

/// A synchronous cuPQC backend with its own CUDA stream.
pub struct CudaKem {
    device: i32,
    stream: ffi::Stream,
    invalid_key: DeviceBuffer,
}

impl CudaKem {
    pub const EK_BYTES: usize = 1184;
    pub const DK_BYTES: usize = 2400;
    pub const CT_BYTES: usize = 1088;
    pub const SHARED_BYTES: usize = 32;

    pub fn new(device_ordinal: i32) -> Result<Self, CudaError> {
        select(device_ordinal)?;
        let mut stream = ptr::null_mut();
        // cudaStreamNonBlocking keeps independent backends off the legacy default stream.
        check(unsafe { ffi::cudaStreamCreateWithFlags(&mut stream, 1) })?;
        let mut kem = Self {
            device: device_ordinal,
            stream,
            invalid_key: DeviceBuffer::empty(device_ordinal),
        };
        kem.invalid_key.reserve(size_of::<i32>())?;
        Ok(kem)
    }

    fn check_batches(&self, batches: &[&CudaByteBatch]) -> Result<u32, CudaError> {
        let n = batches[0].len();
        if batches.iter().any(|b| b.len() != n) {
            return Err(CudaError::BatchLength);
        }
        if batches.iter().any(|b| b.data.device != self.device) {
            return Err(CudaError::WrongDevice);
        }
        if n > i32::MAX as usize {
            return Err(CudaError::TooLarge);
        }
        select(self.device)?;
        Ok(n as u32)
    }

    fn check_keys(&self, n: u32, keys: &CudaByteBatch, secret: bool) -> Result<(), CudaError> {
        check(unsafe {
            ffi::latrust_check_keys(
                self.stream,
                n,
                keys.data.ptr,
                secret,
                self.invalid_key.ptr.cast(),
            )
        })
    }

    fn hash(
        &mut self,
        algorithm: ffi::Hash,
        input: &CudaByteBatch,
        out: &mut CudaByteBatch,
        len: usize,
    ) -> Result<(), CudaError> {
        let n = self.check_batches(&[input, out])?;
        out.prepare(len)?;
        if n != 0 && len != 0 {
            let (spans, uniform_len) = input.hash_layout();
            check(unsafe {
                ffi::latrust_hash(
                    self.stream,
                    n,
                    algorithm,
                    input.data.ptr,
                    spans,
                    uniform_len,
                    out.data.ptr,
                    len,
                )
            })?;
        }
        out.finish(len);
        Ok(())
    }
}

impl Drop for CudaKem {
    fn drop(&mut self) {
        if select(self.device).is_ok() {
            unsafe { ffi::cudaStreamDestroy(self.stream) };
        }
    }
}

impl Kem for CudaKem {
    type ReadBatch = CudaByteBatch;
    type WriteBatch = CudaByteBatch;
    type Error = CudaError;

    fn sha3_256(
        &mut self,
        input: &CudaByteBatch,
        out: &mut CudaByteBatch,
    ) -> Result<(), CudaError> {
        self.hash(ffi::Hash::Sha3_256, input, out, 32)
    }

    fn sha3_512(
        &mut self,
        input: &CudaByteBatch,
        out: &mut CudaByteBatch,
    ) -> Result<(), CudaError> {
        self.hash(ffi::Hash::Sha3_512, input, out, 64)
    }

    fn shake128(
        &mut self,
        input: &CudaByteBatch,
        out: &mut CudaByteBatch,
        len: usize,
    ) -> Result<(), CudaError> {
        self.hash(ffi::Hash::Shake128, input, out, len)
    }

    fn shake256(
        &mut self,
        input: &CudaByteBatch,
        out: &mut CudaByteBatch,
        len: usize,
    ) -> Result<(), CudaError> {
        self.hash(ffi::Hash::Shake256, input, out, len)
    }

    fn keygen(&mut self, ek: &mut CudaByteBatch, dk: &mut CudaByteBatch) -> Result<(), CudaError> {
        let n = self.check_batches(&[ek, dk])?;
        if n != 0 {
            ek.prepare_pair(Self::EK_BYTES, dk, Self::DK_BYTES)?;
            check(unsafe { ffi::latrust_keygen(self.stream, n, ek.data.ptr, dk.data.ptr) })?;
            ek.finish(Self::EK_BYTES);
            dk.finish(Self::DK_BYTES);
        }
        Ok(())
    }

    fn encaps(
        &mut self,
        key: &CudaByteBatch,
        shared: &mut CudaByteBatch,
        ciphertext: &mut CudaByteBatch,
    ) -> Result<(), CudaError> {
        let n = self.check_batches(&[key, shared, ciphertext])?;
        key.require_size(Self::EK_BYTES)?;
        if n != 0 {
            self.check_keys(n, key, false)?;
            shared.prepare_pair(Self::SHARED_BYTES, ciphertext, Self::CT_BYTES)?;
            check(unsafe {
                ffi::latrust_encaps(
                    self.stream,
                    n,
                    key.data.ptr,
                    shared.data.ptr,
                    ciphertext.data.ptr,
                )
            })?;
            shared.finish(Self::SHARED_BYTES);
            ciphertext.finish(Self::CT_BYTES);
        }
        Ok(())
    }

    fn decaps(
        &mut self,
        key: &CudaByteBatch,
        ciphertext: &CudaByteBatch,
        shared: &mut CudaByteBatch,
    ) -> Result<(), CudaError> {
        let n = self.check_batches(&[key, ciphertext, shared])?;
        key.require_size(Self::DK_BYTES)?;
        ciphertext.require_size(Self::CT_BYTES)?;
        if n != 0 {
            self.check_keys(n, key, true)?;
            shared.prepare(Self::SHARED_BYTES)?;
            check(unsafe {
                ffi::latrust_decaps(
                    self.stream,
                    n,
                    key.data.ptr,
                    ciphertext.data.ptr,
                    shared.data.ptr,
                )
            })?;
            shared.finish(Self::SHARED_BYTES);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;
