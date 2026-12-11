#![no_std]

use core::fmt;

extern crate alloc;

#[cfg(test)]
mod benchmarks;

pub mod naive;
pub mod rng;

#[cfg(feature = "cuda")]
pub mod cuda;

#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx2",
    target_feature = "avx512f"
))]
pub mod simd;

pub trait Kem {
    type ReadBatch: ?Sized;
    type WriteBatch: ?Sized;
    type Error: fmt::Debug;

    const Q: u64 = 3_329;

    fn sha3_256(
        &mut self,
        input: &Self::ReadBatch,
        out: &mut Self::WriteBatch,
    ) -> Result<(), Self::Error>;

    fn sha3_512(
        &mut self,
        input: &Self::ReadBatch,
        out: &mut Self::WriteBatch,
    ) -> Result<(), Self::Error>;

    fn shake128(
        &mut self,
        input: &Self::ReadBatch,
        out: &mut Self::WriteBatch,
        out_len: usize,
    ) -> Result<(), Self::Error>;

    fn shake256(
        &mut self,
        input: &Self::ReadBatch,
        out: &mut Self::WriteBatch,
        out_len: usize,
    ) -> Result<(), Self::Error>;

    fn keygen(
        &mut self,
        encaps: &mut Self::WriteBatch,
        decaps: &mut Self::WriteBatch,
    ) -> Result<(), Self::Error>;

    fn encaps(
        &mut self,
        key: &Self::ReadBatch,
        shared: &mut Self::WriteBatch,
        ciphertext: &mut Self::WriteBatch,
    ) -> Result<(), Self::Error>;

    fn decaps(
        &mut self,
        key: &Self::ReadBatch,
        ciphertext: &Self::ReadBatch,
        shared: &mut Self::WriteBatch,
    ) -> Result<(), Self::Error>;
}
