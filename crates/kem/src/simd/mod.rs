//! ML-KEM-768 for x86-64 builds with AVX2 and AVX-512F enabled.
use core::array;

use bytes::{Bytes, BytesMut};

use crate::{
    Kem,
    rng::{Rng, WyRand},
    simd::{
        consts::CT_BYTES,
        keccak::{SHA3, SHAKE, Sponge},
        pke::VEC_BYTES,
    },
};

mod consts;
mod keccak;
mod kernel;
mod pke;

#[cfg(test)]
mod tests;

/// SIMD backend using the same deterministic prototype RNG as `NaiveKem`.
#[derive(Debug, Default, Clone, Copy)]
pub struct SimdKem {
    rng: WyRand,
}

impl SimdKem {
    pub const fn seeded(seed: u64) -> Self {
        Self {
            rng: WyRand::new(seed),
        }
    }
}

fn digest<const RATE: usize, const LEN: usize>(
    input: &[impl AsRef<[u8]>],
    suffix: u8,
) -> [[u8; LEN]; 8] {
    let mut views: [&[u8]; 8] = [&[]; 8];
    for (view, item) in views.iter_mut().zip(input) {
        *view = item.as_ref();
    }
    let block = Sponge::<RATE>::absorb(&views[..input.len()], suffix).next_block();
    block.map(|b| b[..LEN].try_into().unwrap())
}

impl Kem for SimdKem {
    type ReadBatch = [Bytes];
    type WriteBatch = [BytesMut];
    type Error = ();

    fn sha3_256(&mut self, input: &[Bytes], out: &mut [BytesMut]) -> Result<(), ()> {
        keccak::hash::<136>(input, out, SHA3, 32)
    }

    fn sha3_512(&mut self, input: &[Bytes], out: &mut [BytesMut]) -> Result<(), ()> {
        keccak::hash::<72>(input, out, SHA3, 64)
    }

    fn shake128(
        &mut self,
        input: &[Bytes],
        out: &mut [BytesMut],
        out_len: usize,
    ) -> Result<(), ()> {
        keccak::hash::<168>(input, out, SHAKE, out_len)
    }

    fn shake256(
        &mut self,
        input: &[Bytes],
        out: &mut [BytesMut],
        out_len: usize,
    ) -> Result<(), ()> {
        keccak::hash::<136>(input, out, SHAKE, out_len)
    }

    fn keygen(&mut self, encaps: &mut [BytesMut], decaps: &mut [BytesMut]) -> Result<(), ()> {
        if encaps.len() != decaps.len() {
            return Err(());
        }
        for (eks, dks) in encaps.chunks_mut(8).zip(decaps.chunks_mut(8)) {
            let n = eks.len();
            let mut seeds = [[0; 33]; 8];
            let mut z = [[0; 32]; 8];

            for i in 0..n {
                self.rng.fill(&mut seeds[i][..32]);
                self.rng.fill(&mut z[i]);
                seeds[i][32] = Self::K as u8;
            }

            let expanded = digest::<72, 64>(&seeds[..n], SHA3);

            for ((ek, dk), seed) in eks.iter_mut().zip(&mut *dks).zip(&expanded) {
                ek.resize(Self::EK_BYTES, 0);
                dk.resize(Self::DK_BYTES, 0);
                pke::keygen(seed, ek, &mut dk[..VEC_BYTES]);
                dk[VEC_BYTES..VEC_BYTES + Self::EK_BYTES].copy_from_slice(ek);
            }

            let hashes = digest::<136, 32>(eks, SHA3);

            for (i, dk) in dks.iter_mut().enumerate() {
                let (h, reject_seed) = dk[VEC_BYTES + Self::EK_BYTES..].split_at_mut(32);
                h.copy_from_slice(&hashes[i]);
                reject_seed.copy_from_slice(&z[i]);
            }
        }

        Ok(())
    }

    fn encaps(
        &mut self,
        key: &[Bytes],
        shared: &mut [BytesMut],
        ciphertext: &mut [BytesMut],
    ) -> Result<(), ()> {
        if key.len() != shared.len()
            || key.len() != ciphertext.len()
            || !key.iter().all(|k| pke::valid_ek(k))
        {
            return Err(());
        }

        for ((keys, outputs), cts) in key
            .chunks(8)
            .zip(shared.chunks_mut(8))
            .zip(ciphertext.chunks_mut(8))
        {
            let hashes = digest::<136, 32>(keys, SHA3);
            let mut inputs = [[0; 64]; 8];

            for i in 0..keys.len() {
                self.rng.fill(&mut inputs[i][..32]);
                inputs[i][32..].copy_from_slice(&hashes[i]);
            }

            let expanded = digest::<72, 64>(&inputs[..keys.len()], SHA3);

            for (i, ct) in cts.iter_mut().enumerate() {
                ct.resize(CT_BYTES, 0);
                pke::encrypt(&keys[i], &inputs[i][..32], &expanded[i][32..], ct);
                outputs[i].clear();
                outputs[i].extend_from_slice(&expanded[i][..32]);
            }
        }

        Ok(())
    }

    fn decaps(
        &mut self,
        key: &[Bytes],
        ciphertext: &[Bytes],
        shared: &mut [BytesMut],
    ) -> Result<(), ()> {
        const HASH_START: usize = VEC_BYTES + SimdKem::EK_BYTES;
        const Z_START: usize = HASH_START + 32;

        if key.len() != ciphertext.len()
            || key.len() != shared.len()
            || key.iter().any(|dk| dk.len() != Self::DK_BYTES)
            || ciphertext.iter().any(|ct| ct.len() != CT_BYTES)
        {
            return Err(());
        }

        for keys in key.chunks(8) {
            let public: [&[u8]; 8] =
                array::from_fn(|i| keys.get(i).map_or(&[][..], |dk| &dk[VEC_BYTES..HASH_START]));

            let hashes = digest::<136, 32>(&public[..keys.len()], SHA3);

            if keys
                .iter()
                .zip(hashes)
                .any(|(dk, h)| dk[HASH_START..Z_START] != h)
            {
                return Err(());
            }
        }

        for ((keys, cts), outputs) in key
            .chunks(8)
            .zip(ciphertext.chunks(8))
            .zip(shared.chunks_mut(8))
        {
            let mut inputs = [[0; 64]; 8];
            let mut reject_inputs = [[0; 32 + CT_BYTES]; 8];

            for (i, (dk, ct)) in keys.iter().zip(cts).enumerate() {
                inputs[i][..32].copy_from_slice(&pke::decrypt(&dk[..VEC_BYTES], ct));
                inputs[i][32..].copy_from_slice(&dk[HASH_START..Z_START]);
                reject_inputs[i][..32].copy_from_slice(&dk[Z_START..]);
                reject_inputs[i][32..].copy_from_slice(ct);
            }

            let expanded = digest::<72, 64>(&inputs[..keys.len()], SHA3);
            let fallback = digest::<136, 32>(&reject_inputs[..keys.len()], SHAKE);

            for (i, out) in outputs.iter_mut().enumerate() {
                let mut expected = [0; CT_BYTES];

                pke::encrypt(
                    &keys[i][VEC_BYTES..HASH_START],
                    &inputs[i][..32],
                    &expanded[i][32..],
                    &mut expected,
                );

                let difference = expected
                    .iter()
                    .zip(&cts[i][..])
                    .fold(0u8, |d, (a, b)| d | (a ^ b));

                let mask = 0u8.wrapping_sub((difference == 0) as u8);
                out.resize(32, 0);

                for (j, dst) in out.iter_mut().enumerate() {
                    *dst = fallback[i][j] ^ (mask & (fallback[i][j] ^ expanded[i][j]));
                }
            }
        }

        Ok(())
    }
}
