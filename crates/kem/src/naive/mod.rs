use core::{array, slice};

use bytes::{Bytes, BytesMut};
use sha3::Digest as _;
use shake::{ExtendableOutput as _, Update as _};

use crate::Kem;
use crate::rng::{Rng, WyRand};

mod consts;
mod kernel;

#[cfg(test)]
mod tests;

#[derive(Debug, Default, Clone, Copy)]
pub struct NaiveKem {
    rng: WyRand,
}

impl NaiveKem {
    pub const fn seeded(seed: u64) -> Self {
        Self {
            rng: WyRand::new(seed),
        }
    }
}

impl Kem for NaiveKem {
    type ReadBatch = [Bytes];
    type WriteBatch = [BytesMut];
    type Error = ();

    fn sha3_256(
        &mut self,
        input: &Self::ReadBatch,
        out: &mut Self::WriteBatch,
    ) -> Result<(), Self::Error> {
        if input.len() != out.len() {
            return Err(());
        }

        for (i, o) in input.iter().zip(out.iter_mut()) {
            o.resize(32, 0);

            sha3::Sha3_256::default()
                .chain_update(i)
                .finalize_into((&mut o[..32]).try_into().unwrap());
        }

        Ok(())
    }

    fn sha3_512(
        &mut self,
        input: &Self::ReadBatch,
        out: &mut Self::WriteBatch,
    ) -> Result<(), Self::Error> {
        if input.len() != out.len() {
            return Err(());
        }

        for (i, o) in input.iter().zip(out.iter_mut()) {
            o.resize(64, 0);

            sha3::Sha3_512::default()
                .chain_update(i)
                .finalize_into((&mut o[..64]).try_into().unwrap());
        }

        Ok(())
    }

    fn shake128(
        &mut self,
        input: &Self::ReadBatch,
        out: &mut Self::WriteBatch,
        out_len: usize,
    ) -> Result<(), Self::Error> {
        if input.len() != out.len() {
            return Err(());
        }

        for (i, o) in input.iter().zip(out.iter_mut()) {
            o.resize(out_len, 0);

            shake::Shake128::default()
                .chain(i)
                .finalize_xof_into(&mut o[..out_len]);
        }

        Ok(())
    }

    fn shake256(
        &mut self,
        input: &Self::ReadBatch,
        out: &mut Self::WriteBatch,
        out_len: usize,
    ) -> Result<(), Self::Error> {
        if input.len() != out.len() {
            return Err(());
        }

        for (i, o) in input.iter().zip(out.iter_mut()) {
            o.resize(out_len, 0);

            shake::Shake256::default()
                .chain(i)
                .finalize_xof_into(&mut o[..out_len]);
        }

        Ok(())
    }

    fn keygen(
        &mut self,
        encaps: &mut Self::WriteBatch,
        decaps: &mut Self::WriteBatch,
    ) -> Result<(), Self::Error> {
        if encaps.len() != decaps.len() {
            return Err(());
        }

        for (ek, dk) in encaps.iter_mut().zip(decaps) {
            let mut d = BytesMut::zeroed(Self::SEED_BYTES + 1);
            let mut z = [0; Self::SEED_BYTES];
            let mut expanded = [BytesMut::zeroed(64)];

            self.rng.fill(&mut d[..Self::SEED_BYTES]);
            self.rng.fill(&mut z);

            d[Self::SEED_BYTES] = Self::K as u8;

            self.sha3_512(&[d.freeze()], &mut expanded)?;

            let (rho, sigma) = expanded[0].split_at(Self::SEED_BYTES);

            let noise_inputs: [Bytes; 2 * Self::K] = array::from_fn(|nonce| {
                let mut input = BytesMut::zeroed(Self::SEED_BYTES + 1);
                input[..Self::SEED_BYTES].copy_from_slice(sigma);
                input[Self::SEED_BYTES] = nonce as u8;
                input.freeze()
            });

            let mut noise_bytes: [BytesMut; 2 * Self::K] = array::from_fn(|_| BytesMut::zeroed(32));

            self.shake256(&noise_inputs, &mut noise_bytes, 64 * Self::ETA1)?;

            let mut s_hat = [[0; Self::N]; Self::K];
            let mut t_hat = [[0; Self::N]; Self::K];

            for (hat, bytes) in s_hat.iter_mut().chain(&mut t_hat).zip(&noise_bytes) {
                let mut noise = [0; Self::N];

                for (pair, &byte) in noise.chunks_exact_mut(2).zip(bytes.iter()) {
                    for (coeff, nibble) in pair.iter_mut().zip([byte & 15, byte >> 4]) {
                        let c3 = (nibble & 3).count_ones() as i32;
                        let c2 = (nibble >> 2).count_ones() as i32;

                        *coeff = c3 - c2;
                    }
                }

                self.ntt(&noise, hat);
            }

            for (row, t) in t_hat.iter_mut().enumerate() {
                for (col, s) in s_hat.iter().enumerate() {
                    let mut input = BytesMut::zeroed(Self::SEED_BYTES + 2);

                    input[..Self::SEED_BYTES].copy_from_slice(rho);
                    input[Self::SEED_BYTES] = col as u8;
                    input[Self::SEED_BYTES + 1] = row as u8;

                    let input = [input.freeze()];

                    let mut stream = [BytesMut::new()];
                    let mut a_hat = [0; Self::N];
                    let mut filled = 0;

                    while filled < Self::N {
                        // Each SHAKE128 block adds 168 bytes to the same XOF prefix.
                        let start = stream[0].len();

                        self.shake128(&input, &mut stream, start + 168)?;

                        let candidates = stream[0][start..].chunks_exact(3).flat_map(|b| {
                            let packed = i32::from_le_bytes([b[0], b[1], b[2], 0]);
                            [packed & 0xfff, packed >> 12]
                        });

                        for x in candidates
                            .filter(|&x| x < Self::Q as i32)
                            .take(Self::N - filled)
                        {
                            a_hat[filled] = x;
                            filled += 1;
                        }
                    }

                    let mut product = [0; Self::N];

                    self.mul_ntt(&a_hat, s, &mut product);

                    for (coeff, term) in t.iter_mut().zip(product) {
                        *coeff = self.add(*coeff, term);
                    }
                }
            }

            ek.clear();
            dk.clear();
            ek.reserve(Self::EK_BYTES);
            dk.reserve(Self::DK_BYTES);

            let canonical = |x: i32| (x + ((x >> 31) & Self::Q as i32)) as u32;

            for (polys, out) in [(&t_hat, &mut *ek), (&s_hat, &mut *dk)] {
                for poly in polys {
                    for pair in poly.chunks_exact(2) {
                        let packed = canonical(pair[0]) | (canonical(pair[1]) << 12);

                        out.extend_from_slice(&packed.to_le_bytes()[..3]);
                    }
                }
            }

            ek.extend_from_slice(rho);

            let mut hash = [BytesMut::zeroed(32)];

            self.sha3_256(&[Bytes::copy_from_slice(ek)], &mut hash)?;

            dk.extend_from_slice(ek);
            dk.extend_from_slice(&hash[0]);
            dk.extend_from_slice(&z);
        }

        Ok(())
    }

    fn encaps(
        &mut self,
        key: &Self::ReadBatch,
        shared: &mut Self::WriteBatch,
        ciphertext: &mut Self::WriteBatch,
    ) -> Result<(), Self::Error> {
        if key.len() != shared.len() || key.len() != ciphertext.len() {
            return Err(());
        }

        let unpack12 = |b: &[u8]| {
            let packed = i32::from_le_bytes([b[0], b[1], b[2], 0]);
            [packed & 0xfff, packed >> 12]
        };

        let encoded_t_len = Self::K * Self::POLY_BYTES;

        for ek in key {
            if ek.len() != Self::EK_BYTES
                || ek[..encoded_t_len]
                    .chunks_exact(3)
                    .flat_map(unpack12)
                    .any(|x| x >= Self::Q as i32)
            {
                return Err(());
            }
        }

        for ((ek, shared_key), ct) in key.iter().zip(shared).zip(ciphertext) {
            let (encoded_t, rho) = ek.split_at(encoded_t_len);

            let mut m = [0; Self::SEED_BYTES];
            self.rng.fill(&mut m);

            let mut hash = [BytesMut::zeroed(64)];
            self.sha3_256(slice::from_ref(ek), &mut hash)?;

            let mut input = BytesMut::from(&m[..]);
            input.extend_from_slice(&hash[0]);

            self.sha3_512(&[input.freeze()], &mut hash)?;

            let (secret, r) = hash[0].split_at(Self::SEED_BYTES);

            // ML-KEM-768 uses eta = 2 for y, e1, and e2, in that nonce order.
            let seeds: [Bytes; 2 * Self::K + 1] = array::from_fn(|nonce| {
                let mut seed = BytesMut::from(r);
                seed.extend_from_slice(&[nonce as u8]);
                seed.freeze()
            });

            let mut prf: [BytesMut; 2 * Self::K + 1] = array::from_fn(|_| BytesMut::new());

            self.shake256(&seeds, &mut prf, 64 * Self::ETA1)?;

            let noise: [[i32; Self::N]; 2 * Self::K + 1] = prf.map(|bytes| {
                array::from_fn(|i| {
                    let nibble = (bytes[i / 2] >> (4 * (i % 2))) & 15;
                    (nibble & 3).count_ones() as i32 - (nibble >> 2).count_ones() as i32
                })
            });

            let mut y_hat = [[0; Self::N]; Self::K];

            for (hat, y) in y_hat.iter_mut().zip(&noise) {
                self.ntt(y, hat);
            }

            // u = inverse_ntt(A_hatᵀ * y_hat) + e1
            let mut u = [[0; Self::N]; Self::K];

            for (row, u_row) in u.iter_mut().enumerate() {
                let mut sum = [0; Self::N];

                for (col, y) in y_hat.iter().enumerate() {
                    let mut stream = [BytesMut::new()];
                    let mut a_hat = [0; Self::N];
                    let mut filled = 0;

                    let mut seed = BytesMut::from(rho);
                    seed.extend_from_slice(&[row as u8, col as u8]);
                    let seed = [seed.freeze()];

                    while filled < Self::N {
                        let start = stream[0].len();

                        self.shake128(&seed, &mut stream, start + 168)?;

                        for x in stream[0][start..]
                            .chunks_exact(3)
                            .flat_map(unpack12)
                            .filter(|&x| x < Self::Q as i32)
                            .take(Self::N - filled)
                        {
                            a_hat[filled] = x;
                            filled += 1;
                        }
                    }

                    let mut product = [0; Self::N];

                    self.mul_ntt(&a_hat, y, &mut product);

                    for (coeff, term) in sum.iter_mut().zip(product) {
                        *coeff = self.add(*coeff, term);
                    }
                }

                self.inverse_ntt(&sum, u_row);

                for (coeff, &e1) in u_row.iter_mut().zip(&noise[Self::K + row]) {
                    *coeff = self.add(*coeff, e1);
                }
            }

            // v = inverse_ntt(t_hatᵀ * y_hat) + e2 + message
            let mut sum = [0; Self::N];

            for (encoded, y) in encoded_t.chunks_exact(Self::POLY_BYTES).zip(&y_hat) {
                let mut t_hat = [0; Self::N];

                for (pair, b) in t_hat.chunks_exact_mut(2).zip(encoded.chunks_exact(3)) {
                    pair.copy_from_slice(&unpack12(b));
                }

                let mut product = [0; Self::N];

                self.mul_ntt(&t_hat, y, &mut product);

                for (coeff, term) in sum.iter_mut().zip(product) {
                    *coeff = self.add(*coeff, term);
                }
            }

            let mut v = [0; Self::N];

            self.inverse_ntt(&sum, &mut v);

            for (i, coeff) in v.iter_mut().enumerate() {
                let bit = (m[i / 8] >> (i % 8)) & 1;
                let message = i32::from(bit) * ((Self::Q + 1) / 2) as i32;

                *coeff = self.add(self.add(*coeff, noise[2 * Self::K][i]), message);
            }

            ct.clear();
            ct.reserve(Self::N * (Self::K * Self::DU + Self::DV) / 8);

            for (poly, bits) in u.iter().map(|p| (p, Self::DU)).chain([(&v, Self::DV)]) {
                for group in poly.chunks_exact(4) {
                    let mut packed = 0u64;

                    for (i, &coeff) in group.iter().enumerate() {
                        let x = (coeff + ((coeff >> 31) & Self::Q as i32)) as u64;
                        let rounded = ((x << bits) + Self::Q / 2) / Self::Q;

                        packed |= (rounded & ((1 << bits) - 1)) << (i * bits);
                    }

                    ct.extend_from_slice(&packed.to_le_bytes()[..4 * bits / 8]);
                }
            }

            shared_key.clear();
            shared_key.extend_from_slice(secret);
        }

        Ok(())
    }

    fn decaps(
        &mut self,
        key: &Self::ReadBatch,
        ciphertext: &Self::ReadBatch,
        shared: &mut Self::WriteBatch,
    ) -> Result<(), Self::Error> {
        if key.len() != ciphertext.len() || key.len() != shared.len() {
            return Err(());
        }

        let polyvec_len = Self::K * Self::POLY_BYTES;
        let hash_start = polyvec_len + Self::EK_BYTES;
        let z_start = hash_start + Self::SEED_BYTES;
        let u_poly_len = Self::N * Self::DU / 8;
        let ct_len = Self::K * u_poly_len + Self::N * Self::DV / 8;

        for (dk, ct) in key.iter().zip(ciphertext) {
            if dk.len() != Self::DK_BYTES || ct.len() != ct_len {
                return Err(());
            }

            let mut hash = [BytesMut::new()];

            self.sha3_256(&[dk.slice(polyvec_len..hash_start)], &mut hash)?;

            if hash[0][..] != dk[hash_start..z_start] {
                return Err(());
            }
        }

        let unpack12 = |b: &[u8]| {
            let packed = i32::from_le_bytes([b[0], b[1], b[2], 0]);
            [packed & 0xfff, packed >> 12]
        };

        let decode_poly = |bytes: &[u8]| {
            let mut poly = [0; Self::N];
            for (pair, b) in poly.chunks_exact_mut(2).zip(bytes.chunks_exact(3)) {
                pair.copy_from_slice(&unpack12(b));
            }
            poly
        };

        let decompress = |bytes: &[u8], bits: usize| {
            let mut poly = [0; Self::N];
            for (coeffs, group) in poly
                .as_chunks_mut::<4>()
                .0
                .iter_mut()
                .zip(bytes.chunks_exact(4 * bits / 8))
            {
                let mut word = [0; 8];

                word[..group.len()].copy_from_slice(group);

                let packed = u64::from_le_bytes(word);
                for (i, coeff) in coeffs.iter_mut().enumerate() {
                    let x = (packed >> (i * bits)) & ((1 << bits) - 1);

                    *coeff = ((x * Self::Q + (1 << (bits - 1))) >> bits) as i32;
                }
            }

            poly
        };

        for ((dk, ct), out) in key.iter().zip(ciphertext).zip(shared) {
            let (encoded_s, ek) = dk[..hash_start].split_at(polyvec_len);
            let (encoded_t, rho) = ek.split_at(polyvec_len);
            let (encoded_u, encoded_v) = ct.split_at(Self::K * u_poly_len);

            // Recover m from v - inverse_ntt(s_hatᵀ * ntt(u)).
            let mut sum = [0; Self::N];
            for (s, u) in encoded_s
                .as_chunks::<{ Self::POLY_BYTES }>()
                .0
                .iter()
                .zip(encoded_u.chunks_exact(u_poly_len))
            {
                let mut u_hat = [0; Self::N];
                self.ntt(&decompress(u, Self::DU), &mut u_hat);

                let mut product = [0; Self::N];
                self.mul_ntt(&decode_poly(s), &u_hat, &mut product);

                for (coeff, term) in sum.iter_mut().zip(product) {
                    *coeff = self.add(*coeff, term);
                }
            }

            let mut inner = [0; Self::N];
            self.inverse_ntt(&sum, &mut inner);

            let mut m = [0u8; Self::SEED_BYTES];
            for (i, v) in decompress(encoded_v, Self::DV).into_iter().enumerate() {
                let diff = self.sub(v, inner[i]);
                let x = (diff + ((diff >> 31) & Self::Q as i32)) as u64;
                let bit = ((2 * x + Self::Q / 2) / Self::Q) as u8 & 1;

                m[i / 8] |= bit << (i % 8);
            }

            let mut input = BytesMut::from(&m[..]);
            input.extend_from_slice(&dk[hash_start..z_start]);

            let mut hash = [BytesMut::new()];
            self.sha3_512(&[input.freeze()], &mut hash)?;

            let (candidate, r) = hash[0].split_at(Self::SEED_BYTES);

            // Re-encrypt m with r. The PRF returns y, e1, and e2 in nonce order.
            let seeds: [Bytes; 2 * Self::K + 1] = array::from_fn(|nonce| {
                let mut seed = BytesMut::from(r);
                seed.extend_from_slice(&[nonce as u8]);
                seed.freeze()
            });

            let mut prf: [BytesMut; 2 * Self::K + 1] = array::from_fn(|_| BytesMut::new());
            self.shake256(&seeds, &mut prf, 64 * Self::ETA1)?;

            let noise: [[i32; Self::N]; 2 * Self::K + 1] = prf.map(|bytes| {
                array::from_fn(|i| {
                    let nibble = (bytes[i / 2] >> (4 * (i % 2))) & 15;
                    (nibble & 3).count_ones() as i32 - (nibble >> 2).count_ones() as i32
                })
            });

            let mut y_hat = [[0; Self::N]; Self::K];
            for (hat, y) in y_hat.iter_mut().zip(&noise) {
                self.ntt(y, hat);
            }

            let mut expected_ct = BytesMut::with_capacity(ct_len);

            // The first K dot products use rows of A_hatᵀ for u. The last uses t_hat for v.
            for (row, error) in noise[Self::K..].iter().enumerate() {
                let mut sum = [0; Self::N];

                for (col, y) in y_hat.iter().enumerate() {
                    let factor = if row == Self::K {
                        let start = col * Self::POLY_BYTES;

                        decode_poly(&encoded_t[start..start + Self::POLY_BYTES])
                    } else {
                        let mut seed = BytesMut::from(rho);
                        seed.extend_from_slice(&[row as u8, col as u8]);
                        let seed = [seed.freeze()];

                        let mut stream = [BytesMut::new()];
                        let mut a_hat = [0; Self::N];
                        let mut filled = 0;

                        while filled < Self::N {
                            let start = stream[0].len();

                            self.shake128(&seed, &mut stream, start + 168)?;

                            for x in stream[0][start..]
                                .as_chunks::<3>()
                                .0
                                .iter()
                                .map(|m| &m[..])
                                .flat_map(unpack12)
                                .filter(|&x| x < Self::Q as i32)
                                .take(Self::N - filled)
                            {
                                a_hat[filled] = x;
                                filled += 1;
                            }
                        }

                        a_hat
                    };

                    let mut product = [0; Self::N];
                    self.mul_ntt(&factor, y, &mut product);

                    for (coeff, term) in sum.iter_mut().zip(product) {
                        *coeff = self.add(*coeff, term);
                    }
                }

                let mut poly = [0; Self::N];
                self.inverse_ntt(&sum, &mut poly);

                for (coeff, &e) in poly.iter_mut().zip(error) {
                    *coeff = self.add(*coeff, e);
                }

                let bits = if row == Self::K {
                    for (i, coeff) in poly.iter_mut().enumerate() {
                        let bit = i32::from((m[i / 8] >> (i % 8)) & 1);
                        *coeff = self.add(*coeff, bit * Self::Q.div_ceil(2) as i32);
                    }
                    Self::DV
                } else {
                    Self::DU
                };

                for group in poly.as_chunks::<4>().0 {
                    let mut packed = 0u64;

                    for (i, &coeff) in group.iter().enumerate() {
                        let x = (coeff + ((coeff >> 31) & Self::Q as i32)) as u64;
                        let rounded = ((x << bits) + Self::Q / 2) / Self::Q;

                        packed |= (rounded & ((1 << bits) - 1)) << (i * bits);
                    }
                    expected_ct.extend_from_slice(&packed.to_le_bytes()[..4 * bits / 8]);
                }
            }

            let mut input = BytesMut::from(&dk[z_start..]);

            input.extend_from_slice(ct);

            self.shake256(&[input.freeze()], slice::from_mut(out), Self::SEED_BYTES)?;

            let difference = expected_ct
                .iter()
                .zip(ct.iter())
                .fold(0u8, |d, (a, b)| d | (a ^ b));

            let accept_mask = 0u8.wrapping_sub((difference == 0) as u8);

            for (fallback, &valid) in out.iter_mut().zip(candidate) {
                *fallback ^= accept_mask & (*fallback ^ valid);
            }
        }

        Ok(())
    }
}
