//! Deterministic ML-KEM-768 polynomial sampling, encryption and decryption.
use core::array;

use crate::simd::{
    SimdKem,
    consts::{K, N, Q},
    keccak::{SHAKE, Sponge},
    kernel::{self, Poly},
};

pub(super) const VEC_BYTES: usize = K * SimdKem::POLY_BYTES;
const U_BYTES: usize = N * SimdKem::DU / 8;

fn unpack12(b: &[u8]) -> [i16; 2] {
    let word = u32::from_le_bytes([b[0], b[1], b[2], 0]);
    [(word & 4095) as i16, (word >> 12) as i16]
}

pub(super) fn valid_ek(ek: &[u8]) -> bool {
    ek.len() == SimdKem::EK_BYTES
        && ek[..VEC_BYTES]
            .chunks_exact(3)
            .flat_map(unpack12)
            .all(|x| x < Q)
}

fn decode_poly(bytes: &[u8]) -> Poly {
    let mut p = [0; N];
    for (pair, b) in p
        .as_chunks_mut::<2>()
        .0
        .iter_mut()
        .zip(bytes.chunks_exact(3))
    {
        *pair = unpack12(b).map(|x| {
            // ByteDecode12 also accepts noncanonical encodings inside a dk.
            let d = x - Q;
            d + ((d >> 15) & Q)
        });
    }
    p
}

fn encode_poly(p: &Poly, out: &mut [u8]) {
    for ([a, b], dst) in p.as_chunks::<2>().0.iter().zip(out.chunks_exact_mut(3)) {
        let word = *a as u32 | ((*b as u32) << 12);
        dst.copy_from_slice(&word.to_le_bytes()[..3]);
    }
}

fn compress(p: &Poly, bits: usize, out: &mut [u8]) {
    for (group, dst) in p
        .as_chunks::<4>()
        .0
        .iter()
        .zip(out.chunks_exact_mut(4 * bits / 8))
    {
        let mut packed = 0u64;
        for (j, &x) in group.iter().enumerate() {
            let rounded = (((x as u32) << bits) + Q as u32 / 2) / Q as u32;
            packed |= (u64::from(rounded) & ((1 << bits) - 1)) << (j * bits);
        }
        dst.copy_from_slice(&packed.to_le_bytes()[..4 * bits / 8]);
    }
}

fn decompress(bytes: &[u8], bits: usize) -> Poly {
    let mut p = [0; N];
    for (dst, src) in p
        .as_chunks_mut::<4>()
        .0
        .iter_mut()
        .zip(bytes.chunks_exact(4 * bits / 8))
    {
        let mut word = [0; 8];
        word[..src.len()].copy_from_slice(src);
        let packed = u64::from_le_bytes(word);
        for (j, x) in dst.iter_mut().enumerate() {
            let c = (packed >> (j * bits)) & ((1 << bits) - 1);
            *x = ((c * Q as u64 + (1 << (bits - 1))) >> bits) as i16;
        }
    }
    p
}

fn matrix(rho: &[u8], transpose: bool) -> [[Poly; K]; K] {
    let mut entries = [[[0i16; N]; K]; K];
    for (batch, group) in entries.as_flattened_mut().chunks_mut(8).enumerate() {
        let seeds: [[u8; 34]; 8] = array::from_fn(|lane| {
            let index = batch * 8 + lane;
            let (row, col) = ((index / K) as u8, (index % K) as u8);
            let mut seed = [0; 34];
            seed[..32].copy_from_slice(rho);
            seed[32..].copy_from_slice(&if transpose { [row, col] } else { [col, row] });
            seed
        });
        let views = seeds.each_ref().map(|seed| &seed[..]);
        let mut sponge = Sponge::<168>::absorb(&views[..group.len()], SHAKE);
        let mut filled = [0; 8];
        while filled[..group.len()].iter().any(|&n| n < N) {
            let block = sponge.next_block();
            for ((p, n), bytes) in group.iter_mut().zip(&mut filled).zip(&block) {
                for x in bytes
                    .chunks_exact(3)
                    .flat_map(unpack12)
                    .filter(|&x| x < Q)
                    .take(N - *n)
                {
                    p[*n] = x;
                    *n += 1;
                }
            }
        }
    }
    entries
}

fn noise<const COUNT: usize>(seed: &[u8]) -> [Poly; COUNT] {
    // eta1 = eta2 = 2: each nibble yields one coefficient, so a single
    // SHAKE256 rate block contains all 128 bytes needed for one polynomial.
    let seeds: [[u8; 33]; COUNT] = array::from_fn(|nonce| {
        let mut input = [0; 33];
        input[..32].copy_from_slice(seed);
        input[32] = nonce as u8;
        input
    });
    let views = seeds.each_ref().map(|s| &s[..]);
    let block = Sponge::<136>::absorb(&views, SHAKE).next_block();
    array::from_fn(|lane| {
        array::from_fn(|i| {
            let nibble = (block[lane][i / 2] >> (4 * (i % 2))) & 15;
            let x = (nibble & 3).count_ones() as i16 - (nibble >> 2).count_ones() as i16;
            x + ((x >> 15) & Q)
        })
    })
}

pub(super) fn keygen(expanded: &[u8], ek: &mut [u8], encoded_s: &mut [u8]) {
    let (rho, sigma) = expanded.split_at(32);
    let mut samples = noise::<{ 2 * K }>(sigma);
    for p in &mut samples {
        kernel::ntt(p);
    }
    let (s, e) = samples.split_at_mut(K);
    for (p, dst) in s
        .iter()
        .zip(encoded_s.chunks_exact_mut(SimdKem::POLY_BYTES))
    {
        encode_poly(p, dst);
    }
    let (encoded_t, seed) = ek.split_at_mut(VEC_BYTES);
    seed.copy_from_slice(rho);
    for ((row, t), dst) in matrix(rho, false)
        .iter()
        .zip(e)
        .zip(encoded_t.chunks_exact_mut(SimdKem::POLY_BYTES))
    {
        for (a, s) in row.iter().zip(&*s) {
            kernel::mul_acc(t, a, s);
        }
        encode_poly(t, dst);
    }
}

pub(super) fn encrypt(ek: &[u8], m: &[u8], r: &[u8], ct: &mut [u8]) {
    let (encoded_t, rho) = ek.split_at(VEC_BYTES);
    let mut samples = noise::<{ 2 * K + 1 }>(r);
    let (y, errors) = samples.split_at_mut(K);
    for p in &mut *y {
        kernel::ntt(p);
    }
    let (encoded_u, encoded_v) = ct.split_at_mut(K * U_BYTES);
    for ((row, e1), dst) in matrix(rho, true)
        .iter()
        .zip(errors.iter())
        .zip(encoded_u.chunks_exact_mut(U_BYTES))
    {
        let mut u = [0; N];
        for (a, y) in row.iter().zip(&*y) {
            kernel::mul_acc(&mut u, a, y);
        }
        kernel::inverse_ntt(&mut u);
        kernel::add_assign(&mut u, e1);
        compress(&u, SimdKem::DU, dst);
    }
    let mut v = [0; N];
    for (t, y) in encoded_t.chunks_exact(SimdKem::POLY_BYTES).zip(y) {
        kernel::mul_acc(&mut v, &decode_poly(t), y);
    }
    kernel::inverse_ntt(&mut v);
    kernel::add_assign(&mut v, &errors[K]);
    let message = array::from_fn(|i| i16::from((m[i / 8] >> (i % 8)) & 1) * ((Q + 1) / 2));
    kernel::add_assign(&mut v, &message);
    compress(&v, SimdKem::DV, encoded_v);
}

pub(super) fn decrypt(encoded_s: &[u8], ct: &[u8]) -> [u8; 32] {
    let (encoded_u, encoded_v) = ct.split_at(K * U_BYTES);
    let mut inner = [0; N];
    for (s, u) in encoded_s
        .chunks_exact(SimdKem::POLY_BYTES)
        .zip(encoded_u.chunks_exact(U_BYTES))
    {
        let mut u_hat = decompress(u, SimdKem::DU);
        kernel::ntt(&mut u_hat);
        kernel::mul_acc(&mut inner, &decode_poly(s), &u_hat);
    }
    kernel::inverse_ntt(&mut inner);
    let mut diff = decompress(encoded_v, SimdKem::DV);
    kernel::sub_assign(&mut diff, &inner);
    let mut m = [0u8; 32];
    for (i, &x) in diff.iter().enumerate() {
        let bit = ((2 * x as u32 + Q as u32 / 2) / Q as u32) as u8 & 1;
        m[i / 8] |= bit << (i % 8);
    }
    m
}
