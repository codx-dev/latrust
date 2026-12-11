use crate::{Kem, naive::NaiveKem, simd::SimdKem};

impl SimdKem {
    pub const N: usize = NaiveKem::N;
    pub const K: usize = NaiveKem::K;
    pub const ETA1: usize = NaiveKem::ETA1;
    pub const SEED_BYTES: usize = NaiveKem::SEED_BYTES;
    pub const POLY_BYTES: usize = NaiveKem::POLY_BYTES;
    pub const EK_BYTES: usize = NaiveKem::EK_BYTES;
    pub const DK_BYTES: usize = NaiveKem::DK_BYTES;
    pub const DU: usize = NaiveKem::DU;
    pub const DV: usize = NaiveKem::DV;
}

pub(super) const Q: i16 = SimdKem::Q as i16;
pub(super) const K: usize = SimdKem::K;
pub(super) const N: usize = SimdKem::N;
pub(super) const CT_BYTES: usize = N * (K * SimdKem::DU + SimdKem::DV) / 8;

pub(super) const fn mont(x: i32) -> i16 {
    ((x as i64 * 65536).rem_euclid(Q as i64)) as i16
}

pub(super) const ROOTS: [i16; 128] = {
    let mut roots = [0; 128];
    let mut i = 0;
    while i < roots.len() {
        roots[i] = mont(NaiveKem::ROOTS[i]);
        i += 1;
    }
    roots
};

pub(super) const GAMMAS: [i16; N] = {
    let mut gammas = [0; N];
    let mut i = 0;
    while i < N {
        gammas[i] = mont(NaiveKem::GAMMAS[i / 2]);
        i += 1;
    }
    gammas
};
