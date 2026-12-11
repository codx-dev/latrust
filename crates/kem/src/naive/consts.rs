use crate::{Kem, naive::NaiveKem};

impl NaiveKem {
    pub const RECIPROCAL: u64 = ((1_u128 << 64) / <Self as Kem>::Q as u128) as u64;

    pub const ROOTS: [i32; 128] = {
        let mut table = [0i32; 128];
        bit_reversed_powers(1, 17, 3_329, &mut table);
        table
    };

    pub const GAMMAS: [i32; 128] = {
        let mut table = [0i32; 128];
        bit_reversed_powers(17, 17 * 17, 3_329, &mut table);
        table
    };

    pub const SCALE: i32 = {
        let q = Self::Q as i64;

        let (mut t, mut new_t) = (0_i64, 1_i64);
        let (mut r, mut new_r) = (q, 128_i64);

        while new_r != 0 {
            let quotient = r / new_r;
            (t, new_t) = (new_t, t - quotient * new_t);
            (r, new_r) = (new_r, r - quotient * new_r);
        }

        let inverse = if t < 0 { t + q } else { t };
        let centered = if inverse > q / 2 {
            inverse - q
        } else {
            inverse
        };

        centered as i32
    };

    // ML-KEM-768

    pub const K: usize = 3;
    pub const ETA1: usize = 2;

    pub const N: usize = 256;
    pub const SEED_BYTES: usize = 32;
    pub const POLY_BYTES: usize = Self::N * 12 / 8;

    pub const EK_BYTES: usize = Self::K * Self::POLY_BYTES + Self::SEED_BYTES;
    pub const DK_BYTES: usize = Self::K * Self::POLY_BYTES + Self::EK_BYTES + 32 + 32;

    pub const DU: usize = 10;
    pub const DV: usize = 4;
}

/// Store start * step^i (mod q) at the bit reversal of i.
const fn bit_reversed_powers<const N: usize>(start: i64, step: i64, q: i64, out: &mut [i32; N]) {
    let mut power = start;
    let mut i = 0_usize;

    while i < N {
        let reversed = i.reverse_bits() >> (usize::BITS - N.trailing_zeros());
        out[reversed] = power as i32;
        power = power * step % q;
        i += 1;
    }
}
