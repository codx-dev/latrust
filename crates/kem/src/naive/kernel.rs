use crate::{Kem, naive::NaiveKem};

impl NaiveKem {
    pub const fn reduce(self, value: i64) -> i32 {
        let sign = value >> 63;
        let magnitude = (value ^ sign).wrapping_sub(sign) as u64;
        let quotient = ((magnitude as u128 * Self::RECIPROCAL as u128) >> 64) as u64;

        let remainder = (magnitude - quotient * Self::Q) as i64;
        let q = Self::Q as i64;
        let residue = remainder - (q & -((remainder >= q) as i64));
        let centered = residue - (q & -((residue > q / 2) as i64));

        ((centered ^ sign) - sign) as i32
    }

    pub const fn add(self, a: i32, b: i32) -> i32 {
        self.reduce(a as i64 + b as i64)
    }

    pub const fn sub(self, a: i32, b: i32) -> i32 {
        self.reduce(a as i64 - b as i64)
    }

    pub const fn mul(self, a: i32, b: i32) -> i32 {
        self.reduce(a as i64 * b as i64)
    }

    pub const fn reduce_poly(self, values: &[i64], out: &mut [i32]) {
        let mut i = 0;
        while i < Self::N {
            out[i] = self.reduce(values[i]);
            i += 1;
        }
    }

    pub const fn add_poly(self, a: &[i32], b: &[i32], out: &mut [i32]) {
        let mut i = 0;
        while i < Self::N {
            out[i] = self.add(a[i], b[i]);
            i += 1;
        }
    }

    pub const fn sub_poly(self, a: &[i32], b: &[i32], out: &mut [i32]) {
        let mut i = 0;
        while i < Self::N {
            out[i] = self.sub(a[i], b[i]);
            i += 1;
        }
    }

    pub const fn ntt(self, a: &[i32], out: &mut [i32]) {
        out.copy_from_slice(a);

        let mut k = 1;
        let mut half = 128;

        while k < Self::ROOTS.len() {
            let block_len = 2 * half;
            let mut block_start = 0;

            while block_start < Self::N {
                let zeta = Self::ROOTS[k];
                k += 1;

                let mut j = 0;
                while j < half {
                    let low = out[block_start + j];
                    let high = self.mul(zeta, out[block_start + j + half]);
                    out[block_start + j] = self.add(low, high);
                    out[block_start + j + half] = self.sub(low, high);
                    j += 1;
                }

                block_start += block_len;
            }

            half /= 2;
        }
    }

    pub const fn inverse_ntt(self, a_hat: &[i32], out: &mut [i32]) {
        out.copy_from_slice(a_hat);

        let mut k = Self::ROOTS.len();
        let mut half = Self::N / k;

        while half <= 128 {
            let block_len = 2 * half;
            let mut block_start = 0;

            while block_start < Self::N {
                k -= 1;
                let zeta = Self::ROOTS[k];

                let mut j = 0;
                while j < half {
                    let low = out[block_start + j];
                    let high = out[block_start + j + half];
                    out[block_start + j] = self.add(low, high);
                    out[block_start + j + half] = self.mul(zeta, self.sub(high, low));
                    j += 1;
                }

                block_start += block_len;
            }

            half *= 2;
        }

        let mut i = 0;
        while i < Self::N {
            out[i] = self.mul(out[i], Self::SCALE);
            i += 1;
        }
    }

    pub const fn mul_ntt(self, a_hat: &[i32], b_hat: &[i32], out: &mut [i32]) {
        let mut i = 0;

        while i < Self::GAMMAS.len() {
            let j = 2 * i;

            let (a0, a1) = (a_hat[j], a_hat[j + 1]);
            let (b0, b1) = (b_hat[j], b_hat[j + 1]);

            let a0b0 = self.mul(a0, b0);
            let a1b1 = self.mul(a1, b1);
            let ga1b1 = self.mul(Self::GAMMAS[i], a1b1);

            let a0b1 = self.mul(a0, b1);
            let a1b0 = self.mul(a1, b0);

            out[j] = self.add(a0b0, ga1b1);
            out[j + 1] = self.add(a0b1, a1b0);

            i += 1;
        }
    }

    pub const fn mul_poly(self, a: &[i32], b: &[i32], out: &mut [i32]) {
        let mut a_hat = [0i32; Self::N];
        let mut b_hat = [0i32; Self::N];
        let mut ntt = [0i32; Self::N];

        self.ntt(a, &mut a_hat);
        self.ntt(b, &mut b_hat);
        self.mul_ntt(&a_hat, &b_hat, &mut ntt);
        self.inverse_ntt(&ntt, out);
    }
}
