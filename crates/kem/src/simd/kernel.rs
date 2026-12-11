use core::{arch::x86_64::*, array, mem};

use crate::{
    naive::NaiveKem,
    simd::consts::{GAMMAS, N, Q, ROOTS, mont},
};

pub(super) type Poly = [i16; N];
type V = __m256i;

#[inline]
fn load(words: &[i16; 16]) -> V {
    unsafe { mem::transmute(*words) }
}

#[inline]
fn words(v: V) -> [i16; 16] {
    unsafe { mem::transmute(v) }
}

#[target_feature(enable = "avx2")]
fn positive(x: V) -> V {
    _mm256_add_epi16(
        x,
        _mm256_and_si256(_mm256_srai_epi16::<15>(x), _mm256_set1_epi16(Q)),
    )
}

#[target_feature(enable = "avx2")]
fn add(a: V, b: V) -> V {
    positive(_mm256_sub_epi16(
        _mm256_add_epi16(a, b),
        _mm256_set1_epi16(Q),
    ))
}

#[target_feature(enable = "avx2")]
fn sub(a: V, b: V) -> V {
    positive(_mm256_sub_epi16(a, b))
}

#[target_feature(enable = "avx2")]
fn mont_mul(a: V, b: V) -> V {
    // t = (a*b)/q mod R. The low halves of a*b and t*q cancel exactly.
    let lo = _mm256_mullo_epi16(a, b);
    let t = _mm256_mullo_epi16(lo, _mm256_set1_epi16(-3327)); // q^-1 mod R
    let hi = _mm256_mulhi_epi16(a, b);
    positive(_mm256_sub_epi16(
        hi,
        _mm256_mulhi_epi16(t, _mm256_set1_epi16(Q)),
    ))
}

pub(super) fn add_assign(a: &mut Poly, b: &Poly) {
    for (dst, rhs) in a
        .as_chunks_mut::<16>()
        .0
        .iter_mut()
        .zip(b.as_chunks::<16>().0)
    {
        // All public entry points in this module are gated on AVX2.
        *dst = words(unsafe { add(load(dst), load(rhs)) });
    }
}

pub(super) fn sub_assign(a: &mut Poly, b: &Poly) {
    for (dst, rhs) in a
        .as_chunks_mut::<16>()
        .0
        .iter_mut()
        .zip(b.as_chunks::<16>().0)
    {
        *dst = words(unsafe { sub(load(dst), load(rhs)) });
    }
}

#[target_feature(enable = "avx2")]
fn butterfly<const INVERSE: bool>(lo: V, hi: V, root: V) -> (V, V) {
    if INVERSE {
        (add(lo, hi), mont_mul(sub(hi, lo), root))
    } else {
        let hi = mont_mul(hi, root);
        (add(lo, hi), sub(lo, hi))
    }
}

#[target_feature(enable = "avx2")]
fn stage<const HALF: usize, const INVERSE: bool>(p: &mut Poly) {
    let root = |group: usize| {
        let index = if INVERSE {
            N / HALF - 1 - group
        } else {
            N / (2 * HALF) + group
        };
        ROOTS[index]
    };
    if HALF >= 16 {
        for (group, block) in p.chunks_exact_mut(2 * HALF).enumerate() {
            let (lo, hi) = block.split_at_mut(HALF);
            let zeta = _mm256_set1_epi16(root(group));
            for (l, h) in lo
                .as_chunks_mut::<16>()
                .0
                .iter_mut()
                .zip(hi.as_chunks_mut::<16>().0)
            {
                let (sum, diff) = butterfly::<INVERSE>(load(l), load(h), zeta);
                *l = words(sum);
                *h = words(diff);
            }
        }
    } else {
        let high = load(&array::from_fn(|i| if i & HALF == 0 { 0 } else { -1 }));
        for (block, dst) in p.as_chunks_mut::<16>().0.iter_mut().enumerate() {
            let v = load(dst);
            let partner = match HALF {
                8 => _mm256_permute2x128_si256::<0x01>(v, v),
                4 => _mm256_shuffle_epi32::<0x4e>(v),
                2 => _mm256_shuffle_epi32::<0xb1>(v),
                _ => unreachable!(),
            };
            let lo = _mm256_blendv_epi8(v, partner, high);
            let hi = _mm256_blendv_epi8(partner, v, high);
            let zeta = load(&array::from_fn(|i| root((16 * block + i) / (2 * HALF))));
            let (sum, diff) = butterfly::<INVERSE>(lo, hi, zeta);
            *dst = words(_mm256_blendv_epi8(sum, diff, high));
        }
    }
}

pub(super) fn ntt(p: &mut Poly) {
    unsafe {
        stage::<128, false>(p);
        stage::<64, false>(p);
        stage::<32, false>(p);
        stage::<16, false>(p);
        stage::<8, false>(p);
        stage::<4, false>(p);
        stage::<2, false>(p);
    }
}

pub(super) fn inverse_ntt(p: &mut Poly) {
    unsafe {
        stage::<2, true>(p);
        stage::<4, true>(p);
        stage::<8, true>(p);
        stage::<16, true>(p);
        stage::<32, true>(p);
        stage::<64, true>(p);
        stage::<128, true>(p);
        let scale = _mm256_set1_epi16(mont(NaiveKem::SCALE));
        for dst in p.as_chunks_mut::<16>().0 {
            *dst = words(mont_mul(load(dst), scale));
        }
    }
}

#[target_feature(enable = "avx2")]
fn swap_pairs(v: V) -> V {
    _mm256_or_si256(_mm256_slli_epi32::<16>(v), _mm256_srli_epi32::<16>(v))
}

pub(super) fn mul_acc(sum: &mut Poly, a: &Poly, b: &Poly) {
    let a = a.as_chunks::<16>().0;
    let b = b.as_chunks::<16>().0;
    let gammas = GAMMAS.as_chunks::<16>().0;
    unsafe {
        let r_squared = _mm256_set1_epi16(mont(65536));
        for (i, dst) in sum.as_chunks_mut::<16>().0.iter_mut().enumerate() {
            let am = mont_mul(load(&a[i]), r_squared);
            let b = load(&b[i]);
            let direct = mont_mul(am, b);
            let cross = mont_mul(am, swap_pairs(b));
            let even = add(direct, mont_mul(swap_pairs(direct), load(&gammas[i])));
            let odd = add(cross, swap_pairs(cross));
            *dst = words(add(load(dst), _mm256_blend_epi16::<0xaa>(even, odd)));
        }
    }
}
