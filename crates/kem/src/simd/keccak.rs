//! Eight independent Keccak-f[1600] states, one per 64-bit SIMD lane.

use core::{arch::x86_64::*, array, mem};

use bytes::{Bytes, BytesMut};

const RC: [u64; 24] = [
    0x0000000000000001,
    0x0000000000008082,
    0x800000000000808a,
    0x8000000080008000,
    0x000000000000808b,
    0x0000000080000001,
    0x8000000080008081,
    0x8000000000008009,
    0x000000000000008a,
    0x0000000000000088,
    0x0000000080008009,
    0x000000008000000a,
    0x000000008000808b,
    0x800000000000008b,
    0x8000000000008089,
    0x8000000000008003,
    0x8000000000008002,
    0x8000000000000080,
    0x000000000000800a,
    0x800000008000000a,
    0x8000000080008081,
    0x8000000000008080,
    0x0000000080000001,
    0x8000000080008008,
];
const ROT: [i64; 25] = [
    0, 1, 62, 28, 27, 36, 44, 6, 55, 20, 3, 10, 43, 25, 39, 41, 45, 15, 21, 8, 18, 2, 61, 56, 14,
];
pub(super) const SHA3: u8 = 0x06;
pub(super) const SHAKE: u8 = 0x1f;

#[target_feature(enable = "avx512f")]
fn permute(a: &mut [__m512i; 25]) {
    for rc in RC {
        let c: [_; 5] = array::from_fn(|x| {
            let p = _mm512_ternarylogic_epi64::<0x96>(a[x], a[x + 5], a[x + 10]);
            _mm512_ternarylogic_epi64::<0x96>(p, a[x + 15], a[x + 20])
        });
        let mut b = [_mm512_setzero_si512(); 25];
        for x in 0..5 {
            let d = _mm512_xor_si512(c[(x + 4) % 5], _mm512_rol_epi64::<1>(c[(x + 1) % 5]));
            for y in 0..5 {
                let i = x + 5 * y;
                let v = _mm512_xor_si512(a[i], d);
                b[y + 5 * ((2 * x + 3 * y) % 5)] = _mm512_rolv_epi64(v, _mm512_set1_epi64(ROT[i]));
            }
        }
        for (dst, src) in a.chunks_exact_mut(5).zip(b.chunks_exact(5)) {
            for x in 0..5 {
                // chi: a ^ ((!b) & c).
                dst[x] =
                    _mm512_ternarylogic_epi64::<0xd2>(src[x], src[(x + 1) % 5], src[(x + 2) % 5]);
            }
        }
        a[0] = _mm512_xor_si512(a[0], _mm512_set1_epi64(rc as i64));
    }
}

pub(super) struct Sponge<const RATE: usize> {
    state: [__m512i; 25],
    first_block: bool,
}

impl<const RATE: usize> Sponge<RATE> {
    pub(super) fn absorb(inputs: &[&[u8]], suffix: u8) -> Self {
        assert!(inputs.len() <= 8);
        let longest = inputs.iter().map(|m| m.len()).max().unwrap_or(0);
        // The module requires AVX-512F. Register transmutations preserve the
        // eight native little-endian u64 words and require no pointer alignment.
        let mut state = [unsafe { _mm512_setzero_si512() }; 25];
        let used = ((1u16 << inputs.len()) - 1) as u8;
        for block in 0..=longest / RATE {
            let start = block * RATE;
            let mut data = [[0u8; RATE]; 8];
            let mut active = 0;
            for (lane, input) in inputs.iter().enumerate() {
                if let Some(tail) = input.get(start..) {
                    active |= 1 << lane;
                    let n = tail.len().min(RATE);
                    data[lane][..n].copy_from_slice(&tail[..n]);
                    if n < RATE {
                        data[lane][n] ^= suffix;
                        data[lane][RATE - 1] ^= 0x80;
                    }
                }
            }
            // Shorter messages keep the state after their own final padded block.
            let saved = if active != used { Some(state) } else { None };
            for (i, word) in state[..RATE / 8].iter_mut().enumerate() {
                let lanes: [u64; 8] = array::from_fn(|lane| {
                    u64::from_le_bytes(data[lane][i * 8..i * 8 + 8].try_into().unwrap())
                });
                unsafe {
                    *word = _mm512_xor_si512(*word, mem::transmute::<[u64; 8], __m512i>(lanes));
                }
            }
            unsafe { permute(&mut state) };
            if let Some(saved) = saved {
                for (word, old) in state.iter_mut().zip(saved) {
                    *word = unsafe { _mm512_mask_mov_epi64(old, active, *word) };
                }
            }
        }
        Self {
            state,
            first_block: true,
        }
    }

    pub(super) fn next_block(&mut self) -> [[u8; RATE]; 8] {
        if !self.first_block {
            unsafe { permute(&mut self.state) };
        }
        self.first_block = false;
        let mut blocks = [[0; RATE]; 8];
        for (i, &word) in self.state[..RATE / 8].iter().enumerate() {
            let lanes: [u64; 8] = unsafe { mem::transmute(word) };
            for (dst, lane) in blocks.iter_mut().zip(lanes) {
                dst[i * 8..i * 8 + 8].copy_from_slice(&lane.to_le_bytes());
            }
        }
        blocks
    }
}

pub(super) fn hash<const RATE: usize>(
    input: &[Bytes],
    out: &mut [BytesMut],
    suffix: u8,
    len: usize,
) -> Result<(), ()> {
    if input.len() != out.len() {
        return Err(());
    }
    for (messages, buffers) in input.chunks(8).zip(out.chunks_mut(8)) {
        let views: [&[u8]; 8] = array::from_fn(|i| messages.get(i).map_or(&[][..], |m| &m[..]));
        let mut sponge = Sponge::<RATE>::absorb(&views[..messages.len()], suffix);
        for buf in &mut *buffers {
            buf.resize(len, 0);
        }
        for start in (0..len).step_by(RATE) {
            let n = (len - start).min(RATE);
            for (buf, block) in buffers.iter_mut().zip(sponge.next_block()) {
                buf[start..start + n].copy_from_slice(&block[..n]);
            }
        }
    }
    Ok(())
}
