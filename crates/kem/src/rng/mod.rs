pub trait Rng {
    fn fill(&mut self, out: &mut [u8]);
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct WyRand {
    state: u64,
}

impl WyRand {
    pub const WYP0: u64 = 0xa076_1d64_78bd_642f;
    pub const WYP1: u64 = 0xe703_7ed1_a0b4_28db;

    pub const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    #[inline]
    pub const fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(Self::WYP0);

        let u = (self.state ^ Self::WYP1) as u128;
        let t = (self.state as u128).wrapping_mul(u);

        (t as u64) ^ ((t >> 64) as u64)
    }
}

impl Rng for WyRand {
    fn fill(&mut self, out: &mut [u8]) {
        for c in out.chunks_mut(8) {
            let z = self.next_u64().to_le_bytes();
            let n = c.len().min(8);

            c.copy_from_slice(&z[..n]);
        }
    }
}
