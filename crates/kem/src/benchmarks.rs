extern crate std;

use alloc::{vec, vec::Vec};
use core::hint::black_box;
use std::time::{Duration, Instant};

use bytes::{Bytes, BytesMut};

use crate::{
    Kem,
    naive::NaiveKem,
    rng::{Rng, WyRand},
};

fn time(name: &str, op: &str, n: usize, mut run: impl FnMut()) {
    report_time(name, op, n, || {
        let start = Instant::now();
        run();
        start.elapsed()
    });
}

fn report_time(name: &str, op: &str, n: usize, mut sample: impl FnMut() -> Duration) {
    sample();
    let mut elapsed = Duration::ZERO;
    let mut batches = 0;
    while elapsed < Duration::from_millis(500) {
        elapsed += sample();
        batches += 1;
    }
    let secs = elapsed.as_secs_f64();
    std::println!(
        "{name:14} {op:6} batch={n}: {:.2} us/batch, {:.2} us/item, {:.0} items/s",
        1e6 * secs / batches as f64,
        1e6 * secs / (batches * n) as f64,
        (batches * n) as f64 / secs
    );
}

fn freeze(items: Vec<BytesMut>) -> Vec<Bytes> {
    items.into_iter().map(BytesMut::freeze).collect()
}

fn measure_cpu(
    mut kem: impl Kem<ReadBatch = [Bytes], WriteBatch = [BytesMut]>,
    name: &str,
    n: usize,
) {
    let mut ek = vec![BytesMut::new(); n];
    let mut dk = ek.clone();
    let mut secret = ek.clone();
    let mut ct = ek.clone();
    time(name, "keygen", n, || {
        kem.keygen(&mut ek, &mut dk).unwrap();
        black_box((&ek, &dk));
    });
    let (ek, dk) = (freeze(ek), freeze(dk));
    time(name, "encaps", n, || {
        kem.encaps(&ek, &mut secret, &mut ct).unwrap();
        black_box((&secret, &ct));
    });
    let ct = freeze(ct);
    time(name, "decaps", n, || {
        kem.decaps(&dk, &ct, &mut secret).unwrap();
        black_box(&secret);
    });
}

struct Coins {
    keygen: [u8; 64],
    encaps: [u8; 32],
}

fn time_items<T>(name: &str, op: &str, n: usize, mut run: impl FnMut(usize) -> T) -> Vec<T> {
    let mut results = Vec::with_capacity(n);
    report_time(name, op, n, || {
        // Dropping the previous batch can zeroize private keys.
        results.clear();
        let start = Instant::now();
        results.extend((0..n).map(&mut run));
        black_box(results.as_slice());
        start.elapsed()
    });
    results
}

fn measure_external<K, C, S: PartialEq>(
    name: &str,
    coins: &[Coins],
    keygen: impl Fn([u8; 64]) -> K,
    encaps: impl Fn(&K, [u8; 32]) -> (C, S),
    decaps: impl Fn(&K, &C) -> S,
) {
    let n = coins.len();
    let keys = time_items(name, "keygen", n, |i| keygen(black_box(coins[i].keygen)));
    let encapsulated = time_items(name, "encaps", n, |i| {
        encaps(black_box(&keys[i]), black_box(coins[i].encaps))
    });
    let recovered = time_items(name, "decaps", n, |i| {
        decaps(black_box(&keys[i]), black_box(&encapsulated[i].0))
    });
    for ((_, expected), actual) in encapsulated.iter().zip(&recovered) {
        assert!(expected == actual, "{name} shared secrets differ");
    }
}

#[cfg(feature = "cuda")]
fn measure_cuda(kem: &mut crate::cuda::CudaKem, n: usize) {
    let mut ek = kem.batch(n);
    let mut dk = kem.batch(n);
    let mut secret = kem.batch(n);
    let mut ct = kem.batch(n);
    let mut recovered = kem.batch(n);
    time("cuda", "keygen", n, || {
        kem.keygen(&mut ek, &mut dk).unwrap();
    });
    time("cuda", "encaps", n, || {
        kem.encaps(&ek, &mut secret, &mut ct).unwrap();
    });
    time("cuda", "decaps", n, || {
        kem.decaps(&dk, &ct, &mut recovered).unwrap();
    });
    assert!(
        kem.download(&secret).unwrap() == kem.download(&recovered).unwrap(),
        "CUDA shared secrets differ for batch size {n}"
    );
}

#[test]
#[ignore = "release timing on the target hardware"]
fn benchmark() {
    use libcrux_ml_kem::mlkem768;
    use ml_kem::{Decapsulate, DecapsulationKey768};

    #[cfg(feature = "cuda")]
    let mut cuda = crate::cuda::CudaKem::new(0).unwrap();

    for n in [1, 8] {
        measure_cpu(NaiveKem::seeded(42), "naive", n);
        #[cfg(all(
            target_arch = "x86_64",
            target_feature = "avx2",
            target_feature = "avx512f"
        ))]
        measure_cpu(crate::simd::SimdKem::seeded(42), "simd", n);
        let mut rng = WyRand::new(42);
        let coins: Vec<_> = (0..n)
            .map(|_| {
                let mut keygen = [0; 64];
                let mut encaps = [0; 32];
                rng.fill(&mut keygen);
                rng.fill(&mut encaps);
                Coins { keygen, encaps }
            })
            .collect();
        measure_external(
            "ml-kem",
            &coins,
            |seed| DecapsulationKey768::from_seed(seed.into()),
            |dk, m| dk.encapsulation_key().encapsulate_deterministic(&m.into()),
            |dk, ct| dk.decapsulate(ct),
        );
        measure_external(
            "libcrux-ml-kem",
            &coins,
            mlkem768::generate_key_pair,
            |keys, m| mlkem768::encapsulate(keys.public_key(), m),
            |keys, ct| mlkem768::decapsulate(keys.private_key(), ct),
        );
        #[cfg(feature = "cuda")]
        measure_cuda(&mut cuda, n);
    }
}
