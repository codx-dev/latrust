use alloc::{vec, vec::Vec};
use core::array;

use bytes::{Bytes, BytesMut};

use crate::{
    Kem,
    naive::NaiveKem,
    rng::WyRand,
    simd::{
        SimdKem,
        consts::{CT_BYTES, N, Q},
        kernel,
    },
};

fn frozen(bufs: &[BytesMut]) -> Vec<Bytes> {
    bufs.iter().cloned().map(BytesMut::freeze).collect()
}

#[test]
fn polynomial_kernels_match_scalar() {
    let reference = NaiveKem::default();
    let mut rng = WyRand::new(0xfeed);
    for case in 0..12 {
        let mut input = || -> kernel::Poly {
            array::from_fn(|i| match case {
                0 => 0,
                1 => Q - 1,
                2 => [0, 1, Q / 2, Q / 2 + 1, Q - 1][i % 5],
                _ => (rng.next_u64() % Q as u64) as i16,
            })
        };
        let a = input();
        let b = input();
        let scalar = |p: kernel::Poly| p.map(i32::from);
        let canonical = |p: [i32; N]| p.map(|x| x.rem_euclid(Q as i32) as i16);
        let mut expected = [0; N];
        let mut got = a;
        kernel::add_assign(&mut got, &b);
        reference.add_poly(&scalar(a), &scalar(b), &mut expected);
        assert_eq!(got, canonical(expected));
        kernel::sub_assign(&mut got, &b);
        assert_eq!(got, a);

        kernel::ntt(&mut got);
        reference.ntt(&scalar(a), &mut expected);
        assert_eq!(got, canonical(expected));
        kernel::inverse_ntt(&mut got);
        assert_eq!(got, a);
        got = b;
        kernel::inverse_ntt(&mut got);
        reference.inverse_ntt(&scalar(b), &mut expected);
        assert_eq!(got, canonical(expected));

        reference.mul_ntt(&scalar(a), &scalar(b), &mut expected);
        let mut sum = [0; N];
        kernel::mul_acc(&mut sum, &a, &b);
        assert_eq!(sum, canonical(expected));
        kernel::mul_acc(&mut sum, &a, &b);
        assert_eq!(sum, canonical(expected.map(|x| 2 * x)));
    }
}

#[test]
fn hashes_match_across_rates_and_partial_batches() {
    let mut simd = SimdKem::default();
    let mut reference = NaiveKem::default();
    for (algorithm, rate) in [(0, 136), (1, 72), (2, 168), (3, 136)] {
        let lengths = [
            0,
            rate - 1,
            rate,
            rate + 1,
            1,
            2 * rate,
            2 * rate - 1,
            3 * rate + 3,
        ];
        let inputs: Vec<Bytes> = (0..15)
            .map(|i| {
                (0..lengths[i % 8])
                    .map(|j| (i + j) as u8)
                    .collect::<Vec<_>>()
                    .into()
            })
            .collect();
        for n in [0, 1, 7, 8, 9, 15] {
            let mut got = vec![BytesMut::zeroed(300); n];
            let mut expected = got.clone();
            for len in [0, 1, rate, rate + 1, 3 * rate + 5] {
                let input = &inputs[..n];
                match algorithm {
                    0 => {
                        simd.sha3_256(input, &mut got).unwrap();
                        reference.sha3_256(input, &mut expected).unwrap();
                    }
                    1 => {
                        simd.sha3_512(input, &mut got).unwrap();
                        reference.sha3_512(input, &mut expected).unwrap();
                    }
                    2 => {
                        simd.shake128(input, &mut got, len).unwrap();
                        reference.shake128(input, &mut expected, len).unwrap();
                    }
                    _ => {
                        simd.shake256(input, &mut got, len).unwrap();
                        reference.shake256(input, &mut expected, len).unwrap();
                    }
                }
                assert_eq!(
                    got, expected,
                    "algorithm {algorithm}, batch {n}, output {len}"
                );
            }
        }
    }
}

#[test]
fn seeded_backends_interoperate() {
    let mut simd = SimdKem::seeded(0xbeef);
    let mut reference = NaiveKem::seeded(0xbeef);
    for n in [0, 1, 7, 8, 9, 15] {
        let buffers = || vec![BytesMut::zeroed(17); n];
        let (mut ek, mut dk, mut ek_ref, mut dk_ref) = (buffers(), buffers(), buffers(), buffers());
        simd.keygen(&mut ek, &mut dk).unwrap();
        reference.keygen(&mut ek_ref, &mut dk_ref).unwrap();
        assert_eq!(ek, ek_ref);
        assert_eq!(dk, dk_ref);

        let (mut secret, mut ct, mut secret_ref, mut ct_ref) =
            (buffers(), buffers(), buffers(), buffers());
        simd.encaps(&frozen(&ek_ref), &mut secret, &mut ct).unwrap();
        reference
            .encaps(&frozen(&ek), &mut secret_ref, &mut ct_ref)
            .unwrap();
        assert_eq!(secret, secret_ref);
        assert_eq!(ct, ct_ref);

        let mut got = buffers();
        simd.decaps(&frozen(&dk_ref), &frozen(&ct_ref), &mut got)
            .unwrap();
        assert_eq!(got, secret_ref);
        reference
            .decaps(&frozen(&dk), &frozen(&ct), &mut got)
            .unwrap();
        assert_eq!(got, secret);

        // Interleave valid and modified ciphertexts, including the last byte.
        for buf in ct.iter_mut().step_by(2) {
            buf[CT_BYTES - 1] ^= 1;
        }
        simd.decaps(&frozen(&dk), &frozen(&ct), &mut got).unwrap();
        reference
            .decaps(&frozen(&dk), &frozen(&ct), &mut secret_ref)
            .unwrap();
        assert_eq!(got, secret_ref);
        for i in (0..n).step_by(2) {
            assert_ne!(got[i], secret[i]);
        }
    }
}

#[test]
fn seeded_transcript_matches_openssl() {
    // OpenSSL ML-KEM-768 with seed=d||z and ikme=m, the first three 32-byte
    // draws from WyRand(0xbeef). Fingerprint covers ek || dk || secret || ct.
    let mut kem = SimdKem::seeded(0xbeef);
    let (mut ek, mut dk) = ([BytesMut::new()], [BytesMut::new()]);
    let (mut secret, mut ct) = ([BytesMut::new()], [BytesMut::new()]);
    kem.keygen(&mut ek, &mut dk).unwrap();
    kem.encaps(&frozen(&ek), &mut secret, &mut ct).unwrap();
    let transcript = [&ek[0][..], &dk[0], &secret[0], &ct[0]].concat();
    let mut fingerprint = [BytesMut::new()];
    kem.sha3_256(&[Bytes::from(transcript)], &mut fingerprint)
        .unwrap();
    assert_eq!(
        &fingerprint[0][..],
        &[
            0xa2, 0x51, 0xe6, 0x45, 0xa9, 0x6f, 0xce, 0xd1, 0xdb, 0xc6, 0xcb, 0xd5, 0xa1, 0x6d,
            0xa1, 0x75, 0xa0, 0x0f, 0x29, 0x8f, 0xc8, 0x6a, 0x5a, 0xfa, 0xaf, 0x7d, 0x4d, 0x25,
            0x16, 0xff, 0x45, 0xdb,
        ]
    );
}

#[test]
fn malformed_batches_preserve_outputs_and_rng() {
    let mut kem = SimdKem::seeded(123);
    let mut fresh = kem;
    let mut ek = [BytesMut::new()];
    let mut dk = [BytesMut::new()];
    let mut shared = [BytesMut::from(&b"existing output"[..])];
    let original = shared.clone();
    let mut ct = shared.clone();
    fresh.keygen(&mut ek, &mut dk).unwrap();
    assert_eq!(kem.keygen(&mut shared, &mut []), Err(()));
    assert_eq!(kem.sha3_256(&[], &mut shared), Err(()));
    assert_eq!(kem.shake256(&[], &mut shared, 0), Err(()));
    assert_eq!(kem.encaps(&[], &mut shared, &mut ct), Err(()));
    assert_eq!(kem.decaps(&[], &[], &mut shared), Err(()));
    assert_eq!(kem.encaps(&[Bytes::new()], &mut shared, &mut ct), Err(()));

    let mut invalid = ek[0].clone();
    invalid[0] = 0xff;
    invalid[1] |= 0x0f;
    let bad_eks = [ek[0].clone().freeze(), invalid.freeze()];
    let mut outs = [shared[0].clone(), shared[0].clone()];
    let mut cts = outs.clone();
    let saved = outs.clone();
    assert_eq!(kem.encaps(&bad_eks, &mut outs, &mut cts), Err(()));
    assert_eq!(outs, saved);
    assert_eq!(cts, saved);

    let valid_dk = dk[0].clone().freeze();
    let mut bad_hash = dk[0].clone();
    bad_hash[SimdKem::DK_BYTES - 64] ^= 1;
    let full_ct = BytesMut::zeroed(CT_BYTES).freeze();
    let full_cts = [full_ct.clone(), full_ct.clone()];
    for invalid in [valid_dk.slice(1..), bad_hash.freeze()] {
        assert_eq!(
            kem.decaps(&[valid_dk.clone(), invalid], &full_cts, &mut outs),
            Err(())
        );
        assert_eq!(outs, saved);
    }
    let dks = [valid_dk.clone(), valid_dk];
    assert_eq!(
        kem.decaps(&dks, &[full_ct.clone(), full_ct.slice(1..)], &mut outs),
        Err(())
    );
    assert_eq!(outs, saved);
    assert_eq!(shared, original);
    assert_eq!(ct, original);
    kem.keygen(&mut shared, &mut ct).unwrap();
    assert_eq!(shared, ek);
    assert_eq!(ct, dk);
}
