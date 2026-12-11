use alloc::{vec, vec::Vec};

use bytes::{Bytes, BytesMut};

use super::*;
use crate::naive::NaiveKem;

fn freeze(items: Vec<BytesMut>) -> Vec<Bytes> {
    items.into_iter().map(BytesMut::freeze).collect()
}

#[test]
fn round_trip_and_cross_decapsulation() {
    let mut gpu = CudaKem::new(0).unwrap();
    let mut cpu = NaiveKem::seeded(42);
    let n = 3;
    let mut ek = gpu.batch(n);
    let mut dk = gpu.batch(n);
    let mut ct = gpu.batch(n);
    let mut secret = gpu.batch(n);
    let mut recovered = gpu.batch(n);

    gpu.keygen(&mut ek, &mut dk).unwrap();
    gpu.encaps(&ek, &mut secret, &mut ct).unwrap();
    gpu.decaps(&dk, &ct, &mut recovered).unwrap();
    let secrets = gpu.download(&secret).unwrap();
    assert_eq!(secrets, gpu.download(&recovered).unwrap());

    let public_keys = gpu.download(&ek).unwrap();
    assert_ne!(public_keys[0], public_keys[1]);
    let keys = gpu.download(&dk).unwrap();
    let mut ciphertexts = gpu.download(&ct).unwrap();
    let mut expected = vec![BytesMut::new(); n];
    cpu.decaps(&keys, &ciphertexts, &mut expected).unwrap();
    assert_eq!(freeze(expected), secrets);

    // A changed, correctly sized ciphertext returns the same fallback secret on both backends.
    let mut changed = ciphertexts[1].to_vec();
    changed[123] ^= 1;
    ciphertexts[1] = changed.into();
    let damaged_ct = gpu.upload(&ciphertexts).unwrap();
    gpu.decaps(&dk, &damaged_ct, &mut recovered).unwrap();
    let mut expected = vec![BytesMut::new(); n];
    cpu.decaps(&keys, &ciphertexts, &mut expected).unwrap();
    assert_ne!(expected[1].as_ref(), secrets[1].as_ref());
    assert_eq!(freeze(expected), gpu.download(&recovered).unwrap());

    let mut expected = vec![BytesMut::new(); n];
    let mut cpu_ct = vec![BytesMut::new(); n];
    cpu.encaps(&public_keys, &mut expected, &mut cpu_ct).unwrap();
    let imported_ct = gpu.upload(&freeze(cpu_ct)).unwrap();
    gpu.decaps(&dk, &imported_ct, &mut recovered).unwrap();
    assert_eq!(freeze(expected), gpu.download(&recovered).unwrap());

    let mut cpu_ek = vec![BytesMut::new(); n];
    let mut cpu_dk = vec![BytesMut::new(); n];
    cpu.keygen(&mut cpu_ek, &mut cpu_dk).unwrap();
    let imported_ek = gpu.upload(&freeze(cpu_ek)).unwrap();
    gpu.encaps(&imported_ek, &mut secret, &mut ct).unwrap();
    let mut expected = vec![BytesMut::new(); n];
    cpu.decaps(&freeze(cpu_dk), &gpu.download(&ct).unwrap(), &mut expected)
        .unwrap();
    assert_eq!(freeze(expected), gpu.download(&secret).unwrap());
}

#[test]
fn validates_inputs_before_writing_outputs() {
    let mut gpu = CudaKem::new(0).unwrap();
    let mut ek = gpu.batch(2);
    let mut dk = gpu.batch(2);
    let mut ct = gpu.batch(2);
    let mut shared = gpu.batch(2);
    gpu.keygen(&mut ek, &mut dk).unwrap();
    gpu.encaps(&ek, &mut shared, &mut ct).unwrap();
    let original = gpu.download(&shared).unwrap();
    let original_ct = gpu.download(&ct).unwrap();

    let mut keys = gpu.download(&ek).unwrap();
    let mut key = keys[1].to_vec();
    key[0] = 0xff;
    key[1] |= 0x0f;
    keys[1] = key.into();
    let invalid = gpu.upload(&keys).unwrap();
    assert_eq!(
        gpu.encaps(&invalid, &mut shared, &mut ct),
        Err(CudaError::InvalidKey)
    );
    let short = gpu.batch(2);
    assert_eq!(
        gpu.encaps(&short, &mut shared, &mut ct),
        Err(CudaError::ItemLength)
    );

    let mut keys = gpu.download(&dk).unwrap();
    let mut key = keys[1].to_vec();
    key[CudaKem::DK_BYTES - 64] ^= 1;
    keys[1] = key.into();
    let invalid = gpu.upload(&keys).unwrap();
    assert_eq!(
        gpu.decaps(&invalid, &ct, &mut shared),
        Err(CudaError::InvalidKey)
    );
    assert_eq!(
        gpu.decaps(&dk, &short, &mut shared),
        Err(CudaError::ItemLength)
    );
    assert_eq!(
        gpu.decaps(&short, &ct, &mut shared),
        Err(CudaError::ItemLength)
    );
    assert_eq!(
        gpu.decaps(&dk, &gpu.batch(1), &mut shared),
        Err(CudaError::BatchLength)
    );
    assert_eq!(gpu.download(&shared).unwrap(), original);
    assert_eq!(gpu.download(&ct).unwrap(), original_ct);

    let mut empty = gpu.batch(0);
    let mut empty_dk = gpu.batch(0);
    let mut empty_ct = gpu.batch(0);
    let mut empty_shared = gpu.batch(0);
    gpu.keygen(&mut empty, &mut empty_dk).unwrap();
    gpu.encaps(&empty, &mut empty_shared, &mut empty_ct).unwrap();
    gpu.decaps(&empty_dk, &empty_ct, &mut empty_shared).unwrap();
    assert!(gpu.download(&empty_shared).unwrap().is_empty());
}

#[test]
fn hashes_mixed_lengths_and_reuses_output() {
    let mut gpu = CudaKem::new(0).unwrap();
    let mut cpu = NaiveKem::default();
    let messages: Vec<_> = (0..135)
        .map(|i| Bytes::from(vec![i as u8; i * 3]))
        .collect();
    let input = gpu.upload(&messages).unwrap();
    assert_eq!(gpu.download(&input).unwrap(), messages);
    let mut out = gpu.batch(input.len());
    let mut expected = vec![BytesMut::new(); input.len()];

    for len in [211, 169, 1, 0] {
        gpu.shake128(&input, &mut out, len).unwrap();
        cpu.shake128(&messages, &mut expected, len).unwrap();
        assert_eq!(gpu.download(&out).unwrap(), freeze(expected.clone()));
    }
    gpu.shake256(&input, &mut out, 287).unwrap();
    cpu.shake256(&messages, &mut expected, 287).unwrap();
    assert_eq!(gpu.download(&out).unwrap(), freeze(expected.clone()));

    let mut chained = gpu.batch(input.len());
    gpu.sha3_256(&out, &mut chained).unwrap();
    let uniform = freeze(expected.clone());
    cpu.sha3_256(&uniform, &mut expected).unwrap();
    assert_eq!(gpu.download(&chained).unwrap(), freeze(expected.clone()));

    let allocation = out.data.ptr;
    gpu.sha3_512(&input, &mut out).unwrap();
    cpu.sha3_512(&messages, &mut expected).unwrap();
    assert_eq!(gpu.download(&out).unwrap(), freeze(expected));
    assert_eq!(out.data.ptr, allocation);

    let empty_items = gpu.batch(2);
    let mut result = gpu.batch(2);
    gpu.sha3_256(&empty_items, &mut result).unwrap();
    let mut expected = vec![BytesMut::new(); 2];
    cpu.sha3_256(&[Bytes::new(), Bytes::new()], &mut expected).unwrap();
    assert_eq!(gpu.download(&result).unwrap(), freeze(expected));
    assert_eq!(
        gpu.sha3_256(&input, &mut result),
        Err(CudaError::BatchLength)
    );
}
