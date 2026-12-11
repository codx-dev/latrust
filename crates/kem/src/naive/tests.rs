use alloc::{vec, vec::Vec};

use bytes::BytesMut;
use proptest::prelude::*;

use crate::{Kem as _, naive::NaiveKem};

#[test]
fn kem_scale_is_n26_for_default_q() {
    assert_eq!(NaiveKem::SCALE, -26);
}

#[test]
fn kem_gen_encaps_decaps_works() {
    kem_gen_encaps_decaps(15, 0xbeef);
}

proptest! {
    #[test]
    #[ignore]
    fn kem_gen_encaps_decaps_prop(len: u8, seed: u64) {
        kem_gen_encaps_decaps(len as usize, seed);
    }
}

fn kem_gen_encaps_decaps(len: usize, seed: u64) {
    let mut encaps = vec![BytesMut::new(); len];
    let mut decaps = vec![BytesMut::new(); len];
    let mut shared = vec![BytesMut::new(); len];
    let mut cipher = vec![BytesMut::new(); len];

    let mut kem = NaiveKem::seeded(seed);

    kem.keygen(&mut encaps, &mut decaps).unwrap();

    for key in &decaps {
        assert_eq!(key.len(), NaiveKem::DK_BYTES);
    }

    let encaps: Vec<_> = encaps.iter().cloned().map(|k| k.freeze()).collect();
    let decaps: Vec<_> = decaps.iter().cloned().map(|k| k.freeze()).collect();

    kem.encaps(&encaps, &mut shared, &mut cipher).unwrap();

    let cipher: Vec<_> = cipher.iter().cloned().map(|k| k.freeze()).collect();
    let mut recovered = vec![BytesMut::new(); len];

    kem.decaps(&decaps, &cipher, &mut recovered).unwrap();

    assert_eq!(recovered, shared);
}
