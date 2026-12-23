//! The weight store: content-addressed, hash-verified, resident once, freed with its last holder.

#![expect(
    clippy::unwrap_used,
    reason = "helper functions outside #[test] fns: a failed setup must fail the test"
)]

use std::sync::Arc;

use gpu_runtime::fake::FakeDevice;
use gpu_runtime::weights::HostTensor;
use gpu_runtime::{ModelId, Sha256Digest, VramError, WeightError, WeightFile};

#[expect(dead_code, reason = "each test binary uses part of the fixtures")]
mod common;
use common::{MIB, stack, tensor, write_file};

fn load(
    s: &common::Stack,
    owner: &str,
    path: &std::path::Path,
    name: &str,
    declared: Sha256Digest,
) -> Result<Arc<gpu_runtime::ResidentTensor<FakeDevice>>, WeightError> {
    let file = WeightFile::open(path).unwrap();
    let tensors = file.tensors().unwrap();
    let view = tensors.tensor(name).unwrap();
    s.store.load(&ModelId::new(owner), name, &view, declared)
}

#[test]
fn a_tensor_two_models_carry_is_resident_once_and_freed_with_the_last_holder() {
    let s = stack(10 * MIB);
    let dir = tempfile::tempdir().unwrap();
    let shared = tensor("backbone", 1000, 7);
    // Two files, two models: the same bytes under the same name, plus a tensor of their own.
    let (a, da) = write_file(
        dir.path(),
        "a.safetensors",
        &[shared.clone(), tensor("head_a", 100, 1)],
    );
    let (b, db) = write_file(
        dir.path(),
        "b.safetensors",
        &[shared, tensor("head_b", 200, 2)],
    );

    let one = load(&s, "model-a", &a, "backbone", da[0].1).unwrap();
    let two = load(&s, "model-b", &b, "backbone", db[0].1).unwrap();
    assert!(Arc::ptr_eq(&one, &two), "the same content is one copy");
    assert_eq!(Arc::strong_count(&one), 2);
    assert_eq!(s.dev.live_bytes(), 1000, "one copy on the card");
    assert_eq!(s.gov.snapshot().leased_weights_bytes, 1000, "and one lease");

    let head = load(&s, "model-a", &a, "head_a", da[1].1).unwrap();
    assert_eq!(
        (s.store.resident_tensors(), s.store.resident_bytes()),
        (2, 1100)
    );

    drop(one);
    assert_eq!(s.dev.live_bytes(), 1100, "one holder left: still resident");
    drop(two);
    assert_eq!(s.dev.live_bytes(), 100, "the last holder is gone: freed");
    assert_eq!(s.gov.snapshot().leased_weights_bytes, 100);
    assert_eq!(s.store.resident_tensors(), 1);
    drop(head);
    assert_eq!(
        (s.dev.live_bytes(), s.gov.snapshot().leased_weights_bytes),
        (0, 0)
    );
}

#[test]
fn the_bytes_reach_the_card_in_block_sized_pieces() {
    let s = stack(10 * MIB);
    let dir = tempfile::tempdir().unwrap();
    let bytes: Vec<u8> = (0..=199u8).collect();
    let (path, d) = write_file(
        dir.path(),
        "m.safetensors",
        &[("w".to_owned(), bytes.clone())],
    );
    let t = load(&s, "m", &path, "w", d[0].1).unwrap();
    assert_eq!(t.buffer().bytes(), bytes.as_slice());
    // The staging blocks of the stack hold 64 bytes: 200 bytes go in four pieces.
    let copies = s.dev.copies();
    assert_eq!(
        copies.iter().map(|c| c.bytes).collect::<Vec<_>>(),
        vec![64, 64, 64, 8]
    );
    assert_eq!(
        copies.iter().map(|c| c.device_offset).collect::<Vec<_>>(),
        vec![0, 64, 128, 192]
    );
}

#[test]
fn a_hash_mismatch_is_refused_naming_both_hashes_and_nothing_is_leased() {
    let s = stack(10 * MIB);
    let dir = tempfile::tempdir().unwrap();
    let (path, d) = write_file(dir.path(), "m.safetensors", &[tensor("w", 300, 5)]);
    let wrong = Sha256Digest::of(b"some other bytes");
    let err = load(&s, "m", &path, "w", wrong).unwrap_err();
    let WeightError::HashMismatch {
        tensor,
        declared,
        actual,
    } = &err
    else {
        panic!("expected a hash mismatch, got {err}");
    };
    assert_eq!((tensor.as_str(), *declared, *actual), ("w", wrong, d[0].1));
    let text = err.to_string();
    assert!(
        text.contains(&wrong.to_string()) && text.contains(&d[0].1.to_string()),
        "{text}"
    );
    assert_eq!(
        (s.dev.live_bytes(), s.gov.snapshot().leased_bytes()),
        (0, 0)
    );
}

#[test]
fn a_resident_copy_is_not_reused_for_a_file_that_does_not_match_its_manifest() {
    let s = stack(10 * MIB);
    let dir = tempfile::tempdir().unwrap();
    let (good, dg) = write_file(dir.path(), "good.safetensors", &[tensor("w", 300, 5)]);
    let (bad, _) = write_file(dir.path(), "bad.safetensors", &[tensor("w", 300, 6)]);
    let _held = load(&s, "a", &good, "w", dg[0].1).unwrap();
    // The second file claims the first one's digest but holds other bytes.
    assert!(matches!(
        load(&s, "b", &bad, "w", dg[0].1),
        Err(WeightError::HashMismatch { .. })
    ));
}

#[test]
fn a_tensor_beyond_the_budget_is_refused_with_its_name_and_the_arithmetic() {
    let s = stack(1000);
    let dir = tempfile::tempdir().unwrap();
    let (path, d) = write_file(
        dir.path(),
        "m.safetensors",
        &[tensor("big", 1500, 1), tensor("ok", 600, 2)],
    );
    let ok = load(&s, "m", &path, "ok", d[1].1).unwrap();
    let err = load(&s, "m", &path, "big", d[0].1).unwrap_err();
    let WeightError::Vram { tensor, source } = &err else {
        panic!("expected a refused lease, got {err}");
    };
    assert_eq!(tensor, "big");
    assert!(matches!(
        source,
        VramError::OverBudget {
            requested: 1500,
            leased: 600,
            usable: 1000,
            ..
        }
    ));
    drop(ok);
}

#[test]
fn a_file_that_is_not_safetensors_or_not_there_is_a_typed_error() {
    let dir = tempfile::tempdir().unwrap();
    let junk = dir.path().join("junk.safetensors");
    std::fs::write(&junk, b"not safetensors at all").unwrap();
    assert!(matches!(
        WeightFile::open(&junk),
        Err(WeightError::Format { .. })
    ));
    assert!(matches!(
        WeightFile::open(&dir.path().join("none")),
        Err(WeightError::Io { .. })
    ));
}

#[test]
fn digests_parse_from_hex_and_print_back() {
    let d = Sha256Digest::of(b"abc");
    let text = d.to_string();
    assert_eq!(
        text,
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    );
    assert_eq!(text.parse::<Sha256Digest>().unwrap(), d);
    assert_eq!(text.to_uppercase().parse::<Sha256Digest>().unwrap(), d);
    for bad in [
        "",
        "zz",
        &text[..63],
        &format!("{text}0"),
        &text.replace('b', "g"),
    ] {
        assert!(bad.parse::<Sha256Digest>().is_err(), "{bad:?}");
    }
}

#[test]
fn computed_f32_values_are_resident_once_whatever_the_model_that_made_them() {
    // The weights of a family are computed at load (re-laid, tables), not read from a file: the
    // store hashes what it was given and keys it like a file's tensor.
    let s = stack(10 * MIB);
    let values: Vec<f32> = (0..250).map(|i| i as f32 / 8.0).collect();
    let a = s
        .store
        .load_host(&ModelId::new("a"), "table@336", &HostTensor::f32(&values))
        .unwrap();
    let b = s
        .store
        .load_host(&ModelId::new("b"), "table@224", &HostTensor::f32(&values))
        .unwrap();
    assert!(
        Arc::ptr_eq(&a, &b),
        "the same bytes are one copy under two names"
    );
    assert_eq!(s.dev.live_bytes(), 1000);
    let other = s
        .store
        .load_host(
            &ModelId::new("a"),
            "other",
            &HostTensor::f32(&values[..100]),
        )
        .unwrap();
    assert_eq!(s.store.resident_tensors(), 2);
    drop((a, b, other));
    assert_eq!(s.dev.live_bytes(), 0);
}

#[test]
fn computed_f16_values_are_resident_once_at_two_bytes_each() {
    let s = stack(10 * MIB);
    let bits: Vec<u16> = (0..250).map(|i| 0x3c00 + i).collect();
    let a = s
        .store
        .load_host(&ModelId::new("a"), "dense", &HostTensor::f16(&bits))
        .unwrap();
    let b = s
        .store
        .load_host(&ModelId::new("b"), "dense@copy", &HostTensor::f16(&bits))
        .unwrap();
    assert!(Arc::ptr_eq(&a, &b));
    assert_eq!(s.dev.live_bytes(), 500);
    // The same bytes read as F32 are another tensor: the dtype is part of the key.
    let wide: Vec<f32> = vec![f32::from_bits(0x3c00_3c01); 125];
    let c = s
        .store
        .load_host(&ModelId::new("a"), "wide", &HostTensor::f32(&wide))
        .unwrap();
    assert!(!Arc::ptr_eq(&a, &c));
    assert_eq!(s.store.resident_tensors(), 2);
}
