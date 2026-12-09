//! `DeviceSession` of the CLIP-family towers on a real card against `HostSession`: the tiny image
//! tower and both text towers through the weight store, the arena, the kernels and cuBLASLt, an
//! input alone against the same input in a batch (the batch-invariance bar: the same bits), and
//! the refusals of an input the session was not built for.
//!
//! Pending wave run: needs `--features kernels` (the `conv`, `yolo`, `norm`, `gelu`, `attn` and
//! `clip` areas built in the pinned builder image) and `CUDAKIT_REQUIRE_GPU=1`; without the switch
//! every test returns at once.
//! `CUDAKIT_REQUIRE_GPU=1 cargo test -p vit_rs --features kernels --test clip_device_gpu`

mod common;

use std::sync::Arc;
use std::time::Duration;

use common::{Golden, assert_close, fixture, image_tower, text_tower};
use gpu_nn::kernels::{NnRuntime, Options};
use gpu_runtime::{
    CudaDevice, DeviceSelection, EvictingGovernor, ModelId, NoSink, PinnedPool, VramBudget,
    WeightStore,
};
use vit_rs::clip::{ClipInput, DeviceSession, HostSession, ImageFiles, TextFiles};
use vit_rs::mobileclip::{self, Stop as ImageStop};
use vit_rs::text::{self, Stop as TextStop};

struct Card {
    runtime: Arc<NnRuntime>,
    store: WeightStore<CudaDevice>,
}

/// The card and its weight store, or `None` (with a note) unless `CUDAKIT_REQUIRE_GPU=1`.
fn card() -> Option<Card> {
    if std::env::var_os("CUDAKIT_REQUIRE_GPU").is_none_or(|v| v != "1") {
        eprintln!("skipping: set CUDAKIT_REQUIRE_GPU=1 to run GPU tests");
        return None;
    }
    let selected = DeviceSelection::new(0).resolve_system().expect("card 0");
    let dev = Arc::new(CudaDevice::open(&selected).expect("the device"));
    let (_, total) = gpu_runtime::VramProbe::mem_info(dev.as_ref()).expect("memory");
    let gov = Arc::new(
        EvictingGovernor::new(
            VramBudget {
                budget_bytes: total / 2,
                headroom_bytes: 0,
                reserved_external_bytes: 0,
            },
            dev.clone(),
        )
        .expect("a governor"),
    );
    let staging = Arc::new(PinnedPool::new(dev.clone(), 1 << 20, 2).expect("staging"));
    let store = WeightStore::new(dev, gov, staging, Arc::new(NoSink), Duration::from_secs(5));
    let runtime = Arc::new(NnRuntime::open(0, Options::default()).expect("the kernel runtime"));
    Some(Card { runtime, store })
}

fn cosine(a: &[f32], b: &[f32]) -> f64 {
    let dot: f64 = a
        .iter()
        .zip(b)
        .map(|(x, y)| f64::from(*x) * f64::from(*y))
        .sum();
    let norm = |v: &[f32]| v.iter().map(|x| f64::from(*x).powi(2)).sum::<f64>().sqrt();
    dot / (norm(a) * norm(b))
}

fn image_pixels() -> Vec<Vec<u8>> {
    let golden = Golden::open(&fixture("tiny_mci"));
    ["img0", "img1"]
        .iter()
        .map(|i| golden.u8s(&format!("{i}.pixels")))
        .collect()
}

fn image_session(card: &Card, max_batch: usize) -> DeviceSession {
    let (manifest, spec, _) = image_tower();
    DeviceSession::image(
        &card.runtime,
        (&card.store, &ModelId::new("tiny_mci")),
        ImageFiles {
            folder: &fixture("tiny_mci"),
            manifest: &manifest,
            spec: &spec,
        },
        max_batch,
    )
    .expect("a device session")
}

fn text_ids(folder: &str) -> Vec<i32> {
    common::padded_rows(folder, 16)
        .into_iter()
        .flatten()
        .map(|id| id as i32)
        .collect()
}

fn text_session(card: &Card, folder: &str, max_batch: usize) -> DeviceSession {
    let (manifest, spec, _) = text_tower(folder);
    DeviceSession::text(
        &card.runtime,
        (&card.store, &ModelId::new(folder)),
        TextFiles {
            folder: &fixture(folder),
            manifest: &manifest,
            spec: &spec,
            tokens: spec.context_length,
        },
        max_batch,
    )
    .expect("a device session")
}

#[test]
fn the_device_image_embeddings_are_the_host_embeddings() {
    let Some(card) = card() else { return };
    let (manifest, spec, ckpt) = image_tower();
    let pixels = image_pixels();
    let batch = pixels.concat();
    let host = HostSession::new(
        mobileclip::lower(&spec, &manifest, &ImageStop::Embedding).expect("lowers"),
        &ckpt,
    )
    .expect("a host session")
    .run_image(2, &batch)
    .expect("host run");
    let got = image_session(&card, 2)
        .run(2, ClipInput::Planes(&batch))
        .expect("device run");
    let per = got.len() / 2;
    for i in 0..2 {
        let (d, h) = (&got[i * per..(i + 1) * per], &host[i * per..(i + 1) * per]);
        let c = cosine(d, h);
        assert!(c > 0.99999, "image {i}: cosine {c}");
        assert_close(&format!("image {i}"), d, h, 1e-3);
    }
}

#[test]
fn the_device_text_embeddings_are_the_host_embeddings_for_both_towers() {
    let Some(card) = card() else { return };
    for folder in ["tiny_mc_text", "tiny_pe_text"] {
        let (_, spec, ckpt) = text_tower(folder);
        let ids = text_ids(folder);
        let host = HostSession::new(
            text::lower(&spec, spec.context_length, TextStop::Embedding).expect("lowers"),
            &ckpt,
        )
        .expect("a host session")
        .run_text(2, &ids)
        .expect("host run");
        let got = text_session(&card, folder, 2)
            .run(2, ClipInput::Tokens(&ids))
            .expect("device run");
        let per = got.len() / 2;
        for i in 0..2 {
            let (d, h) = (&got[i * per..(i + 1) * per], &host[i * per..(i + 1) * per]);
            let c = cosine(d, h);
            assert!(c > 0.99999, "{folder} row {i}: cosine {c}");
            assert_close(&format!("{folder} row {i}"), d, h, 1e-3);
        }
    }
}

#[test]
fn an_input_alone_or_in_a_batch_gives_the_same_bits_on_the_device() {
    let Some(card) = card() else { return };
    let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    let pixels = image_pixels();
    let mut image = image_session(&card, 2);
    let together = image
        .run(2, ClipInput::Planes(&pixels.concat()))
        .expect("a batch");
    let alone = image
        .run(1, ClipInput::Planes(&pixels[1]))
        .expect("one image");
    assert_eq!(bits(&together[together.len() / 2..]), bits(&alone));
    for folder in ["tiny_mc_text", "tiny_pe_text"] {
        let ids = text_ids(folder);
        let per = ids.len() / 2;
        let mut tower = text_session(&card, folder, 2);
        let together = tower.run(2, ClipInput::Tokens(&ids)).expect("a batch");
        let alone = tower
            .run(1, ClipInput::Tokens(&ids[per..]))
            .expect("one row");
        assert_eq!(
            bits(&together[together.len() / 2..]),
            bits(&alone),
            "{folder}"
        );
    }
}

#[test]
fn a_session_refuses_a_batch_an_input_or_an_id_it_was_not_built_for() {
    let Some(card) = card() else { return };
    let mut image = image_session(&card, 1);
    assert!(image.run(0, ClipInput::Planes(&[])).is_err());
    assert!(
        image
            .run(2, ClipInput::Planes(&vec![0; 2 * 3 * 96 * 96]))
            .is_err()
    );
    assert!(image.run(1, ClipInput::Planes(&[0; 5])).is_err());
    assert!(image.run(1, ClipInput::Tokens(&[0; 16])).is_err());
    let mut tower = text_session(&card, "tiny_pe_text", 1);
    assert!(tower.run(1, ClipInput::Planes(&[0; 16])).is_err());
    assert!(tower.run(1, ClipInput::Tokens(&[0; 15])).is_err());
    let mut ids = [1i32; 16];
    ids[2] = 200;
    assert!(tower.run(1, ClipInput::Tokens(&ids)).is_err());
}
