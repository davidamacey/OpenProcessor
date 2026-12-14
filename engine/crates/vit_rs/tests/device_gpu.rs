//! `DeviceSession` on a real card against `HostSession`: the tiny PE model's embeddings at both
//! buckets through the weight store, the arena, the kernels and cuBLASLt, and an image alone
//! against the same image in a batch (the batch-invariance bar: the same bits).
//!
//! Pending wave run: needs `--features kernels` (the `conv`, `yolo`, `norm`, `gelu` and `attn`
//! areas built in the pinned builder image) and `CUDAKIT_REQUIRE_GPU=1`; without the switch every
//! test returns at once.
//! `CUDAKIT_REQUIRE_GPU=1 cargo test -p vit_rs --features kernels --test device_gpu`

mod common;

use std::sync::Arc;
use std::time::Duration;

use common::{BUCKETS, Golden, assert_close, tiny, tiny_dir};
use gpu_nn::kernels::linear::Math;
use gpu_nn::kernels::{NnRuntime, Options, open_runtime};
use gpu_runtime::{
    CudaDevice, DeviceSelection, EvictingGovernor, ModelId, NoSink, PinnedPool, VramBudget,
    WeightStore,
};
use vit_rs::arch::Stop;
use vit_rs::exec::{DeviceSession, HostSession, ModelFiles};

struct Card {
    runtime: Arc<NnRuntime>,
    store: WeightStore<CudaDevice>,
}

/// The card and its weight store, or a failure unless `CUDAKIT_REQUIRE_GPU=1`.
fn card() -> Card {
    gpu_parity::inputs::require_gpu_switch();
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
    let runtime = Arc::new(open_runtime(0, Options::default()).expect("the kernel runtime"));
    Card { runtime, store }
}

fn session(card: &Card, max_batch: usize) -> DeviceSession {
    session_at(card, max_batch, Math::Fp32)
}

fn session_at(card: &Card, max_batch: usize, math: Math) -> DeviceSession {
    let (manifest, spec, _) = tiny();
    DeviceSession::new(
        &card.runtime,
        (&card.store, &ModelId::new("tiny_pe")),
        ModelFiles {
            folder: &tiny_dir(),
            manifest: &manifest,
            spec: &spec,
        },
        max_batch,
        math,
    )
    .expect("a device session")
}

fn images(g: &Golden, size: usize) -> Vec<Vec<u8>> {
    (0..2)
        .map(|k| g.u8s(&format!("s{size}/{k}/image")))
        .collect()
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

#[test]
#[ignore = "needs a card: scripts/test/gpu_device_tests.sh runs it"]
fn the_device_embeddings_are_the_host_embeddings_at_both_buckets() {
    let card = card();
    let (_, spec, ckpt) = tiny();
    let g = Golden::read();
    let mut device = session(&card, 2);
    for size in BUCKETS {
        let batch = images(&g, size).concat();
        let host = HostSession::new(&spec, &ckpt, (size, size), Stop::Embedding)
            .expect("a host session")
            .run(2, &batch)
            .expect("host run");
        let got = device.run((size, size), 2, &batch).expect("device run");
        let per = got.len() / 2;
        for i in 0..2 {
            let (d, h) = (&got[i * per..(i + 1) * per], &host[i * per..(i + 1) * per]);
            let c = cosine(d, h);
            assert!(c > 0.99999, "{size} px image {i}: cosine {c}");
            assert_close(&format!("{size} px image {i}"), d, h, 1e-3);
        }
    }
}

#[test]
#[ignore = "needs a card: scripts/test/gpu_device_tests.sh runs it"]
fn an_image_alone_or_in_a_batch_gives_the_same_bits_on_the_device() {
    let card = card();
    let g = Golden::read();
    let mut device = session(&card, 2);
    let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    for size in BUCKETS {
        let images = images(&g, size);
        let together = device
            .run((size, size), 2, &images.concat())
            .expect("a batch");
        let alone = device.run((size, size), 1, &images[1]).expect("one image");
        let per = together.len() / 2;
        assert_eq!(bits(&together[per..]), bits(&alone), "{size} px");
    }
}

#[test]
#[ignore = "needs a card: scripts/test/gpu_device_tests.sh runs it"]
fn tf32_products_hold_the_stored_vector_bar_and_batch_invariance() {
    let card = card();
    let (_, spec, ckpt) = tiny();
    let g = Golden::read();
    let mut device = session_at(&card, 2, Math::Tf32);
    let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    for size in BUCKETS {
        let images = images(&g, size);
        let batch = images.concat();
        let host = HostSession::new(&spec, &ckpt, (size, size), Stop::Embedding)
            .expect("a host session")
            .run(2, &batch)
            .expect("host run");
        let got = device.run((size, size), 2, &batch).expect("device run");
        let per = got.len() / 2;
        for i in 0..2 {
            // Plan section 9.3: stored vectors min cosine 0.999 against the FP32 reference.
            let c = cosine(&got[i * per..(i + 1) * per], &host[i * per..(i + 1) * per]);
            assert!(c >= 0.999, "{size} px image {i}: TF32 cosine {c}");
        }
        let alone = device.run((size, size), 1, &images[1]).expect("one image");
        assert_eq!(bits(&got[per..]), bits(&alone), "{size} px TF32");
    }
}

#[test]
#[ignore = "needs a card: scripts/test/gpu_device_tests.sh runs it"]
fn a_session_refuses_a_size_or_batch_it_was_not_built_for() {
    let card = card();
    let mut device = session(&card, 1);
    assert_eq!(device.buckets(), BUCKETS.map(|s| (s, s)).to_vec());
    assert!(device.run((28, 28), 1, &[0; 3 * 28 * 28]).is_err());
    assert!(device.run((24, 24), 0, &[]).is_err());
    assert!(device.run((24, 24), 2, &vec![0; 2 * 3 * 24 * 24]).is_err());
    assert!(device.run((24, 24), 1, &[0; 5]).is_err());
}
