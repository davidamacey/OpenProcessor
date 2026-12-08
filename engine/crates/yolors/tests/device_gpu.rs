//! `DeviceSession` on a real card against `HostSession`: the tiny YOLO26 model's rows through the
//! weight store, the arena and the kernels, and an image alone against the same image in a batch
//! (the batch-invariance bar: the same bits).
//!
//! Pending wave run: needs `--features kernels` (the `conv`, `yolo` and `norm` areas built in the
//! pinned builder image) and `CUDAKIT_REQUIRE_GPU=1`; without the switch every test returns at
//! once. `CUDAKIT_REQUIRE_GPU=1 cargo test -p yolors --features kernels --test device_gpu`

mod common;

use std::sync::Arc;
use std::time::Duration;

use common::{assert_same_rows, bytes, golden, tiny, tiny_dir};
use gpu_nn::kernels::{NnRuntime, Options};
use gpu_runtime::{
    CudaDevice, DeviceSelection, EvictingGovernor, ModelId, NoSink, PinnedPool, VramBudget,
    WeightStore,
};
use yolors::Detections;
use yolors::arch::lower;
use yolors::exec::{DeviceSession, HostSession, ModelFiles};
use yolors::weights;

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

fn session(card: &Card, max_batch: usize) -> DeviceSession {
    let (manifest, spec) = tiny();
    DeviceSession::new(
        &card.runtime,
        (&card.store, &ModelId::new("tiny_detect")),
        ModelFiles {
            folder: &tiny_dir(),
            manifest: &manifest,
            spec: &spec,
        },
        ((64, 64), max_batch),
    )
    .expect("a device session")
}

/// Each image's rows as `[x1, y1, x2, y2, score, class]` floats.
fn rows(detections: &[Detections]) -> Vec<Vec<f32>> {
    detections
        .iter()
        .map(|d| {
            d.rows
                .iter()
                .flat_map(|r| {
                    [
                        r.bbox[0],
                        r.bbox[1],
                        r.bbox[2],
                        r.bbox[3],
                        r.score,
                        r.class as f32,
                    ]
                })
                .collect()
        })
        .collect()
}

#[test]
fn the_device_rows_are_the_host_rows_on_the_tiny_model() {
    let Some(card) = card() else { return };
    let (manifest, spec) = tiny();
    let image = bytes(golden().get("small/input"));
    let lowered = lower(&spec, (64, 64)).expect("lowers");
    let plan = weights::load(&tiny_dir(), &manifest, &lowered.weights).expect("weights");
    let (host, _) = HostSession::new(&spec, (64, 64), plan).expect("a host session");
    let want = rows(&host.run(2, &image).expect("host run"));
    let mut device = session(&card, 2);
    let got = rows(&device.run(2, &image).expect("device run"));
    for (i, (g, w)) in got.iter().zip(&want).enumerate() {
        assert_same_rows(&format!("image {i}"), g, w);
    }
}

#[test]
fn an_image_alone_or_in_a_batch_gives_the_same_bits_on_the_device() {
    let Some(card) = card() else { return };
    let image = bytes(golden().get("small/input"));
    let one = image.len() / 2;
    let mut device = session(&card, 2);
    let batch = rows(&device.run(2, &image).expect("a batch"));
    let first = rows(&device.run(1, &image[..one]).expect("one"));
    let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    assert_eq!(bits(&first[0]), bits(&batch[0]));
}

#[test]
fn a_session_refuses_a_batch_it_was_not_built_for() {
    let Some(card) = card() else { return };
    let mut device = session(&card, 1);
    assert!(device.run(0, &[]).is_err());
    assert!(device.run(2, &vec![0; 2 * 3 * 64 * 64]).is_err());
    assert!(device.run(1, &[0; 5]).is_err());
}
