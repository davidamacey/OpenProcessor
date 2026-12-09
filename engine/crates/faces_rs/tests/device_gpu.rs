//! `DeviceSession` on a real card against `HostSession`: the tiny detector's and recogniser's outputs
//! through the weight store, the arena and the kernels, and an image alone against the same image in a
//! batch (the batch-invariance bar).
//!
//! Pending wave run: needs `--features kernels` (the `conv`, `yolo` and `norm` areas built in the pinned
//! builder image, and cuBLASLt) and `CUDAKIT_REQUIRE_GPU=1`; without the switch every test returns at
//! once. `CUDAKIT_REQUIRE_GPU=1 cargo test -p faces_rs --features kernels --test device_gpu`

mod common;

use std::sync::Arc;
use std::time::Duration;

use common::{Golden, fixture, relative};
use faces_rs::arcface::{self, ArcfaceSpec};
use faces_rs::exec::{DeviceSession, HostSession};
use faces_rs::manifest::Manifest;
use faces_rs::scrfd::{self, ScrfdSpec};
use faces_rs::weights::{self, Checkpoint};
use gpu_nn::kernels::{NnRuntime, Options};
use gpu_runtime::{
    CudaDevice, DeviceSelection, EvictingGovernor, ModelId, NoSink, PinnedPool, VramBudget,
    WeightStore,
};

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

fn images(folder: &str) -> Vec<u8> {
    let g = Golden::open(&fixture(folder));
    ["img0", "img1", "img2"]
        .iter()
        .flat_map(|i| g.u8(&format!("{i}/input")))
        .collect()
}

/// The device's output against the host's, to the summation orders of the convolutions and cuBLASLt.
fn assert_same(label: &str, got: &[f32], want: &[f32]) {
    assert_eq!(got.len(), want.len(), "{label}");
    assert!(
        relative(want, got) < 1e-4,
        "{label}: {}",
        relative(want, got)
    );
}

#[test]
fn the_detector_on_the_card_is_the_detector_on_the_host() {
    let Some(card) = card() else { return };
    let dir = fixture("tiny_scrfd");
    let manifest = Manifest::read(&dir).expect("manifest");
    let spec = ScrfdSpec::from_manifest(&manifest).expect("spec");
    let ckpt: Checkpoint = weights::read(&dir, &manifest, &spec.tensors()).expect("weights");
    let input = images("tiny_scrfd");
    let host = HostSession::new(scrfd::lower(&spec, (64, 64)).expect("lowers"), &ckpt)
        .expect("a host session");
    let want = host.run(3, &input).expect("host run");
    let mut device = DeviceSession::new(
        &card.runtime,
        (&card.store, &ModelId::new("tiny_scrfd")),
        (scrfd::lower(&spec, (64, 64)).expect("lowers"), &ckpt),
        3,
    )
    .expect("a device session");
    let got = device.run(3, &input).expect("device run");
    assert_same("detector batch", &got, &want);
    let per = input.len() / 3;
    let rows = want.len() / 3;
    let alone = device.run(1, &input[..per]).expect("a single run");
    assert_eq!(alone, got[..rows], "an image alone is the same bits");
}

#[test]
fn the_recogniser_on_the_card_is_the_recogniser_on_the_host() {
    let Some(card) = card() else { return };
    let dir = fixture("tiny_arcface");
    let manifest = Manifest::read(&dir).expect("manifest");
    let spec = ArcfaceSpec::from_manifest(&manifest).expect("spec");
    let ckpt: Checkpoint = weights::read(&dir, &manifest, &spec.tensors()).expect("weights");
    let input = images("tiny_arcface");
    let host = HostSession::new(arcface::lower(&spec, (32, 32)).expect("lowers"), &ckpt)
        .expect("a host session");
    let want = host.run(3, &input).expect("host run");
    let mut device = DeviceSession::new(
        &card.runtime,
        (&card.store, &ModelId::new("tiny_arcface")),
        (arcface::lower(&spec, (32, 32)).expect("lowers"), &ckpt),
        3,
    )
    .expect("a device session");
    let got = device.run(3, &input).expect("device run");
    assert_same("recogniser batch", &got, &want);
    let per = input.len() / 3;
    let alone = device.run(1, &input[..per]).expect("a single run");
    assert_eq!(alone, got[..12], "an image alone is the same bits");
}
