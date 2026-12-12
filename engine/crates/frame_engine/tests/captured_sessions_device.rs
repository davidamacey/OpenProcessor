//! The PE image encoder, the MobileCLIP image tower, the plate reader and the OCR networks capture
//! their graphs on a kernel runtime of their own (card F3 of plan 12), and unloading and reloading
//! them leaves no runtime behind. Every test is `#[ignore]`d: it needs a card.
//!
//! Each family is loaded by [`CudaSessions`] (the path a model load takes) at FP32 and at FP16 on
//! the committed tiny fixtures. A load captures graphs; a session dropped and loaded again captures
//! the same number, and the runtime a probe session is handed after each cycle stays the same one:
//! a session's runtime that stayed busy after its unload would make the probe open a new one.
//!
//! ```text
//! CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 \
//!   cargo test --release -p frame_engine --features gpu-tests --test captured_sessions_device -- \
//!   --ignored --nocapture
//! ```
#![cfg(feature = "gpu-tests")]

use std::collections::HashSet;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use frame_engine::metrics::Metrics;
use frame_engine::models::config::{PrecisionChoice, RowsPrecisions};
use frame_engine::models::device::CudaSessions;
use frame_engine::models::families::{Folder, Sessions};
use frame_engine::models::rows::RowsRun;
use gpu_nn::kernels::{NnRuntime, Options};
use gpu_nn::net::cuda::graphs_captured;
use gpu_nn::net::fp16::Precision;
use gpu_runtime::{
    CudaDevice, DeviceBackend, DeviceSelection, EvictingGovernor, LoadContext, ModelId, NoSink,
    PinnedPool, VramBudget, WeightStore,
};
use ppocr_rs::buckets::Shape;

const MAX_BATCH: usize = 2;
const CYCLES: usize = 3;

struct Card {
    runtime: Arc<NnRuntime>,
    dev: Arc<CudaDevice>,
    weights: Arc<WeightStore<CudaDevice>>,
    metrics: Arc<Metrics>,
}

fn card() -> Card {
    let selected = DeviceSelection::new(0).resolve_system().expect("card 0");
    let runtime = Arc::new(NnRuntime::open(0, Options::default()).expect("kernel runtime"));
    let dev = Arc::new(
        CudaDevice::open_on(&selected, runtime.gpu().context().clone()).expect("the card"),
    );
    let (_, total) = dev.mem_info().expect("the card's memory");
    let governor = Arc::new(
        EvictingGovernor::new(
            VramBudget {
                budget_bytes: total / 2,
                headroom_bytes: 0,
                reserved_external_bytes: 0,
            },
            dev.clone(),
        )
        .expect("a budget"),
    );
    let staging = Arc::new(PinnedPool::new(Arc::clone(&dev), 1 << 20, 2).expect("staging"));
    let weights = Arc::new(WeightStore::new(
        Arc::clone(&dev),
        governor,
        staging,
        Arc::new(NoSink),
        Duration::from_secs(120),
    ));
    Card {
        runtime,
        dev,
        weights,
        metrics: Metrics::new(),
    }
}

fn fixture(crate_dir: &str, name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join(crate_dir)
        .join("tests/fixtures")
        .join(name)
}

fn sessions_at(card: &Card, choice: PrecisionChoice) -> CudaSessions {
    CudaSessions::new(
        Arc::clone(&card.runtime),
        Precision::Fp32,
        card.metrics.models.clone(),
    )
    .with_rows_precisions(RowsPrecisions {
        encoder: choice,
        ocr: choice,
    })
}

/// Loads the family `CYCLES` times, dropping the session between loads: every load captures the
/// same graphs and the probe runtime never changes.
fn cycles(sessions: &CudaSessions, name: &str, mut load: impl FnMut() -> Box<dyn RowsRun>) {
    let mut probes = HashSet::new();
    let mut made = Vec::new();
    for _ in 0..CYCLES {
        let before = graphs_captured();
        let session = load();
        made.push(graphs_captured() - before);
        let probe = sessions.session_runtime().expect("a probe runtime");
        probes.insert(Arc::as_ptr(&probe) as usize);
        drop(probe);
        drop(session);
    }
    assert!(made[0] > 0, "{name}: a load captures graphs");
    assert!(
        made.iter().all(|m| *m == made[0]),
        "{name}: every load captures the same graphs: {made:?}"
    );
    assert_eq!(
        probes.len(),
        1,
        "{name}: an unloaded session leaves its runtime for the next one"
    );
}

fn each_precision(check: impl Fn(&Card, &CudaSessions, &str)) {
    let card = card();
    for (choice, label) in [
        (PrecisionChoice::Fp32, "fp32"),
        (PrecisionChoice::Auto, "auto"),
    ] {
        check(&card, &sessions_at(&card, choice), label);
    }
}

#[test]
#[ignore = "needs a card"]
fn the_pe_encoder_captures_on_a_runtime_of_its_own_and_unloads_clean() {
    each_precision(|card, sessions, label| {
        let dir = fixture("vit_rs", "tiny_pe");
        let manifest = vit_rs::manifest::Manifest::read(&dir).expect("model.json");
        let at = Folder {
            dir,
            max_batch: MAX_BATCH,
        };
        let id = ModelId::new(&format!("pe-{label}"));
        let ctx = LoadContext {
            id: &id,
            weights: &card.weights,
            device: &card.dev,
        };
        cycles(sessions, &format!("pe {label}"), || {
            sessions.pe(&ctx, &at, &manifest).expect("the PE loads")
        });
    });
}

#[test]
#[ignore = "needs a card"]
fn the_mobileclip_image_tower_captures_on_a_runtime_of_its_own_and_unloads_clean() {
    each_precision(|card, sessions, label| {
        let dir = fixture("vit_rs", "tiny_mci");
        let manifest = vit_rs::manifest::Manifest::read(&dir).expect("model.json");
        let at = Folder {
            dir,
            max_batch: MAX_BATCH,
        };
        let id = ModelId::new(&format!("clip-image-{label}"));
        let ctx = LoadContext {
            id: &id,
            weights: &card.weights,
            device: &card.dev,
        };
        cycles(sessions, &format!("clip image {label}"), || {
            sessions
                .clip_image(&ctx, &at, &manifest)
                .expect("the image tower loads")
        });
    });
}

#[test]
#[ignore = "needs a card"]
fn the_plate_reader_captures_on_a_runtime_of_its_own_and_unloads_clean() {
    each_precision(|card, sessions, label| {
        let dir = fixture("vit_rs", "tiny_cct");
        let manifest = vit_rs::manifest::Manifest::read(&dir).expect("model.json");
        let at = Folder {
            dir,
            max_batch: MAX_BATCH,
        };
        let id = ModelId::new(&format!("plate-{label}"));
        let ctx = LoadContext {
            id: &id,
            weights: &card.weights,
            device: &card.dev,
        };
        cycles(sessions, &format!("plate {label}"), || {
            sessions
                .plate(&ctx, &at, &manifest)
                .expect("the reader loads")
        });
    });
}

#[test]
#[ignore = "needs a card"]
fn the_ocr_networks_capture_on_a_runtime_of_their_own_and_unload_clean() {
    each_precision(|card, sessions, label| {
        for (name, shapes) in [
            ("tiny_det", vec![Shape::det(64, 96).expect("a bucket")]),
            ("tiny_rec", vec![Shape::rec(72).expect("a bucket")]),
        ] {
            let dir = fixture("ppocr_rs", name);
            let manifest = ppocr_rs::manifest::Manifest::read(&dir).expect("model.json");
            let at = Folder {
                dir,
                max_batch: MAX_BATCH,
            };
            let id = ModelId::new(&format!("{name}-{label}"));
            let ctx = LoadContext {
                id: &id,
                weights: &card.weights,
                device: &card.dev,
            };
            cycles(sessions, &format!("{name} {label}"), || {
                sessions
                    .ocr(&ctx, &at, &manifest, &shapes)
                    .expect("the network loads")
            });
        }
    });
}
