//! The `rust` executor's FP16 image encoder through the frame engine's model path, on the card (plan
//! 09 section 3.4, lane `v8-fp16-wire`). Every test is `#[ignore]`d: it needs a card.
//!
//! The PE encoder is loaded by [`CudaSessions`] (the path a model load takes) twice on the same card,
//! once under `OP_FRAME_ENGINE_ENCODER_PRECISION=auto` (FP16 on compute capability 8.0 and newer) and
//! once under `fp32`, and the same planar `uint8` batch is run through both. The session of `auto`
//! must be the FP16 one (`rows_precision`), its embeddings must differ from FP32's (it is another
//! program) and agree with them at the `embedding` cosine bar of `engine/kernels/precision_bars.toml` (0.999) or better for every image, and no image may fail as
//! not finite in FP16 (`op_frame_engine_model_fp16_non_finite` stays 0).
//!
//! The committed tiny PE fixture needs nothing; `OP_FP16_PE_DIR` (a converted `pe` folder, 336 and
//! 224 buckets) adds the real weights.
//!
//! ```text
//! CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 \
//!   cargo test --release -p frame_engine --features gpu-tests --test rust_rows_fp16_device -- \
//!   --ignored --nocapture
//! ```
#![cfg(feature = "gpu-tests")]

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use frame_engine::metrics::Metrics;
use frame_engine::models::config::{PrecisionChoice, RowsPrecisions};
use frame_engine::models::device::CudaSessions;
use frame_engine::models::families::{Folder, Sessions};
use frame_engine::models::metrics::ByModel;
use frame_engine::models::rows::RowsRun;
use frame_engine::models::rows_precision::RowsNet;
use gpu_frame::{Context, DeviceCap, DeviceRange, FramePool, Stream};
use gpu_nn::kernels::{NnRuntime, Options};
use gpu_nn::net::cuda::DeviceSource;
use gpu_nn::net::fp16::Precision;
use gpu_parity::bars::precision_bars;
use gpu_runtime::{
    CudaDevice, DeviceBackend, DeviceSelection, EvictingGovernor, LoadContext, ModelId, NoSink,
    PinnedPool, VramBudget, WeightStore,
};

const IMAGES: usize = 4;

struct Card {
    runtime: Arc<NnRuntime>,
    dev: Arc<CudaDevice>,
    weights: Arc<WeightStore<CudaDevice>>,
    metrics: Arc<Metrics>,
    stream: Arc<Stream>,
    pool: FramePool,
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
    let ctx = Context::new(0).expect("a context");
    let stream = Stream::new(&ctx).expect("a stream");
    let pool = FramePool::new(&ctx, DeviceCap::new(1 << 30)).expect("a pool");
    Card {
        stream,
        pool,
        runtime,
        dev,
        weights,
        metrics: Metrics::new(),
    }
}

fn encoder_at(choice: PrecisionChoice) -> RowsPrecisions {
    RowsPrecisions {
        encoder: choice,
        ocr: PrecisionChoice::Auto,
    }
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

/// Loads the PE model of `dir` as the engine's model path does, under `rows`, and runs `bytes`
/// (`IMAGES` planar images of side `side`) through it from device memory.
fn embed(
    card: &Card,
    dir: &Path,
    rows: RowsPrecisions,
    (side, bytes): (usize, &[u8]),
) -> (Precision, Vec<f32>) {
    let sessions = CudaSessions::new(
        Arc::clone(&card.runtime),
        Precision::Fp32,
        card.metrics.models.clone(),
    )
    .with_rows_precisions(rows);
    let precision = sessions.rows_precision(RowsNet::Pe).expect("a precision");
    let manifest = vit_rs::manifest::Manifest::read(dir).expect("model.json");
    let at = Folder {
        dir: dir.to_owned(),
        max_batch: IMAGES,
    };
    let id = ModelId::new(&format!("pe-{precision:?}"));
    let ctx = LoadContext {
        id: &id,
        weights: &card.weights,
        device: &card.dev,
    };
    let mut run = sessions
        .pe(&ctx, &at, &manifest)
        .expect("the PE model loads");
    let buf = card.pool.upload(bytes, &card.stream).expect("on the card");
    let part = DeviceSource::new(buf.device_addr(), buf.len());
    let side = i64::try_from(side).expect("a side");
    let rows = run
        .rows(&[3, side, side], IMAGES, &[part])
        .expect("the embeddings");
    (precision, rows)
}

fn agree(card: &Card, dir: &Path, side: usize) {
    let pixels = 3 * side * side;
    let bytes: Vec<u8> = (0..IMAGES * pixels)
        .map(|i| (((i * 2_654_435_761usize) >> 7) % 251) as u8)
        .collect();
    let (p32, full) = embed(card, dir, encoder_at(PrecisionChoice::Fp32), (side, &bytes));
    let (p16, half) = embed(card, dir, encoder_at(PrecisionChoice::Auto), (side, &bytes));
    assert_eq!(p32, Precision::Fp32);
    assert_eq!(
        p16,
        Precision::Fp16,
        "auto on this card is the FP16 session"
    );
    assert_eq!(full.len(), half.len());
    assert!(
        full != half,
        "the FP16 session is another program: its bits differ"
    );
    let dim = full.len() / IMAGES;
    for i in 0..IMAGES {
        let c = cosine(&full[i * dim..(i + 1) * dim], &half[i * dim..(i + 1) * dim]);
        eprintln!("pe {side} image {i}: cosine {c:.6}");
        let bar = precision_bars().embedding.cosine_min;
        assert!(c >= bar, "image {i}: cosine {c} below {bar}");
    }
    let by = ByModel {
        model: "pe-Fp16".to_owned(),
    };
    assert_eq!(
        card.metrics.models.fp16_non_finite.get_or_create(&by).get(),
        0,
        "no image may fail as not finite in FP16"
    );
}

#[test]
#[ignore = "needs a card"]
fn the_tiny_pe_model_loaded_under_auto_runs_fp16_and_agrees_with_fp32() {
    let card = card();
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../vit_rs/tests/fixtures/tiny_pe");
    agree(&card, &dir, 32);
}

#[test]
#[ignore = "needs a card and OP_FP16_PE_DIR"]
fn the_real_pe_model_loaded_under_auto_runs_fp16_and_agrees_with_fp32() {
    let dir = gpu_parity::inputs::required("OP_FP16_PE_DIR", "a converted PE folder");
    let card = card();
    agree(&card, Path::new(&dir), 336);
}
