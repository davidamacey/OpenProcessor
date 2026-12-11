//! The device time of one forward pass of the real PP-OCRv6 networks, FP32 against FP16, per stage:
//! the detector at its served sizes and the recogniser at batch 16, both as captured graphs of
//! `PrecisionSessions` (the FP32 graph and the FP16 graph of the same program and weights), the
//! replay timed with CUDA events on the session's stream ([`PrecisionSessions::time_replay`]), the
//! median of 30 replays after 5 warm-ups. Not a pass/fail test of its own: it prints the rows. Needs
//! `OP_REAL_DET_DIR` and `OP_REAL_REC_DIR` and `CUDAKIT_REQUIRE_GPU=1`; returns at once without them.
//! `OP_TIME_DET` (`736x992:1,736x992:4`, shape `HxW:batch`) and `OP_TIME_REC` (`2048:16,320:16`,
//! `width:batch`) name the rows.
//!
//! `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 CUDAKIT_REQUIRE_GPU=1 OP_REAL_DET_DIR=.. \
//!  OP_REAL_REC_DIR=.. cargo test -p ppocr_rs --features kernels --release --test fp16_timing_gpu \
//!  -- --nocapture`

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use gpu_nn::kernels::{NnRuntime, Options};
use gpu_nn::net::cuda::{Model, PrecisionSessions};
use gpu_nn::net::fp16::Precision;
use gpu_nn::net::tune::{Tiles, TuneTable};
use gpu_runtime::{
    CudaDevice, DeviceSelection, EvictingGovernor, ModelId, NoSink, PinnedPool, VramBudget,
    WeightStore,
};
use ppocr_rs::graph::{Lowered, lower_det_at, lower_rec_at};
use ppocr_rs::manifest::Manifest;
use ppocr_rs::tensors::{det_tensors, rec_tensors};
use ppocr_rs::weights::{self, Recipe};
use ppocr_rs::{DetSpec, RecSpec};

const WARM: usize = 5;
const RUNS: usize = 30;

fn card() -> (Arc<NnRuntime>, WeightStore<CudaDevice>) {
    let selected = DeviceSelection::new(0).resolve_system().expect("card 0");
    let runtime = Arc::new(NnRuntime::open(0, Options::default()).expect("the kernel runtime"));
    let dev = Arc::new(
        CudaDevice::open_on(&selected, runtime.gpu().context().clone()).expect("the device"),
    );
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
    let store = WeightStore::new(
        dev,
        gov,
        staging,
        Arc::new(NoSink),
        Duration::from_secs(120),
    );
    (runtime, store)
}

fn median(mut v: Vec<f32>) -> f32 {
    v.sort_by(f32::total_cmp);
    v[v.len() / 2]
}

/// The median device milliseconds of the replay of `batch` images at `precision`.
fn time(
    (runtime, store): (&Arc<NnRuntime>, &WeightStore<CudaDevice>),
    (lowered, host): (&Lowered, &[Vec<f32>]),
    precision: Precision,
    batch: usize,
) -> f32 {
    let labels: Vec<String> = lowered
        .weights
        .iter()
        .map(|w| match &w.source {
            Recipe::Plain(name) => name.clone(),
            other => format!("{other:?}"),
        })
        .collect();
    let mut sessions = PrecisionSessions::load(
        runtime,
        (store, &ModelId::new("timing")),
        Model {
            program: &lowered.program,
            labels: labels.iter().map(String::as_str).collect(),
            weights: host.to_vec(),
        },
        (
            batch,
            precision == Precision::Fp16,
            &Tiles(&TuneTable::new()),
        ),
    )
    .expect("a session");
    let one = lowered.program.input.bytes(1);
    let input: Vec<u8> = (0..batch * one).map(|i| (i * 31 % 251) as u8).collect();
    sessions.stage(&input).expect("the input");
    for _ in 0..WARM {
        sessions.time_replay(batch).expect("a warm replay");
    }
    median(
        (0..RUNS)
            .map(|_| sessions.time_replay(batch).expect("a replay"))
            .collect(),
    )
}

fn var(key: &str) -> Option<PathBuf> {
    std::env::var(key).ok().map(PathBuf::from)
}

fn rows(spec: &str) -> Vec<(Vec<usize>, usize)> {
    spec.split(',')
        .map(|row| {
            let (shape, batch) = row.split_once(':').expect("shape:batch");
            (
                shape
                    .split('x')
                    .map(|v| v.parse().expect("a size"))
                    .collect(),
                batch.parse().expect("a batch"),
            )
        })
        .collect()
}

#[test]
fn the_device_time_of_the_ocr_networks_at_fp32_and_fp16() {
    let (Some(det_dir), Some(rec_dir)) = (var("OP_REAL_DET_DIR"), var("OP_REAL_REC_DIR")) else {
        eprintln!("skipping: set OP_REAL_DET_DIR and OP_REAL_REC_DIR");
        return;
    };
    if std::env::var("CUDAKIT_REQUIRE_GPU").is_ok_and(|v| v != "1")
        || std::env::var_os("CUDAKIT_REQUIRE_GPU").is_none()
    {
        eprintln!("skipping: set CUDAKIT_REQUIRE_GPU=1 to run GPU tests");
        return;
    }
    let (runtime, store) = card();
    let on = (&runtime, &store);
    eprintln!("stage      shape           batch   FP32 ms   FP16 ms   speed-up");

    let manifest = Manifest::read(&det_dir).expect("model.json");
    let spec = DetSpec::from_manifest(&manifest).expect("the detector's spec");
    let ckpt = weights::read(&det_dir, &manifest, &det_tensors(&spec)).expect("the weights");
    let det_rows = std::env::var("OP_TIME_DET").unwrap_or_else(|_| "736x992:1,736x992:4".into());
    for (hw, batch) in rows(&det_rows) {
        let (a, b) = (
            lower_det_at(&spec, (hw[0], hw[1]), Precision::Fp32).expect("a bucket"),
            lower_det_at(&spec, (hw[0], hw[1]), Precision::Fp16).expect("a bucket"),
        );
        let host = weights::build(&a.weights, &ckpt).expect("weights");
        let host16 = weights::build(&b.weights, &ckpt).expect("weights");
        let (t32, t16) = (
            time(on, (&a, &host), Precision::Fp32, batch),
            time(on, (&b, &host16), Precision::Fp16, batch),
        );
        eprintln!(
            "detector   {:>4}x{:<4}      {batch:>5}   {t32:>7.3}   {t16:>7.3}   {:>6.2}x",
            hw[0],
            hw[1],
            t32 / t16
        );
    }

    let manifest = Manifest::read(&rec_dir).expect("model.json");
    let spec = RecSpec::from_manifest(&manifest).expect("the recogniser's spec");
    let ckpt = weights::read(&rec_dir, &manifest, &rec_tensors(&spec)).expect("the weights");
    let rec_rows = std::env::var("OP_TIME_REC").unwrap_or_else(|_| "2048:16,320:16".into());
    for (w, batch) in rows(&rec_rows) {
        let (a, b) = (
            lower_rec_at(&spec, w[0], Precision::Fp32).expect("a bucket"),
            lower_rec_at(&spec, w[0], Precision::Fp16).expect("a bucket"),
        );
        let host = weights::build(&a.weights, &ckpt).expect("weights");
        let host16 = weights::build(&b.weights, &ckpt).expect("weights");
        let (t32, t16) = (
            time(on, (&a, &host), Precision::Fp32, batch),
            time(on, (&b, &host16), Precision::Fp16, batch),
        );
        eprintln!(
            "recogniser 48x{:<4}        {batch:>5}   {t32:>7.3}   {t16:>7.3}   {:>6.2}x",
            w[0],
            t32 / t16
        );
    }
}
