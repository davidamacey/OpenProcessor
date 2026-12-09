//! A converted real model (`model.json` + `model.safetensors`) on a card, run over a file of planar
//! `uint8` inputs; the rows are written for the parity gate (`scripts/native_parity/compare.py`) to
//! judge against ONNX Runtime. Not a pass/fail test of its own: it needs
//! `OP_REAL_MODEL_DIR` (the model folder), `OP_REAL_INPUT` (`n * 3 * h * w` bytes), `OP_REAL_OUT`
//! (the prefix of the output files) and `CUDAKIT_REQUIRE_GPU=1`, and returns at once without them.
//!
//! `OP_REAL_MODEL_DIR=... OP_REAL_INPUT=... OP_REAL_OUT=/tmp/yolo26s CUDAKIT_REQUIRE_GPU=1 \
//!  cargo test -p yolors --features kernels --test real_model_gpu -- --nocapture`
//!
//! Files written: `<out>.fp32.f32` (rows `[n][300][6]`, zero padded, batch of 8), `<out>.fp32b1.f32`
//! (the first image alone, for batch invariance), and with `OP_REAL_FP16=1` `<out>.fp16.f32`.

mod common;

use std::sync::Arc;
use std::time::Duration;

use gpu_nn::kernels::{NnRuntime, Options};
use gpu_runtime::{
    CudaDevice, DeviceSelection, EvictingGovernor, ModelId, NoSink, PinnedPool, VramBudget,
    WeightStore,
};
use yolors::Answer;
use yolors::arch::Spec;
use yolors::exec::{DeviceSession, ModelFiles};
use yolors::manifest::Manifest;
use yolors::plan::Precision;
use yolors::plan::tune::TuneTable;

const MAX_ROWS: usize = 300;

fn flat(answers: &[Answer]) -> Vec<f32> {
    let mut out = vec![0.0; answers.len() * MAX_ROWS * 6];
    for (i, a) in answers.iter().enumerate() {
        for (j, r) in a.detections().expect("a detector").rows.iter().enumerate() {
            let at = (i * MAX_ROWS + j) * 6;
            out[at..at + 6].copy_from_slice(&[
                r.bbox[0],
                r.bbox[1],
                r.bbox[2],
                r.bbox[3],
                r.score,
                r.class as f32,
            ]);
        }
    }
    out
}

fn write(path: String, values: &[f32]) {
    let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    std::fs::write(&path, bytes).expect("an output file");
    eprintln!("wrote {path}");
}

#[test]
fn a_real_model_on_the_card_writes_its_rows() {
    let (Some(dir), Some(input), Some(out)) = (
        std::env::var_os("OP_REAL_MODEL_DIR"),
        std::env::var_os("OP_REAL_INPUT"),
        std::env::var("OP_REAL_OUT").ok(),
    ) else {
        eprintln!("skipping: set OP_REAL_MODEL_DIR, OP_REAL_INPUT and OP_REAL_OUT");
        return;
    };
    if std::env::var_os("CUDAKIT_REQUIRE_GPU").is_none_or(|v| v != "1") {
        eprintln!("skipping: set CUDAKIT_REQUIRE_GPU=1 to run GPU tests");
        return;
    }
    let dir = std::path::PathBuf::from(dir);
    let manifest = Manifest::read(&dir).expect("model.json");
    let spec = Spec::from_manifest(&manifest).expect("the architecture");
    let hw = manifest.input_hw().expect("the input size");
    let pixels = 3 * hw.0 * hw.1;
    let bytes = std::fs::read(input).expect("the input file");
    assert_eq!(bytes.len() % pixels, 0, "whole images");
    let n = bytes.len() / pixels;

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
    let store = WeightStore::new(dev, gov, staging, Arc::new(NoSink), Duration::from_secs(60));
    let files = ModelFiles {
        folder: &dir,
        manifest: &manifest,
        spec: &spec,
    };
    let batch = 8usize;
    let run = |precision: Precision, name: &str| {
        let mut session = DeviceSession::with_precision(
            &runtime,
            (&store, &ModelId::new(name)),
            files,
            (hw, batch),
            (precision, &TuneTable::new()),
        )
        .expect("a device session");
        let mut rows = Vec::new();
        let mut fell_back = false;
        for chunk in bytes.chunks(batch * pixels) {
            let b = chunk.len() / pixels;
            let outcome = session.run_at(precision, b, chunk).expect("a batch");
            fell_back |= outcome.fell_back;
            rows.extend(flat(&outcome.answers));
        }
        eprintln!("{name}: {n} images, fell back to FP32: {fell_back}");
        let alone = session
            .run_at(precision, 1, &bytes[..pixels])
            .expect("one image");
        (rows, flat(&alone.answers))
    };
    let (rows, alone) = run(Precision::Fp32, "real_fp32");
    write(format!("{out}.fp32.f32"), &rows);
    write(format!("{out}.fp32b1.f32"), &alone);
    if std::env::var_os("OP_REAL_FP16").is_some_and(|v| v == "1") {
        let (rows16, alone16) = run(Precision::Fp16, "real_fp16");
        write(format!("{out}.fp16.f32"), &rows16);
        write(format!("{out}.fp16b1.f32"), &alone16);
    }
}
