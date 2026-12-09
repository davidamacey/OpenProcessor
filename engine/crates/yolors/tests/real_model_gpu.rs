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
//! A segmentation model also writes `<out>.fp32.masks.u8` (`[n][16][h][w]`, the masks of the first 16
//! rows, zero padded) and a pose model `<out>.fp32.kpts.f32` (`[n][300][keypoints * dims]`); both
//! tasks write the same `.fp32b1.*` files for the first image alone. `OP_REAL_BATCH` sets the batch
//! (default 8).

mod common;

use std::sync::Arc;
use std::time::Duration;

use gpu_nn::kernels::{NnRuntime, Options};
use gpu_nn::net::fp16::Precision;
use gpu_nn::net::tune::TuneTable;
use gpu_runtime::{
    CudaDevice, DeviceSelection, EvictingGovernor, ModelId, NoSink, PinnedPool, VramBudget,
    WeightStore,
};
use yolors::arch::Spec;
use yolors::exec::{DeviceSession, ModelFiles};
use yolors::manifest::Manifest;
use yolors::{Answer, AnswerShape};

const MAX_ROWS: usize = 300;
const MAX_MASKS: usize = 16;

/// What one run wrote: the rows, and the masks or key points of a segmentation or pose model.
#[derive(Default)]
struct Outputs {
    rows: Vec<f32>,
    masks: Vec<u8>,
    keypoints: Vec<f32>,
}

impl Outputs {
    fn extend(&mut self, other: Self) {
        self.rows.extend(other.rows);
        self.masks.extend(other.masks);
        self.keypoints.extend(other.keypoints);
    }
}

fn put_row(out: &mut [f32], index: usize, d: &yolors::Detection) {
    let at = index * 6;
    out[at..at + 6].copy_from_slice(&[
        d.bbox[0],
        d.bbox[1],
        d.bbox[2],
        d.bbox[3],
        d.score,
        d.class as f32,
    ]);
}

fn flat(answers: &[Answer], shape: &AnswerShape) -> Outputs {
    let hw = shape.input_hw;
    let mut out = Outputs {
        rows: vec![0.0; answers.len() * MAX_ROWS * 6],
        ..Outputs::default()
    };
    for (i, answer) in answers.iter().enumerate() {
        let rows = &mut out.rows[i * MAX_ROWS * 6..(i + 1) * MAX_ROWS * 6];
        match answer {
            Answer::Detections(d) => {
                for (j, r) in d.rows.iter().enumerate() {
                    put_row(rows, j, r);
                }
            }
            Answer::Segmented(s) => {
                let plane = hw.0 * hw.1;
                let at = out.masks.len();
                out.masks.resize(at + MAX_MASKS * plane, 0);
                for (j, r) in s.rows.iter().enumerate() {
                    put_row(rows, j, &r.detection);
                    if j < MAX_MASKS {
                        out.masks[at + j * plane..at + (j + 1) * plane].copy_from_slice(&r.mask);
                    }
                }
            }
            Answer::Posed(p) => {
                let (dims, width) = (shape.kpt_dims, shape.extra / shape.kpt_dims);
                let at = out.keypoints.len();
                out.keypoints.resize(at + MAX_ROWS * width * dims, 0.0);
                for (j, r) in p.rows.iter().enumerate() {
                    put_row(rows, j, &r.detection);
                    for (k, kp) in r.keypoints.iter().enumerate() {
                        let to = at + (j * width + k) * dims;
                        out.keypoints[to] = kp.x;
                        out.keypoints[to + 1] = kp.y;
                        if dims == 3 {
                            out.keypoints[to + 2] = kp.visible.unwrap_or(0.0);
                        }
                    }
                }
            }
            other => panic!("a detector, segmenter or pose model, not {other:?}"),
        }
    }
    out
}

fn write(path: &str, values: &[f32]) {
    let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    std::fs::write(path, bytes).expect("an output file");
    eprintln!("wrote {path}");
}

fn write_outputs(prefix: &str, outputs: &Outputs) {
    write(&format!("{prefix}.f32"), &outputs.rows);
    if !outputs.masks.is_empty() {
        std::fs::write(format!("{prefix}.masks.u8"), &outputs.masks).expect("the masks");
    }
    if !outputs.keypoints.is_empty() {
        write(&format!("{prefix}.kpts.f32"), &outputs.keypoints);
    }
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
    let shape = AnswerShape::of(&spec, hw);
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
    let batch: usize = std::env::var("OP_REAL_BATCH")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(8);
    let run = |precision: Precision, name: &str| {
        let mut session = DeviceSession::with_precision(
            &runtime,
            (&store, &ModelId::new(name)),
            files,
            (hw, batch),
            (precision, &TuneTable::new()),
        )
        .expect("a device session");
        let mut rows = Outputs::default();
        let mut fell_back = false;
        for chunk in bytes.chunks(batch * pixels) {
            let b = chunk.len() / pixels;
            let outcome = session.run_at(precision, b, chunk).expect("a batch");
            fell_back |= outcome.fell_back;
            rows.extend(flat(&outcome.answers, &shape));
        }
        eprintln!("{name}: {n} images, fell back to FP32: {fell_back}");
        let alone = session
            .run_at(precision, 1, &bytes[..pixels])
            .expect("one image");
        (rows, flat(&alone.answers, &shape))
    };
    let (rows, alone) = run(Precision::Fp32, "real_fp32");
    write_outputs(&format!("{out}.fp32"), &rows);
    write_outputs(&format!("{out}.fp32b1"), &alone);
    if std::env::var_os("OP_REAL_FP16").is_some_and(|v| v == "1") {
        let (rows16, alone16) = run(Precision::Fp16, "real_fp16");
        write_outputs(&format!("{out}.fp16"), &rows16);
        write_outputs(&format!("{out}.fp16b1"), &alone16);
    }
}
