//! A model whose weights are valid FP16 values but whose activations overflow FP16: the session must
//! load (its eager pass runs before the graph capture), flag the overflowed images at the FP16 pass
//! and answer them from the FP32 rerun, never fault. Before the fix the end-to-end head's box-row
//! kernel trapped on the top-k pad id the NaN scores leave (`CUDA_ERROR_LAUNCH_FAILED` at load).
//!
//! The overflow is planted by scaling the first two convolutions until the largest weight of each
//! is 32,000 (still an FP16 value, so `weights::fp16` accepts it).
//!
//! Pending wave run: needs `--features kernels`, `CUDAKIT_REQUIRE_GPU=1`, `OP_REAL_MODEL_DIR` (a
//! converted YOLO26s or YOLO11s) and `OP_REAL_INPUT` (`n * 3 * h * w` planar `uint8` bytes at the
//! manifest's input size); without them it returns at once.
//! `CUDAKIT_REQUIRE_GPU=1 CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 cargo test -p yolors --features kernels --test device_planted_overflow_gpu -- --nocapture`

mod device_support;

use std::path::PathBuf;

use device_support::{Card, card};
use gpu_nn::net::cuda::{Model, PrecisionSessions};
use gpu_nn::net::fp16::Precision;
use gpu_nn::net::tune::{Tiles, TuneTable};
use gpu_runtime::ModelId;
use yolors::arch::{Spec, lower};
use yolors::manifest::Manifest;
use yolors::weights;

const MAX_BATCH: usize = 8;
const PLANTED_MAX: f32 = 32_000.0;

struct Real {
    dir: PathBuf,
    manifest: Manifest,
    spec: Spec,
    hw: (usize, usize),
    source: Vec<u8>,
}

fn real() -> Option<Real> {
    let (Some(dir), Some(input)) = (
        std::env::var_os("OP_REAL_MODEL_DIR"),
        std::env::var_os("OP_REAL_INPUT"),
    ) else {
        eprintln!("skipping: set OP_REAL_MODEL_DIR and OP_REAL_INPUT");
        return None;
    };
    let dir = PathBuf::from(dir);
    let manifest = Manifest::read(&dir).expect("model.json");
    let spec = Spec::from_manifest(&manifest).expect("the architecture");
    let hw = manifest.input_hw().expect("an input size");
    let source = std::fs::read(input).expect("the input file");
    assert!(
        !source.is_empty() && source.len().is_multiple_of(3 * hw.0 * hw.1),
        "whole images of {hw:?}"
    );
    Some(Real {
        dir,
        manifest,
        spec,
        hw,
        source,
    })
}

/// The FP16 session of the real model with its first two convolutions boosted.
fn open_planted(card: &Card, real: &Real) -> PrecisionSessions {
    let lowered = lower(&real.spec, real.hw).expect("lowers");
    let mut host = weights::load(&real.dir, &real.manifest, &lowered.weights).expect("the weights");
    let convs: Vec<usize> = (0..host.len())
        .filter(|&i| host[i].len() >= 256)
        .take(2)
        .collect();
    for i in convs {
        let largest = host[i].iter().fold(0.0f32, |m, v| m.max(v.abs()));
        let boost = PLANTED_MAX / largest;
        eprintln!("planted: {} x{boost}", lowered.weights[i].name);
        for v in &mut host[i] {
            *v *= boost;
        }
    }
    PrecisionSessions::load(
        &card.runtime,
        (&card.store, &ModelId::new("planted_overflow")),
        Model {
            program: &lowered.program,
            labels: lowered.weights.iter().map(|w| w.name.as_str()).collect(),
            weights: host,
        },
        (MAX_BATCH, true, &Tiles(&TuneTable::new())),
    )
    .expect("a session loads even when the activations overflow FP16")
}

#[test]
fn a_model_whose_activations_overflow_fp16_loads_and_is_answered_by_the_fp32_rerun() {
    let Some(real) = real() else { return };
    let Some(card) = card() else { return };
    let mut session = open_planted(&card, &real);
    let image = 3 * real.hw.0 * real.hw.1;
    let batch = 3.min(real.source.len() / image);
    let out = session
        .run_at(Precision::Fp16, batch, &real.source[..batch * image])
        .expect("the batch is answered");
    assert_eq!(out.reran, batch, "every planted image reran in FP32");
    assert!(
        out.rows.iter().all(|v| v.is_finite()),
        "the FP32 rerun's rows are finite"
    );
}
