//! Time per image of a real SCRFD or ArcFace folder on the card, session variant by session variant
//! (the captured graph at FP32 and at FP16), the variants interleaved round by round so a
//! change of load on the shared card hits each of them alike. A plain `main` (`harness = false`), as the
//! cargo book describes for a benchmark target
//! (<https://doc.rust-lang.org/cargo/reference/cargo-targets.html#the-harness-field>): it prints times and
//! asserts nothing. It needs `OP_REAL_KIND` (`scrfd` or `arcface`), `OP_REAL_MODEL_DIR`, `OP_REAL_HW` (`HxW`)
//! and `CUDAKIT_REQUIRE_GPU=1`, and fails without them. `OP_SPEED_BATCHES` (default `1,8`), `OP_SPEED_ROUNDS`
//! (default 7) and `OP_SPEED_ITERS` (runs per round, default 20) tune it.
//!
//! `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 CUDAKIT_REQUIRE_GPU=1 OP_REAL_KIND=scrfd \
//!  OP_REAL_MODEL_DIR=.. OP_REAL_HW=640x640 cargo bench -p faces_rs --features kernels --bench session_speed`
//!
//! Each run is the whole `DeviceSession::run`: the input upload, the launches or the graph replay and the
//! read back, which is the cost the engine pays per batch. A line per variant and batch: the median, the
//! minimum and the maximum of the rounds, in milliseconds per image.

#[path = "../tests/common/mod.rs"]
mod common;

use std::time::Instant;

use faces_rs::Lowered;
use faces_rs::arcface::{self, ArcfaceSpec};
use faces_rs::exec::DeviceSession;
use faces_rs::manifest::Manifest;
use faces_rs::scrfd::{self, ScrfdSpec};
use faces_rs::weights::{self, Checkpoint};
use gpu_nn::net::fp16::Precision;
use gpu_nn::net::tune::TuneTable;
use gpu_runtime::ModelId;

fn lowered(
    kind: &str,
    manifest: &Manifest,
    dir: &std::path::Path,
    hw: (usize, usize),
) -> (Lowered, Checkpoint) {
    if kind == "scrfd" {
        let spec = ScrfdSpec::from_manifest(manifest).expect("spec");
        let ckpt = weights::read(dir, manifest, &spec.tensors()).expect("weights");
        (scrfd::lower(&spec, hw).expect("lowers"), ckpt)
    } else {
        let spec = ArcfaceSpec::from_manifest(manifest).expect("spec");
        let ckpt = weights::read(dir, manifest, &spec.tensors()).expect("weights");
        (arcface::lower(&spec, hw).expect("lowers"), ckpt)
    }
}

struct Variant {
    name: &'static str,
    session: DeviceSession,
    precision: Precision,
}

fn main() {
    let (kind, dir, hw) = (
        gpu_parity::inputs::required(
            "OP_REAL_KIND",
            "the kind of the model (scrfd, arcface, facemesh, blendshape, det, rec, image or text)",
        ),
        gpu_parity::inputs::required(
            "OP_REAL_MODEL_DIR",
            "a converted model folder (model.json and model.safetensors)",
        ),
        gpu_parity::inputs::required("OP_REAL_HW", "the input size, HxW"),
    );
    gpu_parity::inputs::require_gpu_switch();
    let (h, w) = hw.split_once('x').expect("HxW");
    let hw: (usize, usize) = (h.parse().expect("h"), w.parse().expect("w"));
    let batches: Vec<usize> = gpu_parity::inputs::optional("OP_SPEED_BATCHES")
        .unwrap_or_else(|| "1,8".into())
        .split(',')
        .map(|b| b.parse().expect("a batch size"))
        .collect();
    let rounds: usize =
        gpu_parity::inputs::optional("OP_SPEED_ROUNDS").map_or(7, |v| v.parse().expect("rounds"));
    let iters: usize =
        gpu_parity::inputs::optional("OP_SPEED_ITERS").map_or(20, |v| v.parse().expect("iters"));
    let max_batch = *batches.iter().max().expect("a batch");

    let dir = std::path::PathBuf::from(dir);
    let manifest = Manifest::read(&dir).expect("model.json");
    let card = common::card();
    let (runtime, store) = (&card.runtime, &card.store);

    let mut variants: Vec<Variant> = Vec::new();
    for (name, precision) in variant_list() {
        let (low, ckpt) = lowered(&kind, &manifest, &dir, hw);
        let session = DeviceSession::with_precision(
            runtime,
            (store, &ModelId::new(name)),
            (low, &ckpt),
            max_batch,
            (precision, &TuneTable::new()),
        );
        match session {
            Ok(session) => variants.push(Variant {
                name,
                session,
                precision,
            }),
            Err(e) => eprintln!("{name}: not built: {e}"),
        }
    }

    let pixels = 3 * hw.0 * hw.1;
    let input: Vec<u8> = (0..max_batch * pixels)
        .map(|i| u8::try_from((i * 7 + i / 13) % 251).unwrap_or(0))
        .collect();
    for &batch in &batches {
        let bytes = &input[..batch * pixels];
        let mut samples: Vec<Vec<f64>> = vec![Vec::new(); variants.len()];
        for round in 0..=rounds {
            for (i, v) in variants.iter_mut().enumerate() {
                let started = Instant::now();
                for _ in 0..iters {
                    v.session
                        .run_at(v.precision, batch, bytes)
                        .unwrap_or_else(|e| panic!("{}: {e}", v.name));
                }
                let per_image = started.elapsed().as_secs_f64() * 1e3 / (iters * batch) as f64;
                if round > 0 {
                    samples[i].push(per_image);
                }
            }
        }
        for (v, s) in variants.iter().zip(&mut samples) {
            s.sort_by(f64::total_cmp);
            eprintln!(
                "SPEED {kind} batch {batch} {:<12} median {:.3} ms/img  min {:.3}  max {:.3}  spread {:.1}%",
                v.name,
                s[s.len() / 2],
                s[0],
                s[s.len() - 1],
                (s[s.len() - 1] - s[0]) / s[s.len() / 2] * 100.0
            );
        }
    }
}

fn variant_list() -> Vec<(&'static str, Precision)> {
    vec![
        ("fp32-graph", Precision::Fp32),
        ("fp16-graph", Precision::Fp16),
    ]
}
