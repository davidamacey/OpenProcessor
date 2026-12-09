//! A converted real SCRFD or ArcFace folder on the card over a file of planar `uint8` inputs; the
//! outputs are written for the parity gate to judge against ONNX Runtime off the card. Not a
//! pass/fail test: it skips unless `OP_REAL_KIND` (`scrfd` or `arcface`), `OP_REAL_MODEL_DIR`,
//! `OP_REAL_INPUT` (`n * 3 * h * w` bytes), `OP_REAL_HW` (`HxW`), `OP_REAL_OUT` and
//! `CUDAKIT_REQUIRE_GPU=1` are set; `OP_REAL_PRECISION` (`fp32`, the default, or `fp16`) picks the session.
//!
//! Files written: `<out>.b8.f32` (batch of 8 per run: SCRFD per image and level `scores`, `boxes`,
//! `points`; ArcFace the embeddings) and `<out>.b1.f32` (every image alone, for batch invariance).

mod common;

use faces_rs::arcface::{self, ArcfaceSpec};
use faces_rs::exec::DeviceSession;
use faces_rs::manifest::Manifest;
use faces_rs::scrfd::{self, Heads, ScrfdSpec};
use faces_rs::weights::{self, Checkpoint};
use gpu_nn::net::fp16::Precision;
use gpu_nn::net::tune::TuneTable;
use gpu_runtime::ModelId;

fn write(path: String, values: &[f32]) {
    let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    std::fs::write(&path, bytes).expect("an output file");
    eprintln!("wrote {path} ({} values)", values.len());
}

#[test]
fn a_real_face_model_on_the_card_writes_its_outputs() {
    let var = |k: &str| std::env::var(k).ok();
    let (Some(kind), Some(dir), Some(input), Some(hw), Some(out)) = (
        var("OP_REAL_KIND"),
        var("OP_REAL_MODEL_DIR"),
        var("OP_REAL_INPUT"),
        var("OP_REAL_HW"),
        var("OP_REAL_OUT"),
    ) else {
        eprintln!(
            "skipping: set OP_REAL_KIND, OP_REAL_MODEL_DIR, OP_REAL_INPUT, OP_REAL_HW, OP_REAL_OUT"
        );
        return;
    };
    if var("CUDAKIT_REQUIRE_GPU").is_none_or(|v| v != "1") {
        eprintln!("skipping: set CUDAKIT_REQUIRE_GPU=1 to run GPU tests");
        return;
    }
    let (h, w) = hw.split_once('x').expect("HxW");
    let hw: (usize, usize) = (h.parse().expect("h"), w.parse().expect("w"));
    let dir = std::path::PathBuf::from(dir);
    let manifest = Manifest::read(&dir).expect("model.json");
    let bytes = std::fs::read(input).expect("the input file");
    let pixels = 3 * hw.0 * hw.1;
    let n = bytes.len() / pixels;
    assert_eq!(bytes.len(), n * pixels, "whole images");

    let card = common::card().expect("CUDAKIT_REQUIRE_GPU=1 is set above");
    let (runtime, store) = (&card.runtime, &card.store);
    let batch = 8usize;
    let lowered_and_ckpt = |kind: &str| -> (faces_rs::Lowered, Checkpoint, Option<ScrfdSpec>) {
        if kind == "scrfd" {
            let spec = ScrfdSpec::from_manifest(&manifest).expect("spec");
            let ckpt = weights::read(&dir, &manifest, &spec.tensors()).expect("weights");
            (scrfd::lower(&spec, hw).expect("lowers"), ckpt, Some(spec))
        } else {
            let spec = ArcfaceSpec::from_manifest(&manifest).expect("spec");
            let ckpt = weights::read(&dir, &manifest, &spec.tensors()).expect("weights");
            (arcface::lower(&spec, hw).expect("lowers"), ckpt, None)
        }
    };
    let (lowered, ckpt, scrfd_spec) = lowered_and_ckpt(&kind);
    let precision = match var("OP_REAL_PRECISION").as_deref() {
        None | Some("fp32") => Precision::Fp32,
        Some("fp16") => Precision::Fp16,
        Some(other) => panic!("OP_REAL_PRECISION={other}: fp32 or fp16"),
    };
    let mut session = DeviceSession::with_precision(
        runtime,
        (store, &ModelId::new("real_face")),
        (lowered, &ckpt),
        batch,
        (precision, &TuneTable::new()),
    )
    .expect("a device session");
    let flatten = |rows: &[f32], b: usize| -> Vec<f32> {
        match &scrfd_spec {
            None => rows.to_vec(),
            Some(spec) => Heads::split(spec, hw, rows, b)
                .iter()
                .flat_map(|image| {
                    image.levels.iter().flat_map(|l| {
                        l.scores
                            .iter()
                            .chain(&l.boxes)
                            .chain(&l.points)
                            .copied()
                            .collect::<Vec<_>>()
                    })
                })
                .collect(),
        }
    };
    let mut fell_back = 0usize;
    let mut all = Vec::new();
    for chunk in bytes.chunks(batch * pixels) {
        let b = chunk.len() / pixels;
        let out = session.run_at(precision, b, chunk).expect("a batch");
        fell_back += usize::from(out.fell_back);
        all.extend(flatten(&out.rows, b));
    }
    write(format!("{out}.b8.f32"), &all);
    let mut alone = Vec::new();
    for image in bytes.chunks(pixels) {
        let out = session.run_at(precision, 1, image).expect("one image");
        fell_back += usize::from(out.fell_back);
        alone.extend(flatten(&out.rows, 1));
    }
    write(format!("{out}.b1.f32"), &alone);
    eprintln!(
        "{kind} {}: {n} images, batch 8 and alone identical: {}, batches rerun in FP32: {fell_back}",
        precision.name(),
        all == alone
    );
}
