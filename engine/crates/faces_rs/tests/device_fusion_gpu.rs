//! Sibling-convolution fusion of the detector on a card (plan 12, F5): the fused program's output rows
//! are the unfused program's to the bit, at batch 1, 8 and 32, in FP32 and (where the program has an
//! FP16 form) FP16.
//!
//! Pending wave run: needs `--features kernels` and `CUDAKIT_REQUIRE_GPU=1`; without the switch it
//! returns at once. `OP_REAL_MODEL_DIR` and `OP_REAL_INPUT` (`n * 3 * h * w` planar `uint8` bytes,
//! `OP_REAL_HW` as `HxW`) add a converted real detector to the tiny fixture.
//! `CUDAKIT_REQUIRE_GPU=1 CUDA_VISIBLE_DEVICES=1 cargo test -p faces_rs --features kernels --test device_fusion_gpu`

mod common;

use std::path::Path;

use common::{Card, Golden, card, fixture};
use faces_rs::Fusion;
use faces_rs::exec::DeviceSession;
use faces_rs::manifest::Manifest;
use faces_rs::scrfd::{ScrfdSpec, lower_with};
use faces_rs::weights;
use gpu_nn::net::fp16::Precision;
use gpu_nn::net::tune::TuneTable;
use gpu_runtime::ModelId;

const BATCHES: [usize; 3] = [1, 8, 32];

fn compare(card: &Card, name: &str, dir: &Path, hw: (usize, usize), source: &[u8]) {
    let manifest = Manifest::read(dir).expect("model.json");
    let spec = ScrfdSpec::from_manifest(&manifest).expect("the spec");
    let ckpt = weights::read(dir, &manifest, &spec.tensors()).expect("weights");
    let image = 3 * hw.0 * hw.1;
    for precision in [Precision::Fp32, Precision::Fp16] {
        let open = |fusion: Fusion, tag: &str| {
            DeviceSession::with_precision(
                &card.runtime,
                (
                    &card.store,
                    &ModelId::new(&format!("{name}_{precision:?}_{tag}")),
                ),
                (lower_with(&spec, hw, fusion).expect("lowers"), &ckpt),
                *BATCHES.last().expect("a batch"),
                (precision, &TuneTable::new()),
            )
        };
        let (mut fused, mut unfused) =
            match (open(Fusion::Siblings, "fused"), open(Fusion::Off, "off")) {
                (Ok(a), Ok(b)) => (a, b),
                (Err(e), _) | (_, Err(e)) if precision == Precision::Fp16 => {
                    eprintln!("{name}: no FP16 form ({e}), FP16 row skipped");
                    continue;
                }
                (Err(e), _) | (_, Err(e)) => panic!("{name}: {e}"),
            };
        for batch in BATCHES {
            let input: Vec<u8> = source
                .chunks(image)
                .cycle()
                .take(batch)
                .flatten()
                .copied()
                .collect();
            let got = fused
                .run_at(precision, batch, &input)
                .expect("fused run")
                .rows;
            let want = unfused
                .run_at(precision, batch, &input)
                .expect("unfused run")
                .rows;
            assert_eq!(got.len(), want.len(), "{name} {precision:?} batch {batch}");
            assert!(
                got.iter()
                    .zip(&want)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "{name} {precision:?} batch {batch}: rows differ"
            );
            eprintln!(
                "{name} {precision:?} batch {batch}: {} values identical",
                got.len()
            );
        }
    }
}

#[test]
#[ignore = "needs a card: scripts/test/gpu_device_tests.sh runs it"]
fn the_fused_rows_are_the_unfused_rows_on_the_tiny_detector() {
    let card = card();
    let dir = fixture("tiny_scrfd");
    let g = Golden::open(&dir);
    let source: Vec<u8> = ["img0", "img1", "img2"]
        .iter()
        .flat_map(|image| g.u8(&format!("{image}/input")))
        .collect();
    compare(&card, "tiny_scrfd", &dir, (64, 64), &source);
}

#[test]
#[ignore = "needs a card, OP_REAL_MODEL_DIR, OP_REAL_INPUT and OP_REAL_HW"]
fn the_fused_rows_are_the_unfused_rows_on_a_real_detector() {
    let (dir, input, hw) = (
        gpu_parity::inputs::required(
            "OP_REAL_MODEL_DIR",
            "a converted model folder (model.json and model.safetensors)",
        ),
        gpu_parity::inputs::required(
            "OP_REAL_INPUT",
            "a file of planar uint8 inputs for the model",
        ),
        gpu_parity::inputs::required("OP_REAL_HW", "the input size, HxW"),
    );
    let card = card();
    let (h, w) = hw.split_once('x').expect("OP_REAL_HW is HxW");
    let hw = (h.parse().expect("a height"), w.parse().expect("a width"));
    let source = std::fs::read(input).expect("the input file");
    compare(&card, "real_scrfd", Path::new(&dir), hw, &source);
}
