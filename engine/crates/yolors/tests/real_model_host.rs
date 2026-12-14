//! A converted real detector (`model.json` + `model.safetensors`) on the host runner, over a file of planar
//! `uint8` inputs; the rows are written in the files of `real_model_gpu.rs` for the parity gate
//! (`scripts/native_parity/real_compare.py`) to judge. The FP32 emulation of the kernels on the CPU is slow
//! (a 640 x 640 image takes minutes), so this is for a handful of images, and for a model whose kernels are not
//! built yet. Not a pass/fail test of its own: it needs `OP_REAL_MODEL_DIR`, `OP_REAL_INPUT` and `OP_REAL_OUT`
//! (the prefix of the output files); it is `#[ignore]`d and a missing one fails it ("not run: missing input ..."): a run that
//! did nothing is never a pass.
//!
//! `OP_REAL_MODEL_DIR=... OP_REAL_INPUT=... OP_REAL_OUT=/tmp/yolov5s \
//!  cargo test -p yolors --release --test real_model_host -- --ignored --nocapture`
//!
//! Files written: `<out>.fp32.f32` (rows `[n][300][6]`, zero padded) and `<out>.fp32b1.f32` (the first image
//! alone, for batch invariance).

mod common;

use common::{MAX_ROWS, put_row, write_f32};
use yolors::arch::{Spec, lower};
use yolors::exec::HostSession;
use yolors::manifest::Manifest;
use yolors::{Answer, weights};

fn rows_of(answers: &[Answer]) -> Vec<f32> {
    let mut out = vec![0.0; answers.len() * MAX_ROWS * 6];
    for (i, answer) in answers.iter().enumerate() {
        let Answer::Detections(d) = answer else {
            panic!("a detector's answer, got {answer:?}")
        };
        let rows = &mut out[i * MAX_ROWS * 6..(i + 1) * MAX_ROWS * 6];
        for (j, r) in d.rows.iter().enumerate() {
            put_row(rows, j, r);
        }
    }
    out
}

#[test]
#[ignore = "writer: judged by scripts/native_parity/real_compare.py (tier native-parity-real)"]
fn a_real_model_on_the_host_writes_its_rows() {
    let (dir, input, out) = (
        gpu_parity::inputs::required(
            "OP_REAL_MODEL_DIR",
            "a converted model folder (model.json and model.safetensors)",
        ),
        gpu_parity::inputs::required(
            "OP_REAL_INPUT",
            "a file of planar uint8 inputs for the model",
        ),
        gpu_parity::inputs::required("OP_REAL_OUT", "the prefix of the output files to write"),
    );
    let dir = std::path::PathBuf::from(dir);
    let manifest = Manifest::read(&dir).expect("model.json");
    let spec = Spec::from_manifest(&manifest).expect("the architecture");
    let hw = manifest.input_hw().expect("the input size");
    let planned = lower(&spec, hw).expect("lowers").weights;
    let loaded = weights::load(&dir, &manifest, &planned).expect("verified weights");
    let (session, _) = HostSession::new(&spec, hw, loaded).expect("a session");
    let bytes = std::fs::read(input).expect("the input file");
    let pixels = 3 * hw.0 * hw.1;
    assert_eq!(bytes.len() % pixels, 0, "whole images");
    let n = bytes.len() / pixels;
    let answers = session.run(n, &bytes).expect("a batch");
    write_f32(&format!("{out}.fp32.f32"), &rows_of(&answers));
    let alone = session.run(1, &bytes[..pixels]).expect("one image");
    write_f32(&format!("{out}.fp32b1.f32"), &rows_of(&alone));
    eprintln!(
        "{n} images, batch against alone: {}",
        answers[0] == alone[0]
    );
}
