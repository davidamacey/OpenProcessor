//! Head branches whose hidden width is not a multiple of 8, in FP16: the tensor-core convolution copies its
//! input in 16-byte rows (PTX ISA, `cp.async`: the addresses are aligned to the copy size), so the lowering
//! pads such a map with zero channels (`src/arch/pad.rs`).
//!
//! - the shipped `yolo26s-pose` (17 keypoints, a trunk of `17 * (3 + 2)` = 85 channels) has an FP16 form and lowers
//!   for the card at every batch size it serves;
//! - a detector with 100 classes (a class tower of 100 channels, through a depthwise convolution) does too, and
//!   its answers are the FP32 reference's in FP32 and its own FP32 rows in FP16;
//! - the checkpoint's tensors keep their shapes, and the padding is zeros.

mod common;

use std::path::PathBuf;

use common::same_rows;
use common::wide_tower::{WideTower, noise};
use gpu_nn::net::cuda::launches_fp16;
use gpu_nn::net::fp16::{Fp16Program, Precision};
use gpu_nn::net::tune::{Tiles, TuneTable};
use gpu_nn::net::{ConvKind, Program, Step};
use yolors::arch::{Lowered, Spec, WeightPlan, expected_tensors, lower};
use yolors::exec::HostSession;
use yolors::manifest::Manifest;
use yolors::plan;
use yolors::reference::{Tensor, Weights, forward};
use yolors::weights::layout::relayout;
use yolors::{Answer, weights};

/// The manifest of the shipped pose model, as the installer converts it.
fn pose() -> (Manifest, Spec) {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../frame_engine/tests/fixtures/yolo26_small_pose");
    let manifest = Manifest::read(&dir).expect("model.json");
    let spec = Spec::from_manifest(&manifest).expect("the architecture");
    (manifest, spec)
}

fn laid_out(plan: &[WeightPlan], w: &Weights) -> Vec<Vec<f32>> {
    plan.iter()
        .map(|p| relayout(p, |name| Ok::<_, ()>(w.get(name).data.as_slice())).expect("a tensor"))
        .collect()
}

/// Asserts `lowered` lowers for the card in FP16 at `batches`.
fn lowers_in_fp16(what: &str, lowered: &Lowered, batches: &[usize]) {
    let fp = Fp16Program::new(&lowered.program)
        .unwrap_or_else(|e| panic!("{what} has no FP16 form: {e}"));
    for &batch in batches {
        let arena = plan::arena_fp16(&fp, batch).expect("a plan");
        launches_fp16(&fp, &arena, batch, &Tiles(&TuneTable::new()))
            .unwrap_or_else(|e| panic!("{what} at batch {batch}: {e}"));
    }
}

/// The widths dense convolutions read.
fn dense_inputs(p: &Program) -> Vec<usize> {
    p.steps
        .iter()
        .filter_map(|s| match s {
            Step::Conv(c) if c.kind == ConvKind::Dense => Some(c.src.c),
            _ => None,
        })
        .collect()
}

#[test]
fn the_shipped_pose_model_has_an_fp16_form() {
    let (manifest, spec) = pose();
    let lowered = lower(&spec, manifest.input_hw().expect("the input size")).expect("lowers");
    lowers_in_fp16("yolo26s-pose", &lowered, &[1, 2, 8]);
    assert!(
        dense_inputs(&lowered.program).contains(&88),
        "the 85-channel keypoint trunk is read as 88"
    );
    // the checkpoint is read as it is: the table still names the 85 channels
    let plan = expected_tensors(&spec).expect("the tensors");
    weights::check_manifest(&manifest, &plan).expect("the manifest's own shapes");
    weights::check_manifest(&manifest, &lowered.weights).expect("the manifest's own shapes");
}

#[test]
fn a_class_tower_of_any_width_has_an_fp16_form() {
    for width in [65, 85, 100] {
        let lowered = lower(&WideTower::new(width).spec, (64, 64)).expect("lowers");
        lowers_in_fp16(&format!("a tower of {width}"), &lowered, &[1, 2]);
    }
}

#[test]
fn the_padding_of_a_weight_is_zeros_after_the_checkpoints_values() {
    let WideTower {
        spec, weights: w, ..
    } = WideTower::new(100);
    let lowered = lower(&spec, (64, 64)).expect("lowers");
    let host = laid_out(&lowered.weights, &w);
    let mut padded = 0;
    for ((plan, desc), values) in lowered
        .weights
        .iter()
        .zip(&lowered.program.weights)
        .zip(&host)
    {
        assert_eq!(values.len(), desc.len, "{}", plan.name);
        let tail = &values[values.len() - plan.zero_tail..];
        assert!(tail.iter().all(|v| v.to_bits() == 0), "{}", plan.name);
        if plan.zero_tail > 0 {
            padded += 1;
            assert!(plan.name.contains("one2one_cv3"), "{}", plan.name);
        }
    }
    assert!(padded > 0, "the tower is padded");
}

fn rows_of(answer: &Answer) -> Vec<Vec<f32>> {
    answer
        .detections()
        .expect("a detector's answer")
        .rows
        .iter()
        .map(|r| {
            let mut row = r.bbox.to_vec();
            row.extend([r.score, r.class as f32]);
            row
        })
        .collect()
}

#[test]
fn a_padded_tower_answers_the_reference_and_its_own_fp32_rows_in_fp16() {
    let WideTower {
        spec, weights: w, ..
    } = WideTower::new(100);
    let lowered = lower(&spec, (64, 64)).expect("lowers");
    let batch = 2;
    let image = Tensor::new(
        vec![batch, 3, 64, 64],
        noise(batch * 3 * 64 * 64, 5)
            .map(|v| ((v + 1.0) * 127.5).floor())
            .collect(),
    );
    let input = common::bytes(&image);
    let (session, _) =
        HostSession::new(&spec, (64, 64), laid_out(&lowered.weights, &w)).expect("a session");
    let run = |precision| {
        session
            .run_at(precision, batch, &input)
            .expect("a run")
            .answers
    };
    let (fp32, fp16) = (run(Precision::Fp32), run(Precision::Fp16));
    let want = forward(&spec, &w, &image).rows;
    let (k, width) = (want.shape[1], want.shape[2]);
    for i in 0..batch {
        let reference: Vec<Vec<f32>> = want.data[i * k * width..(i + 1) * k * width]
            .chunks(width)
            .map(<[f32]>::to_vec)
            .collect();
        let got = rows_of(&fp32[i]);
        same_rows(&format!("image {i}"), &got, &reference).expect("the reference's rows");
        // the best rows, clear of the tail of the ranking, where a rounding may swap a row for another
        let half = rows_of(&fp16[i]);
        for row in &got[..got.len() / 2] {
            assert!(
                half.iter().any(|h| h[5].to_bits() == row[5].to_bits()
                    && (h[4] - row[4]).abs() <= 2e-3
                    && h.iter()
                        .zip(row)
                        .take(4)
                        .all(|(a, b)| (a - b).abs() <= 8e-2)),
                "image {i}: no FP16 row matches {row:?}"
            );
        }
    }
}
