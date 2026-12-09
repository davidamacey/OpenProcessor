//! The FP32 host reference against ONNX Runtime on the tiny networks, at every stage the converter
//! names, on every committed input (several shapes each; the recogniser's widths include an odd
//! one that shows the pool's flooring).

mod common;

use std::collections::BTreeMap;

use common::{Golden, error, image, stage, tiny_det, tiny_rec};
use ppocr_rs::reference::{det_forward, rec_forward};
use ppocr_rs::tensors::det_tensors;
use ppocr_rs::weights::Checkpoint;

const RTOL: f32 = 1e-4;

#[test]
fn the_detector_reference_reproduces_onnx_runtime_at_every_stage_of_every_input() {
    let (_, spec, ckpt) = tiny_det();
    let golden = Golden::open("tiny_det");
    let mut stages_seen = 0;
    for case in ["a0", "a1", "b0", "c0"] {
        let (planes, hw) = golden.input(case);
        let got = det_forward(&spec, &ckpt, &image(&planes, hw, &spec.input)).expect("a forward");
        for name in golden.stage_names(case) {
            let (want, _) = golden.f32(&format!("{case}/{name}"));
            let e = error(stage(&got, &name), &want);
            assert!(e < RTOL, "{case}/{name}: relative error {e}");
            stages_seen += 1;
        }
    }
    // stem, pre, 7 blocks, 3 fpn, 4 lk, 3 bottom, 4 refine, 4 asf, joined, map: 29 per input.
    assert_eq!(stages_seen, 4 * 29);
}

#[test]
fn the_recogniser_reference_reproduces_onnx_runtime_at_every_stage_of_every_input() {
    let (_, spec, ckpt) = tiny_rec();
    let golden = Golden::open("tiny_rec");
    let mut stages_seen = 0;
    for case in ["a0", "a1", "b0", "c0"] {
        let (planes, hw) = golden.input(case);
        let got = rec_forward(&spec, &ckpt, &image(&planes, hw, &spec.input)).expect("a forward");
        for name in golden.stage_names(case) {
            let (want, _) = golden.f32(&format!("{case}/{name}"));
            let e = error(stage(&got, &name), &want);
            assert!(e < RTOL, "{case}/{name}: relative error {e}");
            stages_seen += 1;
        }
    }
    assert!(stages_seen >= 4 * 14, "{stages_seen} stages compared");
}

#[test]
fn the_reference_reads_a_wrong_weight_as_a_wrong_answer() {
    // A planted defect must move the answer well past the tolerance, or the tests above prove nothing.
    let (_, spec, ckpt) = tiny_det();
    let golden = Golden::open("tiny_det");
    let (planes, hw) = golden.input("a0");
    let (want, _) = golden.f32("a0/map");
    let clean = det_forward(&spec, &ckpt, &image(&planes, hw, &spec.input)).expect("a forward");
    assert!(error(stage(&clean, "map"), &want) < RTOL);
    let planted: BTreeMap<String, Vec<f32>> = det_tensors(&spec)
        .into_iter()
        .map(|plan| {
            let mut values = ckpt.get(&plan.name).expect("a tensor").to_vec();
            if plan.name == "head.up2.weight" {
                values[0] += 0.5;
            }
            (plan.name, values)
        })
        .collect();
    let bad = det_forward(
        &spec,
        &Checkpoint::from_tensors(planted),
        &image(&planes, hw, &spec.input),
    )
    .expect("a forward");
    assert!(error(stage(&bad, "map"), &want) > 10.0 * RTOL);
}
