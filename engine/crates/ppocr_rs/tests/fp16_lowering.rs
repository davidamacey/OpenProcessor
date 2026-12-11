//! The FP16 form of the lowering (`lower_det_at` and `lower_rec_at` at `Precision::Fp16`), on any
//! machine: the one difference from the FP32 program is the normalised input map, padded from three
//! to eight channels (zero channels, so the first convolution reads zeros from them), because a
//! tensor-core convolution reads whole 16-byte rows. On the host runner the padded program answers
//! the bits of the FP32 one (adding exact zeros changes no sum); the weights it reads are the same
//! tensors; the FP32 lowering is untouched.

mod common;

use common::{Golden, tiny_det, tiny_rec};
use gpu_nn::net::fp16::Precision;
use ppocr_rs::exec::HostSession;
use ppocr_rs::graph::{FP16_INPUT_CHANNELS, lower_det, lower_det_at, lower_rec, lower_rec_at};
use ppocr_rs::weights::Recipe;

fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|v| v.to_bits()).collect()
}

/// The tensors a program reads, in order, as the checkpoint names them.
fn tensors(weights: &[ppocr_rs::weights::WeightPlan]) -> Vec<String> {
    weights
        .iter()
        .filter_map(|w| match &w.source {
            Recipe::Plain(name)
            | Recipe::DenseTaps { name, .. }
            | Recipe::EndPadded2To3 { name, .. }
            | Recipe::DepthwiseTaps { name, .. }
            | Recipe::TransposedPhases { name, .. }
            | Recipe::Repeated { name, .. }
            | Recipe::PaddedRows { name, .. } => Some(name.clone()),
            _ => None,
        })
        .collect()
}

#[test]
fn the_fp32_lowering_is_the_one_before_the_precision_parameter() {
    let (_, det, _) = tiny_det();
    assert_eq!(
        lower_det_at(&det, (64, 96), Precision::Fp32).expect("a bucket"),
        lower_det(&det, (64, 96)).expect("a bucket")
    );
    let (_, rec, _) = tiny_rec();
    assert_eq!(
        lower_rec_at(&rec, 72, Precision::Fp32).expect("a bucket"),
        lower_rec(&rec, 72).expect("a bucket")
    );
}

#[test]
fn the_fp16_programs_pad_only_the_input_map_and_read_the_same_tensors() {
    let (_, det, _) = tiny_det();
    let (_, rec, _) = tiny_rec();
    for (wide, narrow) in [
        (
            lower_det_at(&det, (64, 96), Precision::Fp16).expect("a bucket"),
            lower_det(&det, (64, 96)).expect("a bucket"),
        ),
        (
            lower_rec_at(&rec, 72, Precision::Fp16).expect("a bucket"),
            lower_rec(&rec, 72).expect("a bucket"),
        ),
    ] {
        wide.program.validate().expect("a valid program");
        assert_eq!(wide.program.steps.len(), narrow.program.steps.len());
        assert_eq!(wide.program.buffers[0].c, FP16_INPUT_CHANNELS);
        assert_eq!(narrow.program.buffers[0].c, 3);
        assert_eq!(wide.program.buffers[1..], narrow.program.buffers[1..]);
        assert_eq!(tensors(&wide.weights), tensors(&narrow.weights));
        assert!(wide.stages.keys().eq(narrow.stages.keys()));
    }
}

#[test]
fn the_padded_programs_answer_the_bits_of_the_unpadded_ones_on_the_host() {
    let (_, det, ckpt) = tiny_det();
    let golden = Golden::open("tiny_det");
    for case in ["a0", "b0"] {
        let (planes, hw) = golden.input(case);
        let a = HostSession::new(lower_det(&det, hw).expect("a bucket"), &ckpt).expect("a session");
        let b = HostSession::new(
            lower_det_at(&det, hw, Precision::Fp16).expect("a bucket"),
            &ckpt,
        )
        .expect("a session");
        assert_eq!(
            bits(&a.run(1, &planes).expect("a run")),
            bits(&b.run(1, &planes).expect("a run")),
            "detector {case}"
        );
    }
    let (_, rec, ckpt) = tiny_rec();
    let golden = Golden::open("tiny_rec");
    for case in ["a0", "b0"] {
        let (planes, hw) = golden.input(case);
        let a =
            HostSession::new(lower_rec(&rec, hw.1).expect("a bucket"), &ckpt).expect("a session");
        let b = HostSession::new(
            lower_rec_at(&rec, hw.1, Precision::Fp16).expect("a bucket"),
            &ckpt,
        )
        .expect("a session");
        assert_eq!(
            bits(&a.run(1, &planes).expect("a run")),
            bits(&b.run(1, &planes).expect("a run")),
            "recogniser {case}"
        );
    }
}
