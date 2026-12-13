//! The FP16 path on the host (card P2.3, the FP16 lowering): the tiny YOLO26 model run in FP16
//! against FP32 on the committed fixtures, the overflow failure (`fp16_non_finite`), and the
//! refusals.

mod common;

use common::{tiny_w8, tiny_w8_dir};
use gpu_nn::net::fp16::Precision;
use gpu_nn::net::host::HostError;
use yolors::arch::lower;
use yolors::exec::{HostSession, RunError};
use yolors::weights;
use yolors::{Answer, Detections};

/// The tiny model; `boost` multiplies one tensor of the weight list (index, factor) to drive an activation
/// past what FP16 holds while FP32 stays finite.
fn session(boost: Option<(usize, f32)>) -> HostSession {
    let (manifest, spec) = tiny_w8();
    let lowered = lower(&spec, (64, 64)).expect("the model lowers");
    let mut loaded = weights::load(&tiny_w8_dir(), &manifest, &lowered.weights).expect("weights");
    if let Some((at, factor)) = boost {
        for v in &mut loaded[at] {
            *v *= factor;
        }
    }
    HostSession::new(&spec, (64, 64), loaded)
        .expect("a session")
        .0
}

fn detections(answers: &[Answer]) -> Vec<&Detections> {
    answers
        .iter()
        .map(|a| match a {
            Answer::Detections(d) => d,
            other => panic!("not a detection answer: {other:?}"),
        })
        .collect()
}

/// A deterministic picture: smooth gradients and blobs, so the detector has structure to react to.
fn picture(batch: usize, seed: u32) -> Vec<u8> {
    let mut state = seed | 1;
    let mut out = Vec::with_capacity(batch * 3 * 64 * 64);
    for _ in 0..batch {
        for plane in 0..3u32 {
            for y in 0..64u32 {
                for x in 0..64u32 {
                    state ^= state << 13;
                    state ^= state >> 17;
                    state ^= state << 5;
                    let base = (x * 3 + y * 2 + plane * 40) % 256;
                    out.push(((base + (state % 24)) % 256) as u8);
                }
            }
        }
    }
    out
}

/// Every FP32 row has an FP16 row of the same class, a score within 2e-3 and a box within 8e-2 of its
/// own, each FP16 row used once: the keep set and the geometry, not the order of near-equal scores
/// (FP16 may swap two rows whose FP32 scores differ in the fifth digit). The bounds are twice the
/// largest difference measured on the fixture (score 1.0e-3, box 3.5e-2 at the tail of the ranking).
fn assert_same_keep_set(what: &str, want: &Detections, got: &Detections) {
    assert_eq!(want.rows.len(), got.rows.len(), "{what}: rows");
    let mut free = vec![true; got.rows.len()];
    for w in &want.rows {
        let at = got.rows.iter().enumerate().position(|(i, g)| {
            free[i]
                && g.class == w.class
                && (g.score - w.score).abs() <= 2e-3
                && g.bbox
                    .iter()
                    .zip(&w.bbox)
                    .all(|(p, q)| (p - q).abs() <= 8e-2)
        });
        let i = at.unwrap_or_else(|| {
            let near: Vec<_> = got
                .rows
                .iter()
                .filter(|g| g.class == w.class)
                .take(6)
                .collect();
            panic!("{what}: no FP16 row matches {w:?}; same class: {near:?}")
        });
        free[i] = false;
    }
}

#[test]
fn the_fp16_answer_keeps_the_fp32_rows_within_the_documented_bound() {
    for (batch, seed) in [(1usize, 7u32), (2, 7), (2, 99)] {
        let input = picture(batch, seed);
        let s = session(None);
        let fp32 = s.run_at(Precision::Fp32, batch, &input).expect("fp32");
        let fp16 = s.run_at(Precision::Fp16, batch, &input).expect("fp16");
        assert_eq!(fp16.precision, Precision::Fp16);
        for (i, (a, b)) in detections(&fp32.answers)
            .into_iter()
            .zip(detections(&fp16.answers))
            .enumerate()
        {
            assert_same_keep_set(&format!("batch {batch} seed {seed} image {i}"), a, b);
        }
    }
}

#[test]
fn an_image_has_the_same_fp16_bits_alone_and_in_a_batch() {
    let two = picture(2, 5);
    let one = &two[..3 * 64 * 64];
    let s = session(None);
    let alone = s.run_at(Precision::Fp16, 1, one).expect("alone");
    let together = s.run_at(Precision::Fp16, 2, &two).expect("together");
    let (a, b) = (detections(&alone.answers), detections(&together.answers));
    assert_eq!(a[0].rows, b[0].rows, "BI-1 through the FP16 path");
}

#[test]
fn an_overflowing_batch_fails_with_fp16_non_finite_and_is_never_rerun() {
    // The stem weights 5,000 times larger pushes a convolution sum past 65504 while FP32 stays finite.
    let s = session(Some((0, 5000.0)));
    let input = picture(1, 3);
    let refused = s
        .run_at(Precision::Fp16, 1, &input)
        .expect_err("no answer from infinities, no FP32 rerun");
    assert!(
        matches!(refused, RunError::Host(HostError::Fp16Overflow)),
        "{refused}"
    );
    assert!(refused.to_string().contains("fp16_non_finite"), "{refused}");
    // The premise: FP32 stays finite on the same input.
    s.run_at(Precision::Fp32, 1, &input).expect("fp32");
}

#[test]
fn a_model_with_a_narrow_convolution_has_no_fp16_form() {
    // The width-0.03125 fixture has convolutions of 2 channels: no tensor-core kernel exists for them.
    let (manifest, spec) = common::tiny();
    let lowered = lower(&spec, (64, 64)).expect("the model lowers");
    let loaded = weights::load(&common::tiny_dir(), &manifest, &lowered.weights).expect("weights");
    let (narrow, _) = HostSession::new(&spec, (64, 64), loaded).expect("a session");
    let error = narrow
        .run_at(Precision::Fp16, 1, &picture(1, 1))
        .expect_err("refused");
    assert!(error.to_string().contains("multiple of 8"), "{error}");
}
