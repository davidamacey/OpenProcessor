//! FP16 weights from the FP32 file: only dense convolution weights convert, padding stays zero
//! and a multiple of 8 wide, the rounding error is the format's, and a weight FP16 cannot hold is
//! refused by name.

mod common;

use common::{tiny, tiny_dir};
use half::f16;
use yolors::arch::{WeightLayout, lower};
use yolors::weights::fp16::{HalfError, Stored, to_fp16};
use yolors::weights::{self};

fn loaded() -> (Vec<yolors::arch::WeightPlan>, Vec<Vec<f32>>) {
    let (manifest, spec) = tiny();
    let lowered = lower(&spec, (64, 64)).expect("the model lowers");
    let host = weights::load(&tiny_dir(), &manifest, &lowered.weights).expect("verified weights");
    (lowered.weights, host)
}

#[test]
fn only_dense_weights_become_fp16_and_the_rest_is_untouched() {
    let (plan, host) = loaded();
    let stored = to_fp16(&plan, host.clone()).expect("converts");
    let mut dense = 0;
    for ((w, s), original) in plan.iter().zip(&stored).zip(&host) {
        match (w.layout, s) {
            (WeightLayout::Dense { .. }, Stored::F16(bits)) => {
                dense += 1;
                assert_eq!(bits.len(), original.len(), "{}", w.name);
            }
            (WeightLayout::Dense { .. }, _) => panic!("{} stayed FP32", w.name),
            (_, Stored::F32(values)) => assert_eq!(values, original, "{}", w.name),
            (_, Stored::F16(_)) => panic!("{} became FP16", w.name),
        }
    }
    assert!(dense > 10, "the tiny model has many dense convolutions");
}

#[test]
fn padding_is_zero_and_the_stride_is_a_multiple_of_eight() {
    let (plan, host) = loaded();
    let stored = to_fp16(&plan, host).expect("converts");
    for (w, s) in plan.iter().zip(&stored) {
        if let (WeightLayout::Dense { wc }, Stored::F16(bits)) = (w.layout, s) {
            assert_eq!(wc % 8, 0, "{}", w.name);
            let c_in = w.shape[1];
            for (i, b) in bits.iter().enumerate() {
                if i % wc >= c_in {
                    assert_eq!(*b, 0, "{}: padding element {i}", w.name);
                }
            }
        }
    }
}

#[test]
fn the_rounding_error_is_half_a_unit_in_the_last_place() {
    let (plan, host) = loaded();
    let stored = to_fp16(&plan, host.clone()).expect("converts");
    for ((w, s), original) in plan.iter().zip(&stored).zip(&host) {
        if let Stored::F16(bits) = s {
            for (b, v) in bits.iter().zip(original) {
                let back = f16::from_bits(*b).to_f32();
                // Normal range: relative 2^-11; below it the absolute step of the subnormals.
                assert!(
                    (back - v).abs() <= v.abs() * 2f32.powi(-11) + 2f32.powi(-25),
                    "{}: {v} became {back}",
                    w.name
                );
            }
        }
    }
}

#[test]
fn a_weight_fp16_cannot_hold_is_refused_by_name() {
    let (plan, mut host) = loaded();
    let at = plan
        .iter()
        .position(|w| matches!(w.layout, WeightLayout::Dense { .. }))
        .expect("a dense weight");
    host[at][3] = 70_000.0;
    match to_fp16(&plan, host) {
        Err(HalfError::OutOfRange { name, index, value }) => {
            assert_eq!(
                (name.as_str(), index, value),
                (plan[at].name.as_str(), 3, 70_000.0)
            );
        }
        other => panic!("expected a refusal, got {other:?}"),
    }
}

#[test]
fn a_list_of_the_wrong_length_is_refused() {
    let (plan, mut host) = loaded();
    host.pop();
    assert!(matches!(to_fp16(&plan, host), Err(HalfError::Count { .. })));
}
