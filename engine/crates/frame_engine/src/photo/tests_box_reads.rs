//! What the tests of the box model branches (`tests_obb.rs`, `tests_pose.rs`) read from an
//! answer and from the fake: one FP32 output, a tolerant comparison and the rectangles cut.

use super::*;

/// Shape and values of the FP32 output `name`.
pub(super) fn floats(a: &PhotoAnswer, name: &str) -> (Vec<i64>, Vec<f32>) {
    match output(a, name).unwrap_or_else(|| panic!("no output {name}")) {
        Tensor::Fp32 { shape, data } => (shape.clone(), data.clone()),
        other => panic!("{name} is not FP32: {other:?}"),
    }
}

pub(super) fn close(got: &[f32], want: &[f64], what: &str) {
    assert_eq!(got.len(), want.len(), "{what}: {got:?}");
    for (g, w) in got.iter().zip(want) {
        assert!(
            (f64::from(*g) - w).abs() < 1e-5,
            "{what}: {got:?} against {want:?}"
        );
    }
}

/// The rectangles the fake was asked to cut, in order.
pub(super) fn cut_rects(b: &Bed) -> Vec<[i64; 4]> {
    b.fake
        .events()
        .into_iter()
        .filter_map(|e| match e {
            Event::Crop(r) => Some(r),
            _ => None,
        })
        .collect()
}
