use std::f64::consts::{FRAC_PI_2, FRAC_PI_4, FRAC_PI_6, PI};

use bytes::Bytes;

use super::*;
use crate::models::yolo::OUTPUT_ROWS;

/// The photo of the worked cases: 2048 x 1536 into a 1024 input is scale 0.5, 128 pixels of
/// padding above and below and none at the sides.
const PHOTO: (u32, u32) = (2048, 1536);

fn letterbox() -> Letterbox {
    canvas(1024, 114, PHOTO.0, PHOTO.1)
        .expect("a canvas")
        .letterbox
}

/// An `output0` of `shape` holding `values` and then zeros.
fn tensor(shape: [usize; 3], values: &[f32]) -> Vec<OutputTensor> {
    let count: usize = shape.iter().product();
    assert!(values.len() <= count);
    let mut data: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    data.resize(count * 4, 0);
    vec![OutputTensor {
        name: OUTPUT.into(),
        datatype: "FP32".into(),
        shape: shape.iter().map(|d| *d as i64).collect(),
        data: Bytes::from(data),
    }]
}

/// `rows` of an oriented-box model, `cx, cy, w, h, score, class, angle`, padded to 300.
fn answer(rows: &[[f32; 7]]) -> Vec<OutputTensor> {
    tensor([1, OUTPUT_ROWS, 7], rows.as_flattened())
}

fn settled(rows: &[[f32; 7]]) -> Oriented {
    let (w, h) = PHOTO;
    settle(&answer(rows), &letterbox(), w, h).expect("an oriented answer")
}

fn close(got: &[f32], want: &[f64], tolerance: f64) {
    assert_eq!(got.len(), want.len(), "{got:?} against {want:?}");
    for (g, e) in got.iter().zip(want) {
        assert!(
            (f64::from(*g) - e).abs() <= tolerance,
            "{got:?} against {want:?}"
        );
    }
}

fn boxed(w: f64, h: f64, angle: f64) -> Rotated {
    Rotated {
        cx: 100.0,
        cy: 50.0,
        w,
        h,
        angle,
    }
}

fn fp32(t: &Tensor) -> (&[i64], &[f32]) {
    match t {
        Tensor::Fp32 { shape, data } => (shape, data),
        other => panic!("{other:?}"),
    }
}

fn tensor_of<'a>(out: &'a [(&'static str, Tensor)], name: &str) -> &'a Tensor {
    &out.iter().find(|(n, _)| *n == name).expect("named").1
}

#[test]
fn a_box_with_the_shorter_side_first_swaps_its_sides_and_turns_a_quarter() {
    // 0.2 + pi/2 = 1.7708 is below 3pi/4 = 2.3562
    let turned = canonical(boxed(10.0, 30.0, 0.2));
    assert_eq!((turned.w, turned.h), (30.0, 10.0));
    assert!((turned.angle - (0.2 + FRAC_PI_2)).abs() < 1e-12);
    // 1.0 + pi/2 = 2.5708 is past 3pi/4: a half turn back, -0.5708
    let turned = canonical(boxed(10.0, 30.0, 1.0));
    assert_eq!((turned.w, turned.h), (30.0, 10.0));
    assert!((turned.angle - (1.0 - FRAC_PI_2)).abs() < 1e-12);
    // the box is the same four points
    let mut before = corners(&boxed(10.0, 30.0, 1.0)).to_vec();
    let mut after = corners(&turned).to_vec();
    for points in [&mut before, &mut after] {
        points.sort_by(|a, b| a[0].total_cmp(&b[0]));
    }
    for (a, b) in before.iter().zip(&after) {
        assert!((a[0] - b[0]).abs() < 1e-9 && (a[1] - b[1]).abs() < 1e-9);
    }
}

#[test]
fn the_upper_end_of_the_interval_is_the_lower_one() {
    let turned = canonical(boxed(30.0, 10.0, 3.0 * FRAC_PI_4));
    assert!((turned.angle + FRAC_PI_4).abs() < 1e-12, "{}", turned.angle);
    let turned = canonical(boxed(30.0, 10.0, -FRAC_PI_4));
    assert!((turned.angle + FRAC_PI_4).abs() < 1e-12, "{}", turned.angle);
    // just under the upper end stays there
    let turned = canonical(boxed(30.0, 10.0, 3.0 * FRAC_PI_4 - 0.001));
    assert!((turned.angle - (3.0 * FRAC_PI_4 - 0.001)).abs() < 1e-12);
    // a rounding under the lower end: rem_euclid answers the period itself
    let turned = canonical(boxed(30.0, 10.0, (-FRAC_PI_4).next_down()));
    assert!((turned.angle + FRAC_PI_4).abs() < 1e-12, "{}", turned.angle);
    // a turn and a half more
    let turned = canonical(boxed(30.0, 10.0, 0.3 + 3.0 * PI));
    assert!((turned.angle - 0.3).abs() < 1e-12, "{}", turned.angle);
}

#[test]
fn a_square_is_brought_into_the_quarter_around_zero() {
    // pi/3 - pi/2 = -pi/6
    let turned = canonical(boxed(20.0, 20.0, 2.0 * FRAC_PI_6));
    assert!((turned.angle + FRAC_PI_6).abs() < 1e-12, "{}", turned.angle);
    assert_eq!((turned.w, turned.h), (20.0, 20.0));
    let turned = canonical(boxed(20.0, 20.0, FRAC_PI_4));
    assert!((turned.angle + FRAC_PI_4).abs() < 1e-12, "{}", turned.angle);
    // a longer side keeps the same angle out of that quarter
    let turned = canonical(boxed(21.0, 20.0, 2.0 * FRAC_PI_6));
    assert!((turned.angle - 2.0 * FRAC_PI_6).abs() < 1e-12);
}

#[test]
fn a_box_and_its_half_turn_have_the_same_corners_in_the_same_order() {
    // tolerance 1e-9 pixels: f64 sines of an angle and of the angle plus pi
    for (w, h, angle) in [(30.0, 10.0, 0.3), (10.0, 30.0, 1.9), (20.0, 20.0, -0.2)] {
        let one = corners(&canonical(boxed(w, h, angle)));
        let other = corners(&canonical(boxed(w, h, angle + PI)));
        for (a, b) in one.iter().zip(&other) {
            assert!(
                (a[0] - b[0]).abs() < 1e-9 && (a[1] - b[1]).abs() < 1e-9,
                "{one:?} against {other:?}"
            );
        }
    }
}

#[test]
fn the_corner_order_is_ultralytics_xywhr2xyxyxyxy() {
    // c = (100, 50), w = 30, h = 10, angle 0: c+u+v, c+u-v, c-u-v, c-u+v
    assert_eq!(
        corners(&boxed(30.0, 10.0, 0.0)),
        [[115.0, 55.0], [115.0, 45.0], [85.0, 45.0], [85.0, 55.0]]
    );
}

#[test]
fn a_row_comes_back_through_the_letterbox_with_its_angle_unchanged() {
    // atan2(3, 4): cos 0.8, sin 0.6. Canvas centre (512, 512), sides 200 x 100; in the photo the
    // centre is (1024, (512 - 128) / 0.5 = 768) and the sides 400 x 200, so u = (160, 120) and
    // v = (-60, 80).
    let angle = 3.0f32.atan2(4.0);
    let got = settled(&[[512.0, 512.0, 200.0, 100.0, 0.9, 2.0, angle]]);
    let out = outputs(&got, PHOTO.0, PHOTO.1);
    let (shape, data) = fp32(tensor_of(&out, "obb_corners"));
    assert_eq!(shape, [1, 8]);
    close(
        data,
        &[
            1124.0 / 2048.0,
            968.0 / 1536.0,
            1244.0 / 2048.0,
            808.0 / 1536.0,
            924.0 / 2048.0,
            568.0 / 1536.0,
            804.0 / 2048.0,
            728.0 / 1536.0,
        ],
        1e-6,
    );
    let (shape, data) = fp32(tensor_of(&out, "obb_boxes"));
    assert_eq!(shape, [1, 4]);
    close(
        data,
        &[
            804.0 / 2048.0,
            568.0 / 1536.0,
            1244.0 / 2048.0,
            968.0 / 1536.0,
        ],
        1e-6,
    );
    // the crop rectangle is the upright bounds in frame pixels
    assert_eq!(got.detections.rects, [[804, 568, 1244, 968]]);
}

/// The head's own row is not canonical: the corners the settle answers start from the canonical
/// first corner, whichever way round the model wrote the box.
#[test]
fn the_settle_answers_the_corners_from_the_canonical_first_one() {
    // the box of the case above, written with the shorter side first and a quarter turn less, and
    // written half a turn on
    let angle = 3.0f32.atan2(4.0);
    let shorter_first = angle - std::f32::consts::FRAC_PI_2;
    let turned_on = angle + std::f32::consts::PI;
    let got = settled(&[
        [512.0, 512.0, 100.0, 200.0, 0.9, 2.0, shorter_first],
        [512.0, 512.0, 200.0, 100.0, 0.8, 2.0, turned_on],
    ]);
    let out = outputs(&got, PHOTO.0, PHOTO.1);
    let want = [
        1124.0 / 2048.0,
        968.0 / 1536.0,
        1244.0 / 2048.0,
        808.0 / 1536.0,
        924.0 / 2048.0,
        568.0 / 1536.0,
        804.0 / 2048.0,
        728.0 / 1536.0,
    ];
    let (_, data) = fp32(tensor_of(&out, "obb_corners"));
    close(&data[..8], &want, 1e-6);
    close(&data[8..], &want, 1e-6);
}

#[test]
fn the_corners_of_an_axis_aligned_row_are_its_upright_box() {
    let got = settled(&[[512.0, 512.0, 200.0, 100.0, 0.9, 0.0, 0.0]]);
    let out = outputs(&got, PHOTO.0, PHOTO.1);
    let (_, bounds) = fp32(tensor_of(&out, "obb_boxes"));
    let &[x1, y1, x2, y2] = bounds else {
        panic!("{bounds:?}");
    };
    let (_, corners) = fp32(tensor_of(&out, "obb_corners"));
    close(
        corners,
        &[x2, y2, x2, y1, x1, y1, x1, y2].map(f64::from),
        1e-6,
    );
    close(
        bounds,
        &[
            824.0 / 2048.0,
            668.0 / 1536.0,
            1224.0 / 2048.0,
            868.0 / 1536.0,
        ],
        1e-6,
    );
}

#[test]
fn a_box_across_the_edge_keeps_its_corners_outside_and_its_bounds_clamped() {
    // centre x 10 of the canvas, 100 wide: in the photo from -80 to 120
    let got = settled(&[[10.0, 512.0, 100.0, 40.0, 0.8, 1.0, 0.0]]);
    let out = outputs(&got, PHOTO.0, PHOTO.1);
    let (_, corners) = fp32(tensor_of(&out, "obb_corners"));
    close(
        corners,
        &[
            120.0 / 2048.0,
            808.0 / 1536.0,
            120.0 / 2048.0,
            728.0 / 1536.0,
            -80.0 / 2048.0,
            728.0 / 1536.0,
            -80.0 / 2048.0,
            808.0 / 1536.0,
        ],
        1e-6,
    );
    let (_, bounds) = fp32(tensor_of(&out, "obb_boxes"));
    close(
        bounds,
        &[0.0, 728.0 / 1536.0, 120.0 / 2048.0, 808.0 / 1536.0],
        1e-6,
    );
}

#[test]
fn a_box_with_no_area_in_the_photo_is_in_none_of_the_four_outputs() {
    let good = [512.0, 512.0, 200.0, 100.0, 0.5, 4.0, 0.0];
    let got = settled(&[
        // wholly in the padding above the photo (the photo starts at canvas y 128)
        [512.0, 64.0, 100.0, 40.0, 0.9, 1.0, 0.0],
        // a side of zero, turned so its upright bounds would have an area
        [512.0, 512.0, 100.0, 0.0, 0.9, 1.0, 0.5],
        [512.0, 512.0, 0.0, 100.0, 0.9, 1.0, 0.5],
        good,
    ]);
    let out = outputs(&got, PHOTO.0, PHOTO.1);
    assert_eq!(fp32(tensor_of(&out, "obb_corners")).0, [1, 8]);
    assert_eq!(fp32(tensor_of(&out, "obb_boxes")).0, [1, 4]);
    assert_eq!(
        fp32(tensor_of(&out, "obb_scores")),
        (&[1i64][..], &[0.5f32][..])
    );
    assert_eq!(
        tensor_of(&out, "obb_classes"),
        &Tensor::Int32 {
            shape: vec![1],
            data: vec![4]
        }
    );
}

#[test]
fn a_sliver_the_api_would_round_to_nothing_is_dropped() {
    // canvas x 0 is the photo's left edge. A box of 2 canvas pixels around x = -1 + d reaches d
    // canvas pixels in, 2d photo pixels, a share 2d / 2048 of the width.
    let row = |d: f32| [d - 1.0, 512.0, 2.0, 40.0, 0.9, 1.0, 0.0];
    // d = 0.001: a share of 9.8e-7, below 2e-6
    assert!(settled(&[row(0.001)]).corners.is_empty());
    // d = 0.01: a share of 9.8e-6
    assert_eq!(settled(&[row(0.01)]).corners.len(), 1);
}

#[test]
fn two_rows_of_one_box_both_come_out_in_the_models_order() {
    let row = |score: f32, class: f32| [512.0, 512.0, 200.0, 100.0, score, class, 0.3];
    let got = settled(&[row(0.5, 9.0), row(0.4, 10.0)]);
    let out = outputs(&got, PHOTO.0, PHOTO.1);
    assert_eq!(fp32(tensor_of(&out, "obb_scores")).1, [0.5, 0.4]);
    assert_eq!(
        tensor_of(&out, "obb_classes"),
        &Tensor::Int32 {
            shape: vec![2],
            data: vec![9, 10]
        }
    );
    let (shape, boxes) = fp32(tensor_of(&out, "obb_boxes"));
    assert_eq!(shape, [2, 4]);
    assert_eq!(boxes[..4], boxes[4..]);
    let (shape, corners) = fp32(tensor_of(&out, "obb_corners"));
    assert_eq!(shape, [2, 8]);
    assert_eq!(corners[..8], corners[8..]);
    // and each row has a crop rectangle of its own
    assert_eq!(got.detections.rects.len(), 2);
    assert_eq!(got.detections.rects[0], got.detections.rects[1]);
}

#[test]
fn a_row_with_a_value_that_is_not_finite_or_no_score_is_dropped() {
    let good = [512.0f32, 512.0, 200.0, 100.0, 0.5, 4.0, 0.3];
    let mut rows = Vec::new();
    for column in 0..7 {
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut row = good;
            row[4] = 0.9;
            row[column] = bad;
            rows.push(row);
        }
    }
    let mut unscored = good;
    unscored[4] = 0.0;
    rows.push(unscored);
    rows.push(good);
    let got = settled(&rows);
    assert_eq!(got.detections.scores, [0.5]);
    assert_eq!(got.detections.classes, [4]);
    assert!(
        got.corners
            .as_flattened()
            .as_flattened()
            .iter()
            .all(|v| v.is_finite())
    );
}

#[test]
fn the_boxes_are_at_most_the_first_batch_of_rows() {
    let good = [512.0f32, 512.0, 200.0, 100.0, 0.5, 4.0, 0.3];
    // two batches of 300 rows, every one a box
    let values: Vec<f32> = good
        .iter()
        .copied()
        .cycle()
        .take(2 * OUTPUT_ROWS * 7)
        .collect();
    let (w, h) = PHOTO;
    let got = settle(&tensor([2, OUTPUT_ROWS, 7], &values), &letterbox(), w, h).expect("an answer");
    assert_eq!(got.detections.rects.len(), OUTPUT_ROWS);
    assert_eq!(got.corners.len(), OUTPUT_ROWS);
}

#[test]
fn another_models_answer_is_refused_naming_the_width() {
    let (w, h) = PHOTO;
    let lb = letterbox();
    for width in [6usize, 9] {
        let refused = settle(&tensor([1, OUTPUT_ROWS, width], &[]), &lb, w, h);
        let why = refused.expect_err("another width");
        assert!(why.contains(&format!("{width} values")), "{why}");
    }
    let mut cut_short = answer(&[]);
    cut_short[0].data.truncate(100);
    assert!(settle(&cut_short, &lb, w, h).is_err());
    let mut flat = answer(&[]);
    flat[0].shape = vec![OUTPUT_ROWS as i64, 7];
    assert!(settle(&flat, &lb, w, h).is_err(), "rank 2");
    assert!(settle(&[], &lb, w, h).is_err(), "no output0");
}

#[test]
fn nothing_found_is_empty_tensors_of_the_right_widths() {
    let out = outputs(&settled(&[]), PHOTO.0, PHOTO.1);
    let names: Vec<&str> = out.iter().map(|(n, _)| *n).collect();
    assert_eq!(
        names,
        ["obb_corners", "obb_boxes", "obb_scores", "obb_classes"]
    );
    assert_eq!(
        fp32(tensor_of(&out, "obb_corners")),
        (&[0i64, 8][..], &[][..])
    );
    assert_eq!(
        fp32(tensor_of(&out, "obb_boxes")),
        (&[0i64, 4][..], &[][..])
    );
}
