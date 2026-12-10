use bytes::Bytes;

use super::*;
use crate::geometry::letterbox_geometry;

/// `output0` of a fused detector: `rows` then zero rows up to 300.
fn answer(rows: &[[f32; 6]]) -> Vec<OutputTensor> {
    let mut data = Vec::new();
    for r in rows
        .iter()
        .chain(std::iter::repeat_n(&[0.0; 6], 300 - rows.len()))
    {
        data.extend(r.iter().flat_map(|v| v.to_le_bytes()));
    }
    vec![OutputTensor {
        name: OUTPUT.into(),
        datatype: "FP32".into(),
        shape: vec![1, 300, 6],
        data: Bytes::from(data),
    }]
}

const ROWS: [[f32; 6]; 3] = [
    [101.37, 133.71, 300.5, 401.25, 0.91, 2.0],
    [-20.25, 70.0, 30.5, 90.0, 0.5, 7.9],
    [600.0, 500.0, 700.0, 600.0, 0.25, 16.0],
];

#[test]
fn the_canvas_is_the_letterbox_on_the_fill() {
    let c = canvas(640, 114, 1000, 750).expect("canvas");
    assert_eq!(c.input.shape, [1, 3, 640, 640]);
    assert_eq!(c.input.bytes(), 3 * 640 * 640);
    assert_eq!(c.fill, 114);
    assert_eq!(c.resample.size, [640, 480]);
    assert_eq!(c.resample.dst_offset, 80 * 640, "80 rows of margin above");
    assert_eq!((c.resample.plane, c.resample.row_stride), (640 * 640, 640));
    assert!(c.resample.extent().expect("extent") <= c.input.bytes());
}

#[test]
fn a_rect_canvas_is_the_letterbox_of_its_own_two_sides() {
    // a 1920 x 1080 frame in 640 x 384: 640 x 360 with 12 rows of margin above and below
    let c = canvas_rect(640, 384, 114, 1920, 1080).expect("canvas");
    assert_eq!(c.input.shape, [1, 3, 384, 640]);
    assert_eq!(c.input.bytes(), 3 * 640 * 384);
    assert_eq!(c.resample.size, [640, 360]);
    assert_eq!(c.resample.dst_offset, 12 * 640);
    assert_eq!((c.resample.plane, c.resample.row_stride), (640 * 384, 640));
    assert!(c.resample.extent().expect("extent") <= c.input.bytes());
    // 1080 x 1920 in 384 x 640: 360 x 640 with 12 columns of margin left and right
    let t = canvas_rect(384, 640, 114, 1080, 1920).expect("canvas");
    assert_eq!(t.input.shape, [1, 3, 640, 384]);
    assert_eq!(t.resample.size, [360, 640]);
    assert_eq!(t.resample.dst_offset, 12);
    assert_eq!((t.resample.plane, t.resample.row_stride), (640 * 384, 384));
    assert!(t.resample.extent().expect("extent") <= t.input.bytes());
    // a square canvas through the rect form is the square form
    assert_eq!(
        canvas_rect(640, 640, 114, 1000, 750).expect("canvas"),
        canvas(640, 114, 1000, 750).expect("canvas")
    );
}

#[test]
fn a_rect_settle_maps_the_boxes_back_through_the_rect_letterbox() {
    let c = canvas_rect(640, 384, 114, 1920, 1080).expect("canvas");
    // frame box (300, 200)-(900, 700) lands at x * 1/3, y * 1/3 + 12 in the canvas
    let row = [[
        100.0,
        (12.0 + 200.0 / 3.0) as f32,
        300.0,
        (12.0 + 700.0 / 3.0) as f32,
        0.8,
        1.0,
    ]];
    let d = settle(&answer(&row), &c.letterbox, 1920, 1080).expect("settle");
    let got = d.frame_boxes();
    for (g, w) in got[0].iter().zip([300.0, 200.0, 900.0, 700.0]) {
        assert!((g - w).abs() < 1e-3, "{got:?}");
    }
    assert_eq!(d.rects, [[300, 200, 900, 700]]);
}

#[test]
fn the_settle_keeps_rows_with_a_score_and_maps_them_to_the_frame_as_python_does() {
    let lb = letterbox_geometry(1000, 750, 640).expect("geometry");
    let d = settle(&answer(&ROWS), &lb, 1000, 750).expect("settle");
    // Python: crop_rect(undo_letterbox(tuple(box), ...)) of the same float32 rows, numpy 2.5.4
    assert_eq!(
        d.rects,
        [[158, 84, 470, 502], [0, 0, 48, 16], [938, 656, 1000, 750]]
    );
    assert_eq!(d.classes, [2, 7, 16], "astype(np.int32) truncates 7.9");
    assert_eq!(d.scores, [0.91, 0.5, 0.25]);
    assert_eq!(d.boxes[0], [101.37, 133.71, 300.5, 401.25]);
    let none = settle(&answer(&[]), &lb, 1000, 750).expect("settle");
    assert!(none.boxes.is_empty() && none.rects.is_empty());
    let out = outputs(&none, &[]);
    assert_eq!(
        out[1],
        (
            "det_boxes",
            Tensor::Fp32 {
                shape: vec![0, 4],
                data: vec![]
            }
        ),
        "an empty answer is (0, 4)"
    );
    assert_eq!(
        out[0].1,
        Tensor::Fp64 {
            shape: vec![3],
            data: vec![0.64, 0.0, 80.0]
        }
    );
}

#[test]
fn a_malformed_answer_is_an_error_not_a_detection() {
    let lb = letterbox_geometry(100, 100, 640).expect("geometry");
    let mut bad = answer(&ROWS);
    bad[0].shape = vec![1, 360, 5];
    assert!(settle(&bad, &lb, 100, 100).is_err());
    let mut flat = answer(&ROWS);
    flat[0].shape = vec![1800];
    assert!(settle(&flat, &lb, 100, 100).is_err());
}

#[test]
fn blur_sums_are_the_frame_then_each_detection_with_empty_ones_zero() {
    let lb = letterbox_geometry(1000, 750, 640).expect("geometry");
    let mut d = settle(&answer(&ROWS), &lb, 1000, 750).expect("settle");
    // a fourth detection entirely left of the frame: its clamped rectangle is empty
    d.boxes.push([-50.0, 100.0, -10.0, 200.0]);
    let (summed, clamped) = blur_rects(&d, 1000, 750);
    assert_eq!(
        summed,
        [
            [0, 0, 1000, 750],
            [158, 84, 470, 502],
            [0, 0, 48, 16],
            [938, 656, 1000, 750]
        ]
    );
    assert_eq!(clamped[3], None);
    let sums = [[1, 2], [3, 4], [5, 6], [7, 8]];
    let t = blur_sums(1000, 750, &clamped, &sums).expect("sums");
    assert_eq!(
        t,
        Tensor::Int64 {
            shape: vec![5, 3],
            data: vec![
                750_000,
                1,
                2,
                312 * 418,
                3,
                4,
                48 * 16,
                5,
                6,
                62 * 94,
                7,
                8,
                0,
                0,
                0
            ]
        }
    );
    assert!(blur_sums(1000, 750, &clamped, &sums[..3]).is_err());
}

fn found(input: u32, rows: &[[f32; 6]]) -> Detections {
    let lb = letterbox_geometry(1000, 750, i64::from(input)).expect("geometry");
    settle(&answer(rows), &lb, 1000, 750).expect("settle")
}

fn tensor(out: &[(&'static str, Tensor)], name: &str) -> Tensor {
    out.iter()
        .find(|(n, _)| *n == name)
        .map_or_else(|| panic!("no output {name}"), |(_, t)| t.clone())
}

#[test]
fn a_one_detector_answer_has_zero_sources_one_letterbox_row_and_no_errors() {
    let d = found(640, &ROWS);
    let out = outputs(&d, &[]);
    assert_eq!(
        tensor(&out, "det_source"),
        Tensor::Int32 {
            shape: vec![3],
            data: vec![0, 0, 0]
        }
    );
    assert_eq!(
        tensor(&out, "det_letterbox"),
        Tensor::Fp64 {
            shape: vec![1, 3],
            data: vec![0.64, 0.0, 80.0]
        },
        "row 0 is `letterbox`"
    );
    assert_eq!(
        tensor(&out, "detector_errors"),
        Tensor::Bytes(vec![Bytes::from_static(b"[]")])
    );
}

#[test]
fn several_detectors_are_concatenated_in_list_order_each_with_its_own_letterbox_row() {
    let main = found(640, &ROWS[..2]);
    let second = found(1280, &ROWS[2..]);
    let out = outputs(&main, &[Ok(second), Ok(main.clone())]);
    assert_eq!(
        tensor(&out, "det_source"),
        Tensor::Int32 {
            shape: vec![5],
            data: vec![0, 0, 1, 2, 2]
        }
    );
    assert_eq!(
        tensor(&out, "det_classes"),
        Tensor::Int32 {
            shape: vec![5],
            data: vec![2, 7, 16, 2, 7]
        }
    );
    let Tensor::Fp32 { shape, data } = tensor(&out, "det_boxes") else {
        panic!("det_boxes is FP32")
    };
    assert_eq!(shape, [5, 4]);
    assert_eq!(
        &data[8..12],
        &ROWS[2][..4],
        "the second detector's box is its own pixels"
    );
    let Tensor::Fp64 { shape, data } = tensor(&out, "det_letterbox") else {
        panic!("det_letterbox is FP64")
    };
    assert_eq!(shape, [3, 3]);
    assert_eq!(
        &data[3..6],
        &[1.28, 0.0, 160.0],
        "1280 is twice the 640 canvas"
    );
    assert_eq!(
        tensor(&out, "letterbox"),
        Tensor::Fp64 {
            shape: vec![3],
            data: vec![0.64, 0.0, 80.0]
        }
    );
}

#[test]
fn a_failed_later_detector_has_a_zero_row_no_boxes_and_a_named_error() {
    let main = found(640, &ROWS[..1]);
    let third = found(640, &ROWS[1..2]);
    let out = outputs(&main, &[Err("model call failed".into()), Ok(third)]);
    assert_eq!(
        tensor(&out, "det_source"),
        Tensor::Int32 {
            shape: vec![2],
            data: vec![0, 2]
        }
    );
    let Tensor::Fp64 { data, .. } = tensor(&out, "det_letterbox") else {
        panic!("det_letterbox is FP64")
    };
    assert_eq!(&data[3..6], &[0.0, 0.0, 0.0]);
    assert_eq!(
        tensor(&out, "detector_errors"),
        Tensor::Bytes(vec![Bytes::from_static(
            br#"[{"detector":1,"error":"model call failed"}]"#
        )])
    );
}

#[test]
fn blur_rectangles_follow_each_box_under_its_own_detectors_letterbox() {
    let main = found(640, &ROWS[..1]);
    let second = found(1280, &ROWS[..1]);
    let (summed, clamped) = blur_rects_of(&[&main, &second], 1000, 750);
    assert_eq!(clamped.len(), 2);
    assert_eq!(summed[0], [0, 0, 1000, 750]);
    assert_ne!(
        summed[1], summed[2],
        "the same canvas numbers cut different frame pixels at another input size"
    );
}

/// `output0` of a raw detector: `[1, rows, 5 + classes]`.
fn raw_answer(rows: &[Vec<f32>]) -> Vec<OutputTensor> {
    let cols = rows.first().map_or(6, Vec::len);
    let data: Vec<u8> = rows
        .iter()
        .flatten()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    vec![OutputTensor {
        name: OUTPUT.into(),
        datatype: "FP32".into(),
        shape: vec![1, rows.len() as i64, cols as i64],
        data: Bytes::from(data),
    }]
}

#[test]
fn a_raw_answer_is_suppressed_and_mapped_to_the_frame_like_a_fused_one() {
    let lb = letterbox_geometry(1000, 750, 640).expect("geometry");
    let rows = vec![
        // two overlapping boxes of class 1 (the better one survives) and one of class 0
        vec![200.0, 200.0, 100.0, 100.0, 0.9, 0.1, 0.9],
        vec![205.0, 200.0, 100.0, 100.0, 0.8, 0.1, 0.9],
        vec![500.0, 300.0, 60.0, 60.0, 0.9, 0.8, 0.1],
        // below the floor
        vec![50.0, 50.0, 20.0, 20.0, 0.2, 0.9, 0.9],
    ];
    let d = settle_raw(&raw_answer(&rows), &lb, 1000, 750, 0.4).expect("settle");
    assert_eq!(d.classes, [1, 0]);
    assert_eq!(d.boxes[0], [150.0, 150.0, 250.0, 250.0]);
    assert_eq!(d.scores[0], 0.9 * 0.9);
    let frame = settle(
        &answer(&[[150.0, 150.0, 250.0, 250.0, 0.81, 1.0]]),
        &lb,
        1000,
        750,
    )
    .expect("fused");
    assert_eq!(
        d.rects[0], frame.rects[0],
        "the same mapping as a fused row"
    );
    assert_eq!(d.letterbox, lb);
}

#[test]
fn a_raw_answer_without_a_batch_axis_is_read_as_the_region_branch_reads_it() {
    let lb = letterbox_geometry(1000, 750, 640).expect("geometry");
    let rows = vec![vec![200.0, 200.0, 100.0, 100.0, 0.9, 0.1, 0.9]];
    let flat = |answer: Vec<OutputTensor>| {
        answer
            .into_iter()
            .map(|mut t| {
                t.shape.remove(0);
                t
            })
            .collect::<Vec<_>>()
    };
    let batched = settle_raw(&raw_answer(&rows), &lb, 1000, 750, 0.4).expect("batched");
    let alone = settle_raw(&flat(raw_answer(&rows)), &lb, 1000, 750, 0.4).expect("no batch axis");
    assert_eq!(alone.rects, batched.rects);
}

#[test]
fn a_raw_answer_with_no_class_column_is_an_error() {
    let lb = letterbox_geometry(1000, 750, 640).expect("geometry");
    let rows = vec![vec![1.0, 1.0, 1.0, 1.0, 0.9]];
    assert!(settle_raw(&raw_answer(&rows), &lb, 1000, 750, 0.4).is_err());
    assert!(
        settle_raw(&answer(&[]), &lb, 1000, 750, 2.0).is_err(),
        "floor above 1"
    );
}
