//! Several detectors on the host fake (`fake.rs`): the calls go out together, each under its own
//! letterbox, the boxes of all are kept in list order, and one that fails is named while the
//! others are answered.

use super::*;
use crate::branches::detect;
use crate::geometry::{letterbox_geometry, undo_letterbox};

const MAIN: &str = "det";

/// The ingest plan with `more` after the main detector (`"embed_classes"` of the main one in
/// `main_classes`, a JSON fragment such as `, "embed_classes": [2]`).
fn plan_with(more: &str, main_classes: &str) -> String {
    let plan = INGEST.replace(
        r#""letterbox_fill": 114}"#,
        &format!(r#""letterbox_fill": 114}}, "more_detectors": [{more}]"#),
    );
    plan.replace(
        r#""crops": "inline""#,
        &format!(r#""crops": "inline"{main_classes}"#),
    )
}

fn fused(model: &str, size: u32, classes: &str) -> String {
    format!(
        r#"{{"model": "{model}", "input_size": {size}, "letterbox_fill": 114, "confidence_floor": 0.3, "output": "fused"{classes}}}"#
    )
}

fn raw(model: &str, size: u32, classes: &str) -> String {
    fused(model, size, classes).replace(r#""fused""#, r#""raw""#)
}

/// Rows of one detector for source rectangles `(x1, y1, x2, y2, score, class)` in the frame,
/// written in the canvas pixels of a detector with `size`.
fn rows(size: u32, found: &[([f64; 4], f32, f32)]) -> Vec<[f32; 6]> {
    let lb = letterbox_geometry(1000, 750, i64::from(size)).expect("geometry");
    found
        .iter()
        .map(|([x1, y1, x2, y2], score, class)| {
            [
                (x1 * lb.scale + lb.pad_w) as f32,
                (y1 * lb.scale + lb.pad_h) as f32,
                (x2 * lb.scale + lb.pad_w) as f32,
                (y2 * lb.scale + lb.pad_h) as f32,
                *score,
                *class,
            ]
        })
        .collect()
}

/// A fused model's `output0`: `rows` then zero rows up to 300.
fn fused_output(rows: &[[f32; 6]]) -> (Vec<i64>, Vec<f32>) {
    let mut values: Vec<f32> = rows.iter().flatten().copied().collect();
    values.resize(300 * 6, 0.0);
    (vec![1, 300, 6], values)
}

fn script_output(b: &Bed, model: &str, out: (Vec<i64>, Vec<f32>)) {
    b.fake.set(|s| {
        s.outputs_by_model.insert(model.into(), out);
    });
}

fn fp32(t: &Tensor) -> Vec<f32> {
    match t {
        Tensor::Fp32 { data, .. } => data.clone(),
        other => panic!("not FP32: {other:?}"),
    }
}

fn ints(t: &Tensor) -> Vec<i32> {
    match t {
        Tensor::Int32 { data, .. } => data.clone(),
        other => panic!("not INT32: {other:?}"),
    }
}

fn out<'a>(a: &'a PhotoAnswer, name: &str) -> &'a Tensor {
    output(a, name).unwrap_or_else(|| panic!("no output {name}"))
}

fn detect_calls(b: &Bed) -> Vec<(String, [i64; 4])> {
    b.fake
        .events()
        .iter()
        .filter_map(|e| match e {
            Event::Call { model, shape, .. } if model != "pe" && model != "pe_crop" => {
                Some((model.clone(), *shape))
            }
            _ => None,
        })
        .collect()
}

const CAR: [f64; 4] = [200.0, 150.0, 500.0, 450.0];
const DOG: [f64; 4] = [600.0, 300.0, 900.0, 600.0];
const CUP: [f64; 4] = [50.0, 500.0, 150.0, 600.0];

/// A raw model's `output0`: two classes, three candidates, two of them one object.
fn raw_rows(size: u32) -> (Vec<i64>, Vec<f32>) {
    let lb = letterbox_geometry(1000, 750, i64::from(size)).expect("geometry");
    let at = |[x1, y1, x2, y2]: [f64; 4], obj: f32, a: f32, c: f32| {
        let (cx, cy) = ((x1 + x2) / 2.0, (y1 + y2) / 2.0);
        [
            (cx * lb.scale + lb.pad_w) as f32,
            (cy * lb.scale + lb.pad_h) as f32,
            ((x2 - x1) * lb.scale) as f32,
            ((y2 - y1) * lb.scale) as f32,
            obj,
            a,
            c,
        ]
    };
    let values: Vec<f32> = [
        at(CUP, 0.9, 0.1, 0.9),
        at([52.0, 502.0, 152.0, 602.0], 0.8, 0.1, 0.9),
        at(DOG, 0.9, 0.8, 0.1),
    ]
    .iter()
    .flatten()
    .copied()
    .collect();
    (vec![1, 3, 7], values)
}

/// What a plan with only `model` as its main detector answers for `rows`.
async fn alone(model: &str, size: u32, rows: &[[f32; 6]]) -> PhotoAnswer {
    let b = bed();
    script_output(&b, model, fused_output(rows));
    let plan = INGEST
        .replace(r#""model": "det""#, &format!(r#""model": "{model}""#))
        .replace(r#""input_size": 640"#, &format!(r#""input_size": {size}"#));
    b.flow.process(photo(&plan)).await.expect("answer")
}

#[tokio::test]
async fn one_two_and_three_detectors_make_as_many_calls_and_keep_every_box_in_list_order() {
    let main_rows = rows(640, &[(CAR, 0.9, 2.0), (DOG, 0.8, 16.0)]);
    let second_rows = rows(320, &[(CAR, 0.7, 2.0), (CUP, 0.6, 41.0)]);
    let alone_main = alone(MAIN, 640, &main_rows).await;
    let alone_second = alone("det2", 320, &second_rows).await;
    let expected_main = fp32(out(&alone_main, "det_boxes"));
    let expected_second = fp32(out(&alone_second, "det_boxes"));

    for count in 1..=3 {
        let b = bed();
        script_output(&b, MAIN, fused_output(&main_rows));
        script_output(&b, "det2", fused_output(&second_rows));
        script_output(&b, "det3", raw_rows(640));
        let all = [fused("det2", 320, ""), raw("det3", 640, "")];
        let plan = plan_with(&all[..count - 1].join(","), "");
        let plan = if count == 1 {
            plan.replace(r#", "more_detectors": []"#, "")
        } else {
            plan
        };
        let answer = b.flow.process(photo(&plan)).await.expect("answer");
        assert_eq!(answer.status, "ok");
        let calls = detect_calls(&b);
        assert_eq!(
            calls.len(),
            count,
            "one detect call per detector: {calls:?}"
        );
        assert_eq!(calls[0], (MAIN.to_owned(), [1, 3, 640, 640]));
        if count > 1 {
            assert_eq!(calls[1], ("det2".to_owned(), [1, 3, 320, 320]));
        }
        let boxes = fp32(out(&answer, "det_boxes"));
        let mut want = expected_main.clone();
        let mut sources = vec![0; 2];
        if count > 1 {
            want.extend(&expected_second);
            sources.extend([1, 1]);
        }
        if count > 2 {
            // the raw detector's cup is found twice and suppressed to one, plus the dog
            sources.extend([2, 2]);
        }
        assert_eq!(boxes.len(), 4 * sources.len(), "{count} detectors");
        assert_eq!(&boxes[..want.len()], &want[..], "{count} detectors");
        assert_eq!(ints(out(&answer, "det_source")), sources);
        let lb = fp(out(&answer, "det_letterbox"));
        assert_eq!(lb.len(), 3 * count);
        assert_eq!(lb[..3], fp(out(&answer, "letterbox"))[..]);
        let n = sources.len();
        assert_eq!(
            shape(out(&answer, "crop_embeddings"))[0],
            n as i64,
            "a vector per box"
        );
        assert_eq!(shape(out(&answer, "crop_jpegs")), [n as i64]);
        assert_eq!(bytes(out(&answer, "detector_errors")), "[]");
        assert_released(&b).await;
    }
}

fn fp(t: &Tensor) -> Vec<f64> {
    match t {
        Tensor::Fp64 { data, .. } => data.clone(),
        other => panic!("not FP64: {other:?}"),
    }
}

fn bytes(t: &Tensor) -> String {
    match t {
        Tensor::Bytes(items) => String::from_utf8(items[0].to_vec()).expect("text"),
        other => panic!("not BYTES: {other:?}"),
    }
}

#[tokio::test]
async fn two_detectors_that_find_the_same_object_give_two_boxes() {
    let b = bed();
    script_output(&b, MAIN, fused_output(&rows(640, &[(CAR, 0.9, 2.0)])));
    script_output(&b, "det2", fused_output(&rows(640, &[(CAR, 0.9, 2.0)])));
    let plan = plan_with(&fused("det2", 640, ""), "");
    let answer = b.flow.process(photo(&plan)).await.expect("answer");
    assert_eq!(ints(out(&answer, "det_source")), [0, 1]);
    let boxes = fp32(out(&answer, "det_boxes"));
    assert_eq!(
        boxes[..4],
        boxes[4..],
        "the same box twice, nothing compared"
    );
}

#[tokio::test]
async fn every_box_undoes_under_its_own_detectors_letterbox_to_the_same_source_rectangle() {
    let b = bed();
    script_output(&b, MAIN, fused_output(&rows(640, &[(CAR, 0.9, 2.0)])));
    script_output(&b, "det2", fused_output(&rows(320, &[(CAR, 0.9, 2.0)])));
    script_output(&b, "det3", fused_output(&rows(1280, &[(CAR, 0.9, 2.0)])));
    let more = [fused("det2", 320, ""), fused("det3", 1280, "")].join(",");
    let answer = b
        .flow
        .process(photo(&plan_with(&more, "")))
        .await
        .expect("answer");
    let boxes = fp32(out(&answer, "det_boxes"));
    let lb = fp(out(&answer, "det_letterbox"));
    assert_eq!(lb.len(), 9);
    assert_ne!(lb[0], lb[3], "two input sizes, two scales");
    for (i, b) in boxes.chunks(4).enumerate() {
        let row = &lb[3 * i..3 * i + 3];
        let frame = undo_letterbox(
            [b[0], b[1], b[2], b[3]].map(f64::from),
            row[0],
            (row[1], row[2]),
        );
        for (got, want) in frame.iter().zip(CAR) {
            assert!(
                (got - want).abs() < 0.01,
                "detector {i}: {frame:?} vs {CAR:?}"
            );
        }
    }
}

#[tokio::test]
async fn embed_classes_apply_per_detector_and_absent_means_every_box_of_that_detector() {
    let b = bed();
    script_output(
        &b,
        MAIN,
        fused_output(&rows(640, &[(CAR, 0.9, 2.0), (DOG, 0.8, 16.0)])),
    );
    script_output(
        &b,
        "det2",
        fused_output(&rows(640, &[(CAR, 0.9, 5.0), (CUP, 0.8, 9.0)])),
    );
    script_output(
        &b,
        "det3",
        fused_output(&rows(640, &[(CUP, 0.7, 5.0), (DOG, 0.7, 9.0)])),
    );
    let more = [
        fused("det2", 640, r#", "embed_classes": [9]"#),
        fused("det3", 640, ""),
    ]
    .join(",");
    let plan = plan_with(&more, r#", "embed_classes": [2]"#);
    let answer = b.flow.process(photo(&plan)).await.expect("answer");
    assert_eq!(ints(out(&answer, "det_classes")), [2, 16, 5, 9, 5, 9]);
    // the main's class 2 only, the second's class 9 only, every box of the third
    assert_eq!(
        out(&answer, "crop_embedded"),
        &Tensor::Bool {
            shape: vec![6],
            data: vec![true, false, false, true, true, true]
        }
    );
    assert_eq!(shape(out(&answer, "crop_embeddings"))[0], 4);
    assert_eq!(
        shape(out(&answer, "crop_jpegs")),
        [6],
        "a crop file for every kept box"
    );
}

#[tokio::test]
async fn the_second_of_three_failing_names_the_failure_and_answers_the_others() {
    let b = bed();
    script_output(&b, MAIN, fused_output(&rows(640, &[(CAR, 0.9, 2.0)])));
    script_output(&b, "det3", fused_output(&rows(640, &[(DOG, 0.8, 7.0)])));
    b.fake.set(|s| {
        s.fail.insert(
            "det2".into(),
            CallError::Model {
                code: "Internal".into(),
                message: "boom".into(),
            },
        );
    });
    let more = [fused("det2", 320, ""), fused("det3", 640, "")].join(",");
    let answer = b
        .flow
        .process(photo(&plan_with(&more, "")))
        .await
        .expect("answer");
    assert_eq!(answer.status, "ok");
    assert_eq!(answer.branches["detect"], BranchState::Ok);
    assert_eq!(ints(out(&answer, "det_source")), [0, 2]);
    assert_eq!(ints(out(&answer, "det_classes")), [2, 7]);
    let lb = fp(out(&answer, "det_letterbox"));
    assert_eq!(lb[3..6], [0.0, 0.0, 0.0], "a zero row for the failed one");
    assert!(lb[0] > 0.0 && lb[6] > 0.0);
    let errors: serde_json::Value =
        serde_json::from_str(&bytes(out(&answer, "detector_errors"))).expect("json");
    assert_eq!(errors.as_array().expect("list").len(), 1);
    assert_eq!(errors[0]["detector"], 1);
    assert!(errors[0]["error"].as_str().expect("text").contains("boom"));
    assert_eq!(shape(out(&answer, "crop_embeddings"))[0], 2);
    assert_released(&b).await;
}

#[tokio::test]
async fn a_later_detector_whose_answer_cannot_be_read_is_a_named_failure_not_a_failed_photo() {
    let b = bed();
    script_output(&b, MAIN, fused_output(&rows(640, &[(CAR, 0.9, 2.0)])));
    // a raw answer with no class column
    script_output(&b, "det2", (vec![1, 1, 5], vec![0.0; 5]));
    let answer = b
        .flow
        .process(photo(&plan_with(&raw("det2", 640, ""), "")))
        .await
        .expect("answer");
    assert_eq!(answer.status, "ok");
    assert_eq!(ints(out(&answer, "det_source")), [0]);
    let errors: serde_json::Value =
        serde_json::from_str(&bytes(out(&answer, "detector_errors"))).expect("json");
    assert_eq!(errors[0]["detector"], 1);
    assert!(errors[0]["error"].as_str().expect("text").contains("det2"));
}

#[tokio::test]
async fn a_failed_main_detector_ends_detect_and_cancels_the_later_calls() {
    let b = bed();
    b.fake.set(|s| {
        s.fail.insert(
            MAIN.into(),
            CallError::Model {
                code: "Internal".into(),
                message: "boom".into(),
            },
        );
    });
    let answer = b
        .flow
        .process(photo(&plan_with(&fused("det2", 320, ""), "")))
        .await
        .expect("answer");
    assert_eq!(answer.status, "ok");
    assert_eq!(answer.branches["detect"], BranchState::Error(MODEL_ERROR));
    assert!(output(&answer, "det_boxes").is_none());
    assert!(output(&answer, "detector_errors").is_none());
    assert_released(&b).await;
}

#[tokio::test]
async fn the_raw_detectors_boxes_equal_the_suppression_of_its_own_answer() {
    let b = bed();
    script_output(&b, MAIN, fused_output(&[]));
    script_output(&b, "det2", raw_rows(640));
    let answer = b
        .flow
        .process(photo(&plan_with(&raw("det2", 640, ""), "")))
        .await
        .expect("answer");
    let lb = letterbox_geometry(1000, 750, 640).expect("geometry");
    let (shape, values) = raw_rows(640);
    let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    let alone = detect::settle_raw(
        &[gpu_frame::OutputTensor {
            name: "output0".into(),
            datatype: "FP32".into(),
            shape,
            data: bytes::Bytes::from(bytes),
        }],
        &lb,
        1000,
        750,
        0.3,
    )
    .expect("settle");
    assert_eq!(alone.boxes.len(), 2, "the cup's twin is suppressed");
    assert_eq!(
        fp32(out(&answer, "det_boxes")),
        alone.boxes.iter().flatten().copied().collect::<Vec<f32>>()
    );
    assert_eq!(ints(out(&answer, "det_source")), [1, 1]);
    assert_eq!(ints(out(&answer, "det_classes")), alone.classes);
}

#[tokio::test]
async fn a_plan_with_one_detector_answers_zero_sources_one_letterbox_row_and_no_errors() {
    let b = bed();
    let answer = b.flow.process(photo(INGEST)).await.expect("answer");
    assert_eq!(ints(out(&answer, "det_source")), [0, 0, 0]);
    assert_eq!(
        fp(out(&answer, "det_letterbox")),
        fp(out(&answer, "letterbox"))
    );
    assert_eq!(shape(out(&answer, "det_letterbox")), [1, 3]);
    assert_eq!(bytes(out(&answer, "detector_errors")), "[]");
}

#[test]
fn the_cut_holds_every_answering_detectors_rectangles_and_only_the_mains_classes_for_conditions() {
    let found = |size: u32, boxes: &[([f64; 4], f32, f32)]| {
        let lb = letterbox_geometry(1000, 750, i64::from(size)).expect("geometry");
        let fused = crate::branches::detect::settle(
            &[gpu_frame::OutputTensor {
                name: "output0".into(),
                datatype: "FP32".into(),
                shape: vec![1, 300, 6],
                data: bytes::Bytes::from(
                    fused_output(&rows(size, boxes))
                        .1
                        .iter()
                        .flat_map(|v| v.to_le_bytes())
                        .collect::<Vec<u8>>(),
                ),
            }],
            &lb,
            1000,
            750,
        );
        fused.expect("settle")
    };
    let detected = detect::Detected {
        main: found(640, &[(CAR, 0.9, 2.0)]),
        later: vec![
            Ok(found(320, &[(DOG, 0.8, 7.0), (CUP, 0.7, 9.0)])),
            Err("det3: gone".into()),
            Ok(found(640, &[(CUP, 0.6, 3.0)])),
        ],
    };
    let cut = crate::photo::cut::Cut::detected(&detected, (1000, 750));
    assert_eq!(cut.rects.len(), 4);
    assert_eq!(
        cut.sources,
        [0, 1, 1, 3],
        "the plan index, the failed one skipped"
    );
    assert_eq!(cut.classes.as_deref(), Some(&[2, 7, 9, 3][..]));
    assert_eq!(
        cut.main_classes(),
        Some(&[2][..]),
        "conditions see the main detector"
    );
    let (summed, clamped) = cut.blur.expect("blur rectangles");
    assert_eq!(
        (summed.len(), clamped.len()),
        (5, 4),
        "the frame and each box"
    );
}
