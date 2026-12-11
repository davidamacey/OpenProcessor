//! The branch `region` through the photo flow on the host fake: one call per given box, the
//! answers in the order of the boxes, a box with no hit, a failed call. The fake answers every
//! detector call with the script's rows; where the pixels and the model are real is owed to the
//! GPU hold.

use super::*;
use crate::branches::region as arithmetic;
use crate::wire::plan::fault::REGION_DETECTOR_NEEDS_BOXES;

const REGION: &str = r#"{"version": 1, "branches": ["region"], "crops": "none", "region_detector": {"model": "region_det", "input_size": 640, "letterbox_fill": 114, "confidence_floor": 0.4}}"#;

/// Three boxes of different shape on the 1000 x 750 photo, normalised.
const GIVEN: [[f64; 4]; 3] = [
    [0.1, 0.1, 0.5, 0.5],
    [0.2, 0.3, 0.9, 0.5],
    [0.6, 0.1, 0.8, 0.9],
];

fn region_photo(boxes: Vec<[f64; 4]>) -> Photo {
    Photo {
        plan: parse_plan(REGION.as_bytes(), true, false).expect("plan"),
        boxes: Some(boxes),
        ..photo_of(jpeg(1000, 750, 1), INGEST)
    }
}

/// The detector's answer for `rows`, as the fake sends it: `[1, 300, 6]` float32.
fn detector_answer(rows: &[[f32; 6]]) -> Vec<gpu_frame::OutputTensor> {
    let mut values: Vec<f32> = rows.iter().flatten().copied().collect();
    values.resize(300 * 6, 0.0);
    vec![gpu_frame::OutputTensor {
        name: "output0".into(),
        datatype: "FP32".into(),
        shape: vec![1, 300, 6],
        data: Bytes::from(
            values
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<u8>>(),
        ),
    }]
}

fn fp64(t: Option<&Tensor>) -> (Vec<i64>, Vec<f64>) {
    match t {
        Some(Tensor::Fp64 { shape, data }) => (shape.clone(), data.clone()),
        other => panic!("not an FP64 tensor: {other:?}"),
    }
}

fn int32(t: Option<&Tensor>) -> Vec<i32> {
    match t {
        Some(Tensor::Int32 { data, .. }) => data.clone(),
        other => panic!("not an INT32 tensor: {other:?}"),
    }
}

#[tokio::test]
async fn three_given_boxes_make_three_calls_and_three_counts_in_the_order_of_the_boxes() {
    let b = bed();
    b.fake
        .set(|s| s.detections = vec![[100.0, 120.0, 300.0, 400.0, 0.9, 4.0]]);
    let answer = b
        .flow
        .process(region_photo(GIVEN.to_vec()))
        .await
        .expect("answer");
    assert_eq!(answer.status, "ok");
    assert_eq!(answer.branches.get("region"), Some(&BranchState::Ok));
    assert_eq!(int32(output(&answer, "region_counts")), [1, 1, 1]);
    assert_eq!(int32(output(&answer, "region_classes")), [4, 4, 4]);
    let (shape, boxes) = fp64(output(&answer, "region_boxes"));
    assert_eq!(shape, [3, 4]);
    // each box is decoded under the letterbox of its own rectangle, so the same row differs
    let spec = parse_plan(REGION.as_bytes(), true, false)
        .expect("plan")
        .region_detector
        .expect("spec");
    let rects = crate::geometry::stored_box_rects(&GIVEN, 1000, 750);
    let rows = &b.fake.script.lock().expect("script").detections.clone();
    let mut expected = Vec::new();
    for rect in rects {
        let canvas = arithmetic::canvas(&spec, rect).expect("canvas");
        let found = arithmetic::settle(&detector_answer(rows), &spec, &canvas).expect("decode");
        expected.extend(found.boxes.concat());
    }
    assert_eq!(boxes, expected);
    assert_ne!(
        boxes[..4],
        boxes[4..8],
        "the boxes are not one answer repeated"
    );
    assert_eq!(
        b.fake.calls(),
        vec![("region_det".to_owned(), [1, 3, 640, 640]); 3]
    );
    assert_released(&b).await;
}

#[tokio::test]
async fn a_box_with_no_hit_counts_zero_and_the_others_are_unaffected() {
    let b = bed();
    b.fake
        .set(|s| s.detections = vec![[100.0, 120.0, 300.0, 400.0, 0.2, 0.0]]);
    let answer = b
        .flow
        .process(region_photo(GIVEN.to_vec()))
        .await
        .expect("answer");
    assert_eq!(int32(output(&answer, "region_counts")), [0, 0, 0]);
    assert_eq!(fp64(output(&answer, "region_boxes")).0, [0, 4]);
    assert_eq!(answer.branches.get("region"), Some(&BranchState::Ok));
    assert_released(&b).await;
}

#[tokio::test]
async fn no_given_boxes_answer_empty_tensors_and_make_no_call() {
    let b = bed();
    let answer = b
        .flow
        .process(region_photo(Vec::new()))
        .await
        .expect("answer");
    assert_eq!(answer.branches.get("region"), Some(&BranchState::Ok));
    assert!(int32(output(&answer, "region_counts")).is_empty());
    assert!(b.fake.calls().is_empty());
    assert_released(&b).await;
}

#[tokio::test]
async fn the_region_branch_has_a_stage_of_its_own_and_none_of_the_detectors() {
    let b = bed();
    b.fake
        .set(|s| s.detections = vec![[100.0, 120.0, 300.0, 400.0, 0.9, 4.0]]);
    b.flow
        .process(region_photo(GIVEN.to_vec()))
        .await
        .expect("answer");
    let text = b.flow.metrics.render();
    assert!(
        text.contains("op_frame_engine_stage_observations_total{stage=\"region\"} 1"),
        "{text}"
    );
    for other in ["detect", "letterbox"] {
        assert!(
            !text.contains(&format!(
                "op_frame_engine_stage_observations_total{{stage=\"{other}\"}}"
            )),
            "{other} was recorded for a plan with the region branch only:\n{text}"
        );
    }
    assert!(text.contains("op_frame_engine_plan_photos_total{plan=\"region\"} 1"));
}

#[tokio::test]
async fn a_failed_call_ends_the_region_branch_and_not_the_photo() {
    let b = bed();
    b.fake.set(|s| {
        s.fail.insert(
            "region_det".into(),
            CallError::Model {
                code: "Internal".into(),
                message: "boom".into(),
            },
        );
    });
    let answer = b
        .flow
        .process(region_photo(GIVEN.to_vec()))
        .await
        .expect("answer");
    assert_eq!(answer.status, "ok");
    assert_eq!(
        answer.branches.get("region"),
        Some(&BranchState::Error(MODEL_ERROR))
    );
    assert!(output(&answer, "region_counts").is_none());
    assert!(output(&answer, "region_boxes").is_none());
    assert_released(&b).await;
}

#[test]
fn a_plan_with_the_region_detector_and_no_boxes_is_refused() {
    let refused = parse_plan(REGION.as_bytes(), false, false).expect_err("no boxes");
    assert_eq!(refused.fault, REGION_DETECTOR_NEEDS_BOXES);
}

#[tokio::test]
async fn the_budget_reserves_the_region_detectors_scratch() {
    // 1000 x 750: frame 2,250,000 bytes; the region detector's canvas is 640 columns wide:
    // 750 x 640 x 12 = 5,760,000 bytes of scratch
    let b = bed_with(64 * MIB, 4 * MIB, 7_000_000, 4);
    let refused = b
        .flow
        .process(region_photo(GIVEN.to_vec()))
        .await
        .expect_err("2,250,000 + 5,760,000 > 7,000,000");
    assert!(
        format!("{refused:?}").contains("exceed the whole budget"),
        "{refused:?}"
    );
    let b = bed_with(64 * MIB, 4 * MIB, 9_000_000, 4);
    assert_eq!(
        b.flow
            .process(region_photo(GIVEN.to_vec()))
            .await
            .expect("answer")
            .status,
        "ok"
    );
}
