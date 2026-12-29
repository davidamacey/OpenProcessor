//! The `obb` branch on the host fake (`fake.rs`): its own letterboxed call, the four tensors of the
//! frame the model saw, the crop list its upright bounds join after the detector's and the pose
//! model's, the crop vectors and classes cut from them, and a failed or foreign answer that ends
//! only the branch.

use gpu_frame::CallSuppression;

use super::box_reads::{close, cut_rects, floats};
use super::*;
use crate::geometry::letterbox_geometry;
use crate::photo::calls::asked_by;
use crate::wire::branch_status::DEPENDENCY_FAILED;

const OBB_ONLY: &str = r#"{"version": 1, "branches": ["obb"], "obb": {"model": "turned", "input_size": 1024, "letterbox_fill": 114}}"#;
const OBB_CROPS: &str = r#"{"version": 1, "branches": ["obb", "embed_crops"], "crops": "inline", "obb": {"model": "turned", "input_size": 1024, "letterbox_fill": 114}, "crop_embed": {"model": "pe_crop", "size": 224, "batch": 32}}"#;
const DETECT_AND_OBB: &str = r#"{"version": 1, "branches": ["detect", "obb", "embed_crops"], "crops": "inline", "detector": {"model": "det", "input_size": 640, "letterbox_fill": 114}, "obb": {"model": "turned", "input_size": 1024, "letterbox_fill": 114}, "crop_embed": {"model": "pe_crop", "size": 224, "batch": 32}}"#;
const ALL_BOXES: &str = r#"{"version": 1, "branches": ["detect", "pose", "obb", "embed_crops"], "crops": "inline", "detector": {"model": "det", "input_size": 640, "letterbox_fill": 114}, "pose": {"model": "pose", "input_size": 640, "letterbox_fill": 114}, "obb": {"model": "turned", "input_size": 1024, "letterbox_fill": 114}, "crop_embed": {"model": "pe_crop", "size": 224, "batch": 32}}"#;
const CLASSIFIED: &str = r#"{"version": 1, "branches": ["obb", "classify_crops"], "obb": {"model": "turned", "input_size": 1024, "letterbox_fill": 114}, "crop_classify": {"model": "cls", "size": 224, "batch": 32, "crop_recipe": "center_crop_antialias", "top_k": 1}}"#;

/// One box in the frame's own pixels: `[cx, cy, w, h]`, angle, score, class.
type Turned = ([f64; 4], f32, f32, f32);

/// Level, 300 x 200 around (350, 250): the upright box is (200, 150, 500, 350).
const LEVEL: Turned = ([350.0, 250.0, 300.0, 200.0], 0.0, 0.9, 1.0);
/// 200 x 100 around (700, 400), turned by atan2(3, 4) (cos 0.8, sin 0.6): u = (80, 60),
/// v = (-30, 40), so the upright box is (590, 300, 810, 500).
const SLANTED: Turned = ([700.0, 400.0, 200.0, 100.0], 0.643_501_1, 0.6, 4.0);

/// `output0` of the oriented-box model for a `w x h` frame and its 1024-pixel letterbox: the boxes'
/// rows in canvas pixels, then zero rows up to 300.
fn turned_output(w: i64, h: i64, boxes: &[Turned]) -> (Vec<i64>, Vec<f32>) {
    let lb = letterbox_geometry(w, h, 1024).expect("geometry");
    let mut values = Vec::new();
    for &([cx, cy, bw, bh], angle, score, class) in boxes {
        values.extend([
            (cx * lb.scale + lb.pad_w) as f32,
            (cy * lb.scale + lb.pad_h) as f32,
            (bw * lb.scale) as f32,
            (bh * lb.scale) as f32,
            score,
            class,
            angle,
        ]);
    }
    values.resize(300 * 7, 0.0);
    (vec![1, 300, 7], values)
}

fn script(b: &Bed, model: &str, out: (Vec<i64>, Vec<f32>)) {
    b.fake.set(|s| {
        s.outputs_by_model.insert(model.into(), out);
    });
}

fn refuse_the_call(b: &Bed) {
    b.fake.set(|s| {
        s.fail.insert(
            "turned".into(),
            CallError::Model {
                code: "Internal".into(),
                message: "boom".into(),
            },
        );
    });
}

#[tokio::test]
async fn an_obb_plan_calls_the_model_once_under_its_own_letterbox_and_answers_four_tensors() {
    let b = bed();
    script(&b, "turned", turned_output(1000, 750, &[LEVEL, SLANTED]));
    let answer = b.flow.process(photo(OBB_ONLY)).await.expect("answer");
    assert_eq!(answer.status, "ok");
    let names: Vec<&str> = answer.outputs.iter().map(|(n, _)| n.as_str()).collect();
    assert_eq!(
        names,
        [
            "size",
            "frame",
            "obb_corners",
            "obb_boxes",
            "obb_scores",
            "obb_classes"
        ]
    );
    assert_eq!(answer.branches.len(), 1);
    assert_eq!(answer.branches["obb"], BranchState::Ok);
    assert_eq!(b.fake.calls(), [("turned".to_owned(), [1, 3, 1024, 1024])]);
    assert_eq!(
        *b.fake.requested.lock().expect("requested"),
        [("turned".to_owned(), vec!["output0"])]
    );

    let (shape, corners) = floats(&answer, "obb_corners");
    assert_eq!(shape, [2, 8]);
    close(
        &corners,
        &[
            0.5,
            350.0 / 750.0,
            0.5,
            0.2,
            0.2,
            0.2,
            0.2,
            350.0 / 750.0,
            0.75,
            500.0 / 750.0,
            0.81,
            0.56,
            0.65,
            0.4,
            0.59,
            380.0 / 750.0,
        ],
        "corners",
    );
    let (shape, boxes) = floats(&answer, "obb_boxes");
    assert_eq!(shape, [2, 4]);
    close(
        &boxes,
        &[0.2, 0.2, 0.5, 350.0 / 750.0, 0.59, 0.4, 0.81, 500.0 / 750.0],
        "boxes",
    );
    assert_eq!(floats(&answer, "obb_scores"), (vec![2], vec![0.9, 0.6]));
    assert_eq!(
        output(&answer, "obb_classes"),
        Some(&Tensor::Int32 {
            shape: vec![2],
            data: vec![1, 4]
        })
    );
    let text = b.flow.metrics.render();
    assert!(
        text.contains("op_frame_engine_stage_observations_total{stage=\"obb\"} 1"),
        "{text}"
    );
    assert_released(&b).await;
}

#[tokio::test]
async fn the_boxes_are_normalised_to_the_oriented_frame_not_to_the_stored_one() {
    // stored 1000 x 750 with EXIF orientation 6: the frame the engine holds is 750 x 1000
    let b = bed();
    let level: Turned = ([200.0, 500.0, 200.0, 100.0], 0.0, 0.9, 0.0);
    script(&b, "turned", turned_output(750, 1000, &[level]));
    let answer = b
        .flow
        .process(photo_of(jpeg(1000, 750, 6), OBB_ONLY))
        .await
        .expect("answer");
    // level and wider than high: the corners start bottom right, (300, 550)
    let (_, corners) = floats(&answer, "obb_corners");
    close(
        &corners,
        &[
            0.4,
            0.55,
            0.4,
            0.45,
            100.0 / 750.0,
            0.45,
            100.0 / 750.0,
            0.55,
        ],
        "corners of the oriented frame",
    );
    let (_, boxes) = floats(&answer, "obb_boxes");
    close(
        &boxes,
        &[100.0 / 750.0, 0.45, 0.4, 0.55],
        "boxes of the oriented frame",
    );
}

#[tokio::test]
async fn an_obb_only_plan_cuts_crops_and_their_vectors_from_the_upright_boxes() {
    let b = bed();
    script(&b, "turned", turned_output(1000, 750, &[LEVEL, SLANTED]));
    let answer = b.flow.process(photo(OBB_CROPS)).await.expect("answer");
    assert_eq!(answer.status, "ok");
    assert!(answer.branches.values().all(|s| *s == BranchState::Ok));
    assert_eq!(answer.branches.len(), 2);
    assert!(output(&answer, "det_boxes").is_none());
    assert_eq!(
        shape(output(&answer, "crop_embeddings").expect("vectors")),
        [2, 8]
    );
    assert_eq!(shape(output(&answer, "crop_jpegs").expect("jpegs")), [2]);
    assert_eq!(
        shape(output(&answer, "blur_sums").expect("blur")),
        [3, 3],
        "the frame and each box"
    );
    assert_eq!(
        cut_rects(&b),
        [[200, 150, 500, 350], [590, 300, 810, 500]],
        "the crops are the upright bounds, in the answer's order"
    );
    assert_released(&b).await;
}

#[tokio::test]
async fn the_crop_list_is_the_detectors_then_the_pose_models_then_the_oriented_boxes() {
    let b = bed();
    script(&b, "turned", turned_output(1000, 750, &[LEVEL]));
    // one person (600, 100, 800, 700) with one key point, in the 640 canvas (scale 0.64, 80 pixels
    // of padding above)
    let mut person = vec![384.0f32, 144.0, 512.0, 528.0, 0.8, 0.0, 400.0, 200.0, 1.0];
    person.resize(300 * 9, 0.0);
    script(&b, "pose", (vec![1, 300, 9], person));
    let answer = b.flow.process(photo(ALL_BOXES)).await.expect("answer");
    assert!(answer.branches.values().all(|s| *s == BranchState::Ok));
    assert_eq!(
        shape(output(&answer, "crop_embeddings").expect("vectors")),
        [5, 8]
    );
    let cuts = cut_rects(&b);
    assert_eq!(cuts.len(), 5);
    assert_eq!(
        cuts[3..],
        [[600, 100, 800, 700], [200, 150, 500, 350]],
        "after the detector's three: the pose box, then the oriented one"
    );
    assert_released(&b).await;
}

#[tokio::test]
async fn the_classifier_reads_the_oriented_boxes() {
    let b = bed();
    script(&b, "turned", turned_output(1000, 750, &[LEVEL, SLANTED]));
    b.fake.set(|s| {
        s.class_rows
            .insert("cls".into(), vec![vec![0.1, 0.9], vec![0.7, 0.3]]);
    });
    let answer = b.flow.process(photo(CLASSIFIED)).await.expect("answer");
    assert_eq!(answer.branches["classify_crops"], BranchState::Ok);
    assert_eq!(
        output(&answer, "crop_class_ids"),
        Some(&Tensor::Int32 {
            shape: vec![2, 1],
            data: vec![1, 0]
        })
    );
    assert!(output(&answer, "blur_sums").is_none());
    assert_released(&b).await;
}

#[tokio::test]
async fn a_rejected_obb_call_fails_only_the_obb_branch() {
    let b = bed();
    refuse_the_call(&b);
    let answer = b.flow.process(photo(DETECT_AND_OBB)).await.expect("answer");
    assert_eq!(answer.status, "ok");
    assert_eq!(answer.branches["obb"], BranchState::Error(MODEL_ERROR));
    assert_eq!(answer.branches["detect"], BranchState::Ok);
    assert_eq!(answer.branches["embed_crops"], BranchState::Ok);
    assert!(output(&answer, "obb_corners").is_none());
    assert_eq!(
        shape(output(&answer, "crop_embeddings").expect("vectors")),
        [3, 8],
        "the detector's rows are cut as before"
    );
    assert_released(&b).await;
}

#[tokio::test]
async fn a_rejected_obb_call_ends_the_crop_vectors_of_an_obb_only_plan_dependency_failed() {
    let b = bed();
    refuse_the_call(&b);
    let answer = b.flow.process(photo(OBB_CROPS)).await.expect("answer");
    assert_eq!(answer.branches["obb"], BranchState::Error(MODEL_ERROR));
    assert_eq!(
        answer.branches["embed_crops"],
        BranchState::Error(DEPENDENCY_FAILED)
    );
    assert!(output(&answer, "crop_embeddings").is_none());
    assert!(output(&answer, "crop_jpegs").is_none());
    assert_released(&b).await;
}

#[tokio::test]
async fn a_detectors_rows_given_as_the_oriented_models_answer_end_the_branch_not_the_photo() {
    // the fake answers any other model with the detector's 6-wide rows
    let b = bed();
    let answer = b.flow.process(photo(OBB_ONLY)).await.expect("answer");
    assert_eq!(answer.status, "ok");
    assert_eq!(answer.branches["obb"], BranchState::Error(MODEL_ERROR));
    assert!(output(&answer, "obb_corners").is_none());
    assert_released(&b).await;
}

#[tokio::test]
async fn no_box_is_an_ok_branch_with_empty_tensors_and_empty_crop_rows() {
    let b = bed();
    script(&b, "turned", turned_output(1000, 750, &[]));
    let answer = b.flow.process(photo(OBB_CROPS)).await.expect("answer");
    assert!(answer.branches.values().all(|s| *s == BranchState::Ok));
    assert_eq!(floats(&answer, "obb_corners").0, [0, 8]);
    assert_eq!(floats(&answer, "obb_boxes").0, [0, 4]);
    assert_eq!(shape(output(&answer, "crop_jpegs").expect("jpegs")), [0]);
    assert_eq!(shape(output(&answer, "blur_sums").expect("blur")), [1, 3]);
    assert!(cut_rects(&b).is_empty());
    assert_released(&b).await;
}

#[test]
fn the_oriented_models_input_counts_in_the_scratch_of_a_photo() {
    let plan = parse_plan(OBB_CROPS.as_bytes(), false, false).expect("plan");
    assert_eq!(
        Runs::of(&plan, None).widths(&plan, (1000, 750)),
        [1024, 224]
    );
}

#[test]
fn the_oriented_models_suppression_is_asked_of_its_own_calls() {
    let plan = parse_plan(
        br#"{"version": 1, "branches": ["obb"],
             "obb": {"model": "turned", "input_size": 1024, "letterbox_fill": 114,
                     "suppression": {"conf": 0.3, "max_det": 20}}}"#,
        false,
        false,
    )
    .expect("a plan");
    assert_eq!(
        asked_by(&plan),
        [(
            "obb",
            CallSuppression {
                conf: Some(0.3),
                max_det: Some(20),
                ..CallSuppression::NONE
            }
        )]
    );
}
