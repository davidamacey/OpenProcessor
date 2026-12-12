//! The `pose` branch on the host fake (`fake.rs`): its own letterboxed call, the four tensors in
//! the wire's order normalised to the frame the model saw, the crop list that follows the
//! detector's boxes with its own, and a failed or foreign answer that ends only the branch.

use super::*;
use crate::branches::detect;
use crate::geometry::letterbox_geometry;

const POSE_ONLY: &str = r#"{"version": 1, "branches": ["pose"], "pose": {"model": "pose", "input_size": 640, "letterbox_fill": 114}}"#;
const DETECT_AND_POSE: &str = r#"{"version": 1, "branches": ["detect", "pose", "embed_crops"], "crops": "inline", "detector": {"model": "det", "input_size": 640, "letterbox_fill": 114}, "pose": {"model": "pose", "input_size": 640, "letterbox_fill": 114}, "crop_embed": {"model": "pe_crop", "size": 224, "batch": 32}}"#;

const POSE_CROPS: &str = r#"{"version": 1, "branches": ["pose", "embed_crops"], "crops": "inline", "pose": {"model": "pose", "input_size": 640, "letterbox_fill": 114}, "crop_embed": {"model": "pe_crop", "size": 224, "batch": 32}}"#;
const POSE_CROPS_ONLY_JPEGS: &str = r#"{"version": 1, "branches": ["pose"], "crops": "inline", "pose": {"model": "pose", "input_size": 640, "letterbox_fill": 114}}"#;

/// Key points per person of the fake pose model.
const K: usize = 2;

/// One person: the box and two key points `(x, y, visibility)`, in the frame's own pixels.
type Person = ([f64; 4], f32, [(f64, f64, f32); K]);

/// `output0` of the pose model for a `w x h` frame and its 640-pixel letterbox: the people's rows,
/// in canvas pixels, then zero rows up to 300.
fn pose_output(w: i64, h: i64, people: &[Person]) -> (Vec<i64>, Vec<f32>) {
    let lb = letterbox_geometry(w, h, 640).expect("geometry");
    let mut values = Vec::new();
    for (bbox, score, points) in people {
        let [x1, y1, x2, y2] = *bbox;
        values.extend([
            (x1 * lb.scale + lb.pad_w) as f32,
            (y1 * lb.scale + lb.pad_h) as f32,
            (x2 * lb.scale + lb.pad_w) as f32,
            (y2 * lb.scale + lb.pad_h) as f32,
            *score,
            0.0,
        ]);
        for (px, py, v) in points {
            values.extend([
                (px * lb.scale + lb.pad_w) as f32,
                (py * lb.scale + lb.pad_h) as f32,
                *v,
            ]);
        }
    }
    values.resize(300 * (6 + 3 * K), 0.0);
    (vec![1, 300, (6 + 3 * K) as i64], values)
}

const ALICE: Person = (
    [200.0, 150.0, 500.0, 450.0],
    0.9,
    [(250.0, 200.0, 0.875), (400.0, 400.0, 0.5)],
);
const BOB: Person = (
    [600.0, 100.0, 800.0, 700.0],
    0.6,
    [(650.0, 150.0, 0.25), (700.0, 650.0, 1.0)],
);

fn script_pose(b: &Bed, out: (Vec<i64>, Vec<f32>)) {
    b.fake.set(|s| {
        s.outputs_by_model.insert("pose".into(), out);
    });
}

fn floats(a: &PhotoAnswer, name: &str) -> (Vec<i64>, Vec<f32>) {
    match output(a, name).unwrap_or_else(|| panic!("no output {name}")) {
        Tensor::Fp32 { shape, data } => (shape.clone(), data.clone()),
        other => panic!("{name} is not FP32: {other:?}"),
    }
}

fn close(got: &[f32], want: &[f64], what: &str) {
    assert_eq!(got.len(), want.len(), "{what}: {got:?}");
    for (g, w) in got.iter().zip(want) {
        assert!(
            (f64::from(*g) - w).abs() < 1e-5,
            "{what}: {got:?} against {want:?}"
        );
    }
}

#[tokio::test]
async fn a_pose_plan_calls_the_model_once_under_its_own_letterbox_and_answers_four_tensors() {
    let b = bed();
    script_pose(&b, pose_output(1000, 750, &[ALICE, BOB]));
    let answer = b.flow.process(photo(POSE_ONLY)).await.expect("answer");
    assert_eq!(answer.status, "ok");
    let names: Vec<&str> = answer.outputs.iter().map(|(n, _)| n.as_str()).collect();
    assert_eq!(
        names,
        [
            "size",
            "frame",
            "pose_boxes",
            "pose_keypoints",
            "pose_scores",
            "pose_classes"
        ]
    );
    assert_eq!(answer.branches.len(), 1);
    assert_eq!(answer.branches["pose"], BranchState::Ok);
    assert_eq!(b.fake.calls(), [("pose".to_owned(), [1, 3, 640, 640])]);
    assert_eq!(
        *b.fake.requested.lock().expect("requested"),
        [("pose".to_owned(), vec!["output0"])]
    );

    let (shape, boxes) = floats(&answer, "pose_boxes");
    assert_eq!(shape, [2, 4]);
    close(
        &boxes,
        &[0.2, 0.2, 0.5, 0.6, 0.6, 0.133_333_33, 0.8, 0.933_333_3],
        "boxes",
    );
    let (shape, points) = floats(&answer, "pose_keypoints");
    assert_eq!(shape, [2, 6]);
    close(
        &points,
        &[
            0.25,
            200.0 / 750.0,
            0.875,
            0.4,
            400.0 / 750.0,
            0.5, //
            0.65,
            0.2,
            0.25,
            0.7,
            650.0 / 750.0,
            1.0,
        ],
        "key points",
    );
    let (shape, scores) = floats(&answer, "pose_scores");
    assert_eq!((shape, scores), (vec![2], vec![0.9, 0.6]));
    assert_eq!(
        output(&answer, "pose_classes"),
        Some(&Tensor::Int32 {
            shape: vec![2],
            data: vec![0, 0]
        })
    );
    assert_released(&b).await;
}

#[tokio::test]
async fn the_tensors_are_normalised_to_the_oriented_frame_not_to_the_stored_one() {
    // stored 1000 x 750 with EXIF orientation 6: the frame the engine holds is 750 x 1000
    let b = bed();
    let person: Person = (
        [100.0, 300.0, 300.0, 700.0],
        0.9,
        [(100.0, 300.0, 0.5), (300.0, 700.0, 1.0)],
    );
    script_pose(&b, pose_output(750, 1000, &[person]));
    let answer = b
        .flow
        .process(photo_of(jpeg(1000, 750, 6), POSE_ONLY))
        .await
        .expect("answer");
    assert_eq!(
        output(&answer, "size"),
        Some(&Tensor::Int32 {
            shape: vec![2],
            data: vec![750, 1000]
        })
    );
    assert_eq!(
        output(&answer, "frame"),
        Some(&Tensor::Int32 {
            shape: vec![1],
            data: vec![6]
        })
    );
    let (_, boxes) = floats(&answer, "pose_boxes");
    close(&boxes, &[100.0 / 750.0, 0.3, 0.4, 0.7], "boxes");
    let (_, points) = floats(&answer, "pose_keypoints");
    close(
        &points,
        &[100.0 / 750.0, 0.3, 0.5, 0.4, 0.7, 1.0],
        "key points",
    );
}

#[tokio::test]
async fn the_crop_list_is_the_detectors_boxes_and_then_the_pose_boxes_in_the_answers_order() {
    let b = bed();
    script_pose(&b, pose_output(1000, 750, &[ALICE, BOB]));
    let answer = b
        .flow
        .process(photo(DETECT_AND_POSE))
        .await
        .expect("answer");
    assert!(answer.branches.values().all(|s| *s == BranchState::Ok));
    assert_eq!(answer.branches.len(), 3);
    assert_eq!(shape(output(&answer, "det_boxes").expect("det")), [3, 4]);
    assert_eq!(shape(output(&answer, "pose_boxes").expect("pose")), [2, 4]);
    assert_eq!(
        shape(output(&answer, "crop_embeddings").expect("vectors")),
        [5, 8]
    );
    assert_eq!(shape(output(&answer, "crop_jpegs").expect("jpegs")), [5]);
    assert_eq!(
        shape(output(&answer, "blur_sums").expect("blur")),
        [6, 3],
        "the frame and each row of the crop list"
    );
    let cuts: Vec<[i64; 4]> = b
        .fake
        .events()
        .into_iter()
        .filter_map(|e| match e {
            Event::Crop(r) => Some(r),
            _ => None,
        })
        .collect();
    assert_eq!(cuts.len(), 5);
    assert_eq!(&cuts[3..], [[200, 150, 500, 450], [600, 100, 800, 700]]);
    let lb = letterbox_geometry(1000, 750, 640).expect("geometry");
    let detector_rects = detect::settle(
        &[gpu_frame::OutputTensor {
            name: "output0".into(),
            datatype: "FP32".into(),
            shape: vec![1, 300, 6],
            data: {
                let mut v: Vec<f32> = ROWS.iter().flatten().copied().collect();
                v.resize(300 * 6, 0.0);
                Bytes::from(v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>())
            },
        }],
        &lb,
        1000,
        750,
    )
    .expect("settles")
    .rects;
    assert_eq!(
        cuts[..3],
        detector_rects[..],
        "the detector's boxes come first"
    );
    assert_released(&b).await;
}

#[tokio::test]
async fn a_rejected_pose_call_fails_only_the_pose_branch() {
    let b = bed();
    b.fake.set(|s| {
        s.fail.insert(
            "pose".into(),
            CallError::Model {
                code: "Internal".into(),
                message: "boom".into(),
            },
        );
    });
    let answer = b
        .flow
        .process(photo(DETECT_AND_POSE))
        .await
        .expect("answer");
    assert_eq!(answer.status, "ok");
    assert_eq!(answer.branches["pose"], BranchState::Error(MODEL_ERROR));
    assert_eq!(answer.branches["detect"], BranchState::Ok);
    assert_eq!(answer.branches["embed_crops"], BranchState::Ok);
    assert!(output(&answer, "pose_boxes").is_none());
    assert_eq!(
        shape(output(&answer, "crop_embeddings").expect("vectors")),
        [3, 8],
        "the detector's rows are cut as before"
    );
    assert_released(&b).await;
}

#[tokio::test]
async fn a_detectors_rows_given_as_the_pose_models_answer_end_the_branch_not_the_photo() {
    // the fake answers any other model with the detector's 6-wide rows
    let b = bed();
    let answer = b.flow.process(photo(POSE_ONLY)).await.expect("answer");
    assert_eq!(answer.status, "ok");
    assert_eq!(answer.branches["pose"], BranchState::Error(MODEL_ERROR));
    assert!(output(&answer, "pose_keypoints").is_none());
    assert_released(&b).await;
}

#[tokio::test]
async fn no_person_is_an_ok_branch_with_empty_tensors() {
    let b = bed();
    script_pose(&b, pose_output(1000, 750, &[]));
    let answer = b.flow.process(photo(POSE_ONLY)).await.expect("answer");
    assert_eq!(answer.branches["pose"], BranchState::Ok);
    assert_eq!(shape(output(&answer, "pose_boxes").expect("boxes")), [0, 4]);
    assert_eq!(
        shape(output(&answer, "pose_keypoints").expect("points")),
        [0, 6]
    );
    assert_released(&b).await;
}

fn cut_rects(b: &Bed) -> Vec<[i64; 4]> {
    b.fake
        .events()
        .into_iter()
        .filter_map(|e| match e {
            Event::Crop(r) => Some(r),
            _ => None,
        })
        .collect()
}

#[tokio::test]
async fn a_pose_only_plan_cuts_crops_and_their_vectors_from_the_pose_boxes() {
    let b = bed();
    script_pose(&b, pose_output(1000, 750, &[ALICE, BOB]));
    let answer = b.flow.process(photo(POSE_CROPS)).await.expect("answer");
    assert_eq!(answer.status, "ok");
    assert!(answer.branches.values().all(|s| *s == BranchState::Ok));
    assert_eq!(answer.branches.len(), 2);
    assert!(output(&answer, "det_boxes").is_none());
    assert_eq!(shape(output(&answer, "pose_boxes").expect("pose")), [2, 4]);
    assert_eq!(
        shape(output(&answer, "crop_embeddings").expect("vectors")),
        [2, 8]
    );
    assert_eq!(shape(output(&answer, "crop_jpegs").expect("jpegs")), [2]);
    assert_eq!(
        shape(output(&answer, "blur_sums").expect("blur")),
        [3, 3],
        "the frame and each person"
    );
    assert_eq!(
        cut_rects(&b),
        [[200, 150, 500, 450], [600, 100, 800, 700]],
        "the crops are the pose boxes, in the answer's order"
    );
    assert_released(&b).await;
}

#[tokio::test]
async fn a_pose_only_plan_with_crops_but_no_vectors_still_cuts_the_jpegs_and_the_blur() {
    let b = bed();
    script_pose(&b, pose_output(1000, 750, &[ALICE]));
    let answer = b
        .flow
        .process(photo(POSE_CROPS_ONLY_JPEGS))
        .await
        .expect("answer");
    assert_eq!(answer.branches["pose"], BranchState::Ok);
    assert!(output(&answer, "crop_embeddings").is_none());
    assert_eq!(shape(output(&answer, "crop_jpegs").expect("jpegs")), [1]);
    assert_eq!(shape(output(&answer, "blur_sums").expect("blur")), [2, 3]);
    assert_eq!(cut_rects(&b), [[200, 150, 500, 450]]);
    assert_released(&b).await;
}

#[tokio::test]
async fn a_pose_only_plan_with_no_one_found_answers_empty_crop_rows() {
    let b = bed();
    script_pose(&b, pose_output(1000, 750, &[]));
    let answer = b.flow.process(photo(POSE_CROPS)).await.expect("answer");
    assert!(answer.branches.values().all(|s| *s == BranchState::Ok));
    assert_eq!(shape(output(&answer, "crop_jpegs").expect("jpegs")), [0]);
    assert_eq!(shape(output(&answer, "blur_sums").expect("blur")), [1, 3]);
    assert!(cut_rects(&b).is_empty());
    assert_released(&b).await;
}

#[tokio::test]
async fn a_rejected_pose_call_ends_the_crop_vectors_of_a_pose_only_plan_dependency_failed() {
    let b = bed();
    b.fake.set(|s| {
        s.fail.insert(
            "pose".into(),
            CallError::Model {
                code: "Internal".into(),
                message: "boom".into(),
            },
        );
    });
    let answer = b.flow.process(photo(POSE_CROPS)).await.expect("answer");
    assert_eq!(answer.branches["pose"], BranchState::Error(MODEL_ERROR));
    assert_eq!(
        answer.branches["embed_crops"],
        BranchState::Error(DEPENDENCY_FAILED)
    );
    assert!(output(&answer, "crop_embeddings").is_none());
    assert!(output(&answer, "crop_jpegs").is_none());
    assert_released(&b).await;
}
