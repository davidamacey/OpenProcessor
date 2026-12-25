//! The `classify_crops` branch on the host fake (`fake.rs`): each box's classes in box order across
//! calls of the plan's batch, the boxes of a detector, a pose model or the request, its clock stage
//! and scratch, and the failures that end only the branch.

use super::*;
use crate::wire::branch_status::DEPENDENCY_FAILED;

const CLASSIFY: &str = r#"{"version": 1, "branches": ["detect", "classify_crops"], "crops": "none", "detector": {"model": "det", "input_size": 640, "letterbox_fill": 114}, "crop_classify": {"model": "cls", "size": 224, "batch": 2, "crop_recipe": "center_crop_antialias", "top_k": 2}}"#;
const GIVEN: &str = r#"{"version": 1, "branches": ["classify_crops"], "crop_classify": {"model": "cls", "size": 224, "batch": 32, "crop_recipe": "center_crop_antialias", "top_k": 1}}"#;
const POSED: &str = r#"{"version": 1, "branches": ["pose", "classify_crops"], "pose": {"model": "pose", "input_size": 640, "letterbox_fill": 114}, "crop_classify": {"model": "cls", "size": 224, "batch": 32, "crop_recipe": "center_crop_antialias", "top_k": 1}}"#;

/// The classifier's rows of the three boxes of [`ROWS`], four classes each.
const CLASSES: [[f32; 4]; 3] = [
    [0.1, 0.2, 0.6, 0.1],
    [0.4, 0.1, 0.1, 0.4],
    [0.1, 0.7, 0.1, 0.1],
];

fn script_classes(b: &Bed, rows: &[[f32; 4]]) {
    b.fake.set(|s| {
        s.class_rows
            .insert("cls".into(), rows.iter().map(|r| r.to_vec()).collect());
    });
}

fn refused_call() -> CallError {
    CallError::Model {
        code: "INVALID_ARGUMENT".into(),
        message: "bad input".into(),
    }
}

fn classifier_calls(b: &Bed) -> Vec<[i64; 4]> {
    b.fake
        .calls()
        .into_iter()
        .filter(|(model, _)| model == "cls")
        .map(|(_, shape)| shape)
        .collect()
}

fn ints(a: &PhotoAnswer, name: &str) -> (Vec<i64>, Vec<i32>) {
    match output(a, name).unwrap_or_else(|| panic!("no output {name}")) {
        Tensor::Int32 { shape, data } => (shape.clone(), data.clone()),
        other => panic!("{name} is not INT32: {other:?}"),
    }
}

fn scores(a: &PhotoAnswer) -> (Vec<i64>, Vec<f32>) {
    match output(a, "crop_class_scores").expect("crop_class_scores") {
        Tensor::Fp32 { shape, data } => (shape.clone(), data.clone()),
        other => panic!("crop_class_scores is not FP32: {other:?}"),
    }
}

fn classified(a: &PhotoAnswer) -> Vec<bool> {
    match output(a, "crop_classified").expect("crop_classified") {
        Tensor::Bool { data, .. } => data.clone(),
        other => panic!("crop_classified is not BOOL: {other:?}"),
    }
}

fn none_of_the_classes(a: &PhotoAnswer) {
    assert!(
        a.outputs.iter().all(|(n, _)| !n.starts_with("crop_class")),
        "{:?}",
        a.outputs.iter().map(|(n, _)| n).collect::<Vec<_>>()
    );
}

#[tokio::test]
async fn each_box_gets_its_classes_in_box_order_across_calls_of_the_batch() {
    let b = bed();
    script_classes(&b, &CLASSES);
    let answer = b.flow.process(photo(CLASSIFY)).await.expect("answer");
    assert_eq!(answer.branches["detect"], BranchState::Ok);
    assert_eq!(answer.branches["classify_crops"], BranchState::Ok);
    assert_eq!(answer.branches.len(), 2);
    assert_eq!(
        classifier_calls(&b),
        [[2, 3, 224, 224], [1, 3, 224, 224]],
        "three boxes in calls of two"
    );
    assert_eq!(
        ints(&answer, "crop_class_ids"),
        (vec![3, 2], vec![2, 1, 0, 3, 1, 0])
    );
    assert_eq!(
        scores(&answer),
        (vec![3, 2], vec![0.6, 0.2, 0.4, 0.4, 0.7, 0.1])
    );
    assert_eq!(classified(&answer), [true, true, true]);
    assert!(output(&answer, "crop_embeddings").is_none());
    let text = b.flow.metrics.render();
    assert!(
        text.contains("op_frame_engine_stage_observations_total{stage=\"classify_crops\"} 1"),
        "{text}"
    );
    assert!(!text.contains("stage=\"embed_crops\""), "{text}");
    assert_released(&b).await;
}

#[test]
fn the_classifiers_input_counts_in_the_scratch_of_a_photo() {
    let plan = parse_plan(CLASSIFY.as_bytes(), false, false).expect("plan");
    assert_eq!(Runs::of(&plan, None).widths(&plan, (1000, 750)), [640, 224]);
}

#[tokio::test]
async fn given_boxes_are_classified_with_no_detector_and_no_blur_sums() {
    let b = bed();
    script_classes(&b, &CLASSES);
    let boxes = vec![[0.1, 0.1, 0.5, 0.5], [1.2, -0.3, 1.5, 0.2]];
    let given = Photo {
        image: ImageInput::Bytes(jpeg(100, 100, 1)),
        plan: parse_plan(GIVEN.as_bytes(), true, false).expect("plan"),
        boxes: Some(boxes),
        derived: None,
        request: Arc::new(RequestState::new(RequestClock::start(Instant::now(), 30.0))),
    };
    let answer = b.flow.process(given).await.expect("answer");
    assert_eq!(answer.branches["classify_crops"], BranchState::Ok);
    let names: Vec<&str> = answer.outputs.iter().map(|(n, _)| n.as_str()).collect();
    assert_eq!(
        names,
        [
            "size",
            "frame",
            "crop_class_ids",
            "crop_class_scores",
            "crop_classified"
        ]
    );
    // a box past the frame's edge is cut to the pixels it has left there, and classified
    assert_eq!(classified(&answer), [true, true]);
    assert_eq!(ints(&answer, "crop_class_ids"), (vec![2, 1], vec![2, 0]));
    assert_released(&b).await;
}

#[tokio::test]
async fn a_pose_models_boxes_are_classified_when_no_detector_runs() {
    let b = bed();
    script_classes(&b, &CLASSES);
    // one person with two key points in the 640 canvas, then the empty rows
    let mut rows = vec![
        100.0, 100.0, 300.0, 300.0, 0.9, 0.0, 150.0, 150.0, 1.0, 200.0, 200.0, 1.0,
    ];
    rows.resize(300 * 12, 0.0);
    b.fake.set(|s| {
        s.outputs_by_model
            .insert("pose".into(), (vec![1, 300, 12], rows));
    });
    let answer = b.flow.process(photo(POSED)).await.expect("answer");
    assert_eq!(answer.branches["classify_crops"], BranchState::Ok);
    assert_eq!(classified(&answer), [true]);
    assert_eq!(ints(&answer, "crop_class_ids"), (vec![1, 1], vec![2]));
    assert!(output(&answer, "blur_sums").is_none());
    assert!(
        b.fake
            .events()
            .contains(&Event::Launch { writes: 1, blur: 0 }),
        "no sums are computed that the answer would not carry"
    );
    assert_released(&b).await;
}

#[tokio::test]
async fn a_refused_classifier_call_ends_only_the_classes() {
    let b = bed();
    b.fake.set(|s| {
        s.fail.insert("cls".into(), refused_call());
    });
    let answer = b.flow.process(photo(CLASSIFY)).await.expect("answer");
    assert_eq!(answer.status, "ok");
    assert_eq!(answer.branches["detect"], BranchState::Ok);
    assert_eq!(
        answer.branches["classify_crops"],
        BranchState::Error(MODEL_ERROR)
    );
    assert!(output(&answer, "det_boxes").is_some());
    none_of_the_classes(&answer);
    assert_released(&b).await;
}

#[tokio::test]
async fn a_model_that_is_not_a_classifier_ends_only_the_classes() {
    let b = bed();
    // a detector's answer where a classifier's was asked
    b.fake.set(|s| {
        s.outputs_by_model
            .insert("cls".into(), (vec![1, 300, 6], vec![0.0; 1800]));
    });
    let answer = b.flow.process(photo(CLASSIFY)).await.expect("answer");
    assert_eq!(answer.status, "ok");
    assert_eq!(
        answer.branches["classify_crops"],
        BranchState::Error(MODEL_ERROR)
    );
    none_of_the_classes(&answer);
    assert_released(&b).await;
}

#[tokio::test]
async fn a_refused_detector_call_leaves_no_box_to_classify() {
    let b = bed();
    b.fake.set(|s| {
        s.fail.insert("det".into(), refused_call());
    });
    let answer = b.flow.process(photo(CLASSIFY)).await.expect("answer");
    // the whole answer: `embed_crops` needs `detect` too, and this plan does not run it
    assert_eq!(
        answer.branches,
        BTreeMap::from([
            ("detect".to_owned(), BranchState::Error(MODEL_ERROR)),
            (
                "classify_crops".to_owned(),
                BranchState::Error(DEPENDENCY_FAILED)
            ),
        ])
    );
    assert!(classifier_calls(&b).is_empty());
    none_of_the_classes(&answer);
    assert_released(&b).await;
}
