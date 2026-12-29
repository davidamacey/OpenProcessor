//! The `expressions` branch in the photo flow on the host fake: the crops it warps, the values it
//! uploads for the blendshape model, its two tensors in face order (absent, not zero, for a face not
//! judged), `given` mode, and each model failing.

use super::*;
use crate::branches::expressions::{LANDMARK_OUTPUTS, SCORE_OUTPUTS};
use crate::branches::faces::align::landmark_crop;
use crate::photo::clock;
use faces_rs::blendshape::points::{INPUT_CHANNELS, LANDMARK_SUBSET, input_values};

/// Faces then expressions in a 64 detector input; `extra` is spliced into the `expressions` object.
fn plan(extra: &str) -> String {
    format!(
        r#"{{"version": 1, "branches": ["faces", "expressions"], "crops": "none", "faces": {{"detector": "scrfd", "input_size": 64, "recogniser": "arcface", "batch": 2, "score_min": 0.5, "nms": 0.4, "max_faces": 50}}, "expressions": {{"landmarker": "facemesh_v2", "blendshapes": "blendshape_v2"{extra}}}}}"#
    )
}

/// A face at the stride-8 centre `(cx, cy)`, one stride across (250 photo pixels at 1000 x 750).
fn fire(cx: usize, cy: usize) -> (usize, f32, [f32; 4], [f32; 10]) {
    let kps = [-0.4, -0.3, 0.4, -0.3, 0.0, 0.1, -0.3, 0.5, 0.3, 0.5];
    (2 * (cy * 8 + cx), 0.9, [1.0, 1.0, 1.0, 1.0], kps)
}

fn fp32<'a>(a: &'a PhotoAnswer, name: &str) -> &'a [f32] {
    match output(a, name) {
        Some(Tensor::Fp32 { data, .. }) => data,
        other => panic!("{name}: {other:?}"),
    }
}

fn bools<'a>(a: &'a PhotoAnswer, name: &str) -> &'a [bool] {
    match output(a, name) {
        Some(Tensor::Bool { data, .. }) => data,
        other => panic!("{name}: {other:?}"),
    }
}

fn models(b: &Bed) -> Vec<String> {
    b.fake
        .requested
        .lock()
        .expect("requested")
        .iter()
        .map(|(m, _)| m.clone())
        .collect()
}

/// The fake blendshape model answers the first normalised point of each face, `[x, y]`: what the
/// host made of the landmarker's answer for that face.
fn first_point(values: &[u8]) -> [f32; 2] {
    let word = |k: usize| f32::from_le_bytes(values[4 * k..4 * k + 4].try_into().expect("4"));
    [word(0), word(INPUT_CHANNELS)]
}

#[tokio::test]
async fn a_face_is_cropped_landmarked_and_scored_from_the_values_the_host_made() {
    let b = bed();
    b.fake.set(|s| s.face_fires = vec![fire(3, 3)]);
    let answer = b.flow.process(photo(&plan(""))).await.expect("answer");
    assert_eq!(answer.branches["expressions"], BranchState::Ok);
    assert_eq!(models(&b), ["scrfd", "facemesh_v2", "blendshape_v2"]);
    let asked = b.fake.requested.lock().expect("requested").clone();
    assert_eq!(asked[1].1, LANDMARK_OUTPUTS.to_vec());
    assert_eq!(asked[2].1, SCORE_OUTPUTS.to_vec());
    // the landmarker reads one turned 256 crop warped from the frame
    let boxes = fp32(&answer, "face_boxes").to_vec();
    let marks: [f32; 10] = fp32(&answer, "face_landmarks").try_into().expect("ten");
    let crop = landmark_crop(boxes.clone().try_into().expect("four"), &marks).expect("a crop");
    let warps = b.fake.face_warps.lock().expect("warps").clone();
    assert!(
        warps
            .iter()
            .any(|w| w.size == 256 && w.inv == [crop.warp().inv] && w.taps == [1])
    );
    // the values the blendshape call read are the subset of the fake mesh, projected and normalised
    let uploads = b.fake.uploads.lock().expect("uploads").clone();
    assert_eq!(uploads.len(), 1);
    let mesh = super::fake::fake_mesh();
    let points: Vec<[f32; 2]> = LANDMARK_SUBSET
        .iter()
        .map(|&i| crop.project(mesh[3 * i], mesh[3 * i + 1]))
        .collect();
    let want: Vec<u8> = input_values(&points)
        .expect("values")
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    assert_eq!(uploads[0], want);
    assert_eq!(fp32(&answer, "face_expressions"), first_point(&want));
    assert_eq!(bools(&answer, "face_expressed"), [true]);
    let text = b.flow.metrics.render();
    for stage in clock::ALL.iter().filter(|s| s.starts_with("expression_")) {
        assert!(
            text.contains(&format!(
                "op_frame_engine_stage_observations_total{{stage=\"{stage}\"}} 1"
            )),
            "{stage}"
        );
    }
    assert_released(&b).await;
}

#[tokio::test]
async fn a_face_under_the_smallest_side_or_without_presence_is_absent_not_zero() {
    let b = bed();
    // two faces of 250 photo pixels; the landmarker finds no face in the second crop
    b.fake.set(|s| {
        s.face_fires = vec![fire(1, 1), fire(6, 4)];
        s.presence = vec![0.9, 0.5];
    });
    let answer = b.flow.process(photo(&plan(""))).await.expect("answer");
    assert_eq!(bools(&answer, "face_expressed"), [true, false]);
    let rows = fp32(&answer, "face_expressions");
    assert!(rows[0].is_finite() && rows[1].is_finite());
    assert!(rows[2].is_nan() && rows[3].is_nan(), "{rows:?}");
    // a smallest side above both faces: none judged, no landmarker or blendshape call
    let b = bed();
    b.fake.set(|s| s.face_fires = vec![fire(1, 1), fire(6, 4)]);
    let answer = b
        .flow
        .process(photo(&plan(r#", "min_side_px": 251"#)))
        .await
        .expect("answer");
    assert_eq!(answer.branches["expressions"], BranchState::Ok);
    assert_eq!(bools(&answer, "face_expressed"), [false, false]);
    assert!(fp32(&answer, "face_expressions").iter().all(|v| v.is_nan()));
    assert_eq!(models(&b), ["scrfd"]);
    assert_released(&b).await;
}

#[tokio::test]
async fn crops_go_in_chunks_of_the_batch_and_scores_keep_the_face_order() {
    let b = bed();
    b.fake.set(|s| {
        s.face_fires = vec![fire(1, 1), fire(4, 1), fire(6, 4)];
        s.presence = vec![0.9, 0.2, 0.9];
    });
    let answer = b
        .flow
        .process(photo(&plan(r#", "batch": 2"#)))
        .await
        .expect("answer");
    let calls: Vec<[i64; 4]> = b
        .fake
        .calls()
        .into_iter()
        .filter(|(m, _)| m == "facemesh_v2")
        .map(|(_, s)| s)
        .collect();
    assert_eq!(calls, [[2, 3, 256, 256], [1, 3, 256, 256]]);
    assert_eq!(bools(&answer, "face_expressed"), [true, false, true]);
    let uploads = b.fake.uploads.lock().expect("uploads").clone();
    assert_eq!(uploads.len(), 1, "two faces found, one blendshape call");
    assert_eq!(uploads[0].len(), 2 * 4864);
    let rows = fp32(&answer, "face_expressions");
    assert_eq!(rows[..2], first_point(&uploads[0][..4864]));
    assert_eq!(rows[4..], first_point(&uploads[0][4864..]));
    assert_released(&b).await;
}

#[tokio::test]
async fn a_rejected_landmarker_or_blendshape_call_fails_the_branch_alone() {
    for model in ["facemesh_v2", "blendshape_v2"] {
        let b = bed();
        b.fake.set(|s| {
            s.face_fires = vec![fire(3, 3)];
            s.fail.insert(
                model.into(),
                CallError::Model {
                    code: "Internal".into(),
                    message: "boom".into(),
                },
            );
        });
        let answer = b.flow.process(photo(&plan(""))).await.expect("answer");
        assert_eq!(answer.status, "ok");
        assert_eq!(answer.branches["faces"], BranchState::Ok);
        assert_eq!(
            answer.branches["expressions"],
            BranchState::Error(MODEL_ERROR),
            "{model}"
        );
        assert!(output(&answer, "face_expressions").is_none());
        assert_released(&b).await;
    }
}

#[tokio::test]
async fn a_failed_face_detector_fails_expressions_as_a_dependency() {
    let b = bed();
    b.fake.set(|s| {
        s.face_fires = vec![fire(3, 3)];
        s.fail.insert(
            "scrfd".into(),
            CallError::Model {
                code: "Internal".into(),
                message: "boom".into(),
            },
        );
    });
    let answer = b.flow.process(photo(&plan(""))).await.expect("answer");
    // the whole answer: `face_embed` needs `faces` too, and this plan does not run it
    assert_eq!(
        answer.branches,
        BTreeMap::from([
            ("faces".to_owned(), BranchState::Error(MODEL_ERROR)),
            (
                "expressions".to_owned(),
                BranchState::Error(crate::wire::branch_status::DEPENDENCY_FAILED)
            ),
        ])
    );
    assert_released(&b).await;
}

/// The plan an ingest of a workspace with the stage `face_traits` sends: faces and expressions beside the detector
/// and the encoders, never `face_embed`.
const WORKSPACE_FACE_TRAITS: &str = r#"{"version": 1, "branches": ["detect", "embed_frame", "embed_crops", "faces", "expressions"], "crops": "inline", "detector": {"model": "det", "input_size": 640, "letterbox_fill": 114}, "embed": {"model": "pe", "size": 336}, "crop_embed": {"model": "pe_crop", "size": 224, "batch": 32}, "faces": {"detector": "scrfd", "input_size": 64, "recogniser": "arcface", "batch": 2, "score_min": 0.5, "nms": 0.4, "max_faces": 50}, "expressions": {"landmarker": "facemesh_v2", "blendshapes": "blendshape_v2"}}"#;

#[tokio::test]
async fn a_failed_face_model_of_a_workspace_plan_answers_for_the_plans_branches_only() {
    let b = bed();
    b.fake.set(|s| {
        s.fail.insert(
            "scrfd".into(),
            CallError::Model {
                code: "Internal".into(),
                message: "boom".into(),
            },
        );
    });
    let answer = b
        .flow
        .process(photo(WORKSPACE_FACE_TRAITS))
        .await
        .expect("answer");
    assert_eq!(
        answer.branches,
        BTreeMap::from([
            ("detect".to_owned(), BranchState::Ok),
            ("embed_frame".to_owned(), BranchState::Ok),
            ("embed_crops".to_owned(), BranchState::Ok),
            ("faces".to_owned(), BranchState::Error(MODEL_ERROR)),
            (
                "expressions".to_owned(),
                BranchState::Error(crate::wire::branch_status::DEPENDENCY_FAILED)
            ),
        ])
    );
    assert_released(&b).await;
}

/// `given` mode: stored faces in photo pixels, no `faces` branch.
fn given_plan(given: &str) -> String {
    format!(
        r#"{{"version": 1, "branches": ["expressions"], "crops": "none", "expressions": {{"landmarker": "facemesh_v2", "blendshapes": "blendshape_v2", "given": {given}}}}}"#
    )
}

#[tokio::test]
async fn given_faces_are_judged_in_their_order_and_one_without_points_is_not() {
    let b = bed();
    let given = r#"[{"box": [100, 100, 400, 400], "landmarks": [180, 200, 320, 200, 250, 260, 200, 320, 300, 320]},
                    {"box": [500, 100, 700, 300]},
                    {"box": [10, 10, 40, 40], "landmarks": [15, 20, 35, 20, 25, 25, 18, 32, 32, 32]}]"#;
    let answer = b
        .flow
        .process(photo(&given_plan(given)))
        .await
        .expect("answer");
    assert_eq!(answer.branches["expressions"], BranchState::Ok);
    assert_eq!(
        models(&b),
        ["facemesh_v2", "blendshape_v2"],
        "no detector call"
    );
    // the second has no points, the third is under 64 photo pixels
    assert_eq!(bools(&answer, "face_expressed"), [true, false, false]);
    assert!(output(&answer, "face_boxes").is_none());
    // the photo is its own frame here, so the crop is the stored box's
    let warps = b.fake.face_warps.lock().expect("warps").clone();
    let points = [
        180.0, 200.0, 320.0, 200.0, 250.0, 260.0, 200.0, 320.0, 300.0, 320.0,
    ];
    let crop = landmark_crop([100.0, 100.0, 400.0, 400.0], &points).expect("a crop");
    assert_eq!(
        warps.last().map(|w| w.inv.clone()),
        Some(vec![crop.warp().inv])
    );
    assert_released(&b).await;
}
