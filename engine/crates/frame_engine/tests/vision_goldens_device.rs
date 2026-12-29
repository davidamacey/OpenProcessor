//! The engine's two layers against each other on a card (plan 38, section E3): what `op.vision.v1beta1`
//! answers over the public sample photos equals what `ModelInfer` answers to the product's own plan
//! (the specs of `contracts/json/vision_spaces.json`), mapped here as the product's routes map it.
//! Text vectors are held against the text tower fed the product's own token ids
//! (`tests/fixtures/vision/token_ids.json`). The same answers against the running product's routes
//! are `tests/live/test_vision_route_parity.py`.
//!
//! Inputs: `OP_TRT_TEST_MODELS` (the model repository with built engines), `OP_TRT_TEST_PHOTOS`
//! (public `.jpg` photos that show people and faces), `OP_TRT_LIB_DIR` optional; the classifier test
//! also `OP_CLS_TEST_MODEL_DIR`. Lines of text are read from the tracked
//! `tests/fixtures/vision/text_card.png` (made with Pillow's default font). The frames of a clip are held
//! against layer 1 over the same decoded frame: `OP_VIDEO_TEST_CLIPS` (a TSV of clip paths, H.264, that
//! show faces) and the tracked `text_card_turned.mp4` (the same card, stored a quarter turned with
//! ffmpeg, `transpose=clock` then `-display_rotation 90`). Needs a card:
//! `CUDA_VISIBLE_DEVICES=2 cargo test -p frame_engine --features gpu-tests --test vision_goldens_device`.

#![cfg(feature = "gpu-tests")]

#[path = "door_host/mod.rs"]
#[expect(
    dead_code,
    reason = "the host is shared with the tests of the door, which use the rest"
)]
mod door_host;
mod vision_goldens;
#[expect(dead_code, reason = "only its classifier repository is used here")]
mod yolo_card;

use std::collections::BTreeSet;
use std::path::PathBuf;

use bytes::Bytes;
use op_vision_proto::v1beta1 as pb;
use serde_json::{Value, json};
use yolors::arch::{Spec, Task};
use yolors::manifest::Manifest;

use self::vision_goldens::{
    Card, Outputs, call, clips, content, default_of, embed_specs, repository_root,
};
use self::yolo_card::classifier_repository;

// The bars of plan 38, section E3.
/// Boxes, points and scores of the same network over the same pixels.
const WITHIN: f32 = 1e-4;
/// The quality of a face, a formula over its box.
const QUALITY_WITHIN: f32 = 1e-5;
/// The least cosine of two vectors of one input.
const COSINE: f32 = 0.9999;

/// The photos read of `OP_TRT_TEST_PHOTOS`.
const PHOTOS: usize = 32;
/// The frames answered of one clip, one a second.
const FRAMES: i32 = 8;
/// The text tower's batch limit (`models/pe_text_encoder/config.pbtxt`).
const TEXT_BATCH: usize = 8;

/// The models a test root must serve, loaded at the start so that no call waits for a load.
fn start_list() -> Vec<String> {
    let (frame, crop) = embed_specs();
    let names = [
        default_of("detector")["model"].clone(),
        default_of("pose")["model"].clone(),
        default_of("faces")["detector"].clone(),
        default_of("faces")["recogniser"].clone(),
        default_of("expressions")["landmarker"].clone(),
        default_of("expressions")["blendshapes"].clone(),
        default_of("text")["detector"].clone(),
        default_of("text")["recogniser"].clone(),
        frame["model"].clone(),
        crop["model"].clone(),
        json!("pe_text_encoder"),
    ];
    let name = |v: &Value| v.as_str().expect("a model name").to_owned();
    names.iter().map(name).collect()
}

/// The plan the product sends for one photo with everything on.
fn product_plan() -> Value {
    let (frame, crop) = embed_specs();
    json!({
        "version": 1,
        "branches": ["detect", "pose", "embed_frame", "embed_crops", "faces", "face_embed",
                     "expressions", "ocr"],
        "detector": default_of("detector"),
        "pose": default_of("pose"),
        "embed": frame,
        "crop_embed": crop,
        "faces": default_of("faces"),
        "expressions": default_of("expressions"),
        "ocr": default_of("text"),
    })
}

fn models() -> PathBuf {
    gpu_parity::inputs::required_path(
        "OP_TRT_TEST_MODELS",
        "the model repository with built engines",
    )
}

/// The sample photos, and the card of printed lines last.
fn pictures() -> Vec<(String, Bytes)> {
    let dir = gpu_parity::inputs::required_path("OP_TRT_TEST_PHOTOS", "public .jpg photos");
    let mut files: Vec<PathBuf> = std::fs::read_dir(&dir)
        .unwrap_or_else(|e| panic!("{}: {e}", dir.display()))
        .flatten()
        .map(|entry| entry.path())
        .filter(|path| {
            path.extension()
                .is_some_and(|e| e.eq_ignore_ascii_case("jpg"))
        })
        .collect();
    files.sort();
    files.truncate(PHOTOS);
    assert!(!files.is_empty(), "{}: no .jpg photos", dir.display());
    files.push(repository_root().join("tests/fixtures/vision/text_card.png"));
    files
        .into_iter()
        .map(|path| {
            let bytes = std::fs::read(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
            (path.display().to_string(), Bytes::from(bytes))
        })
        .collect()
}

fn unit(v: &[f32]) -> Vec<f32> {
    let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    assert!(norm > 0.0, "a vector of zeros");
    v.iter().map(|x| x / norm).collect()
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "vectors of one space");
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn assert_same_vector(what: &str, got: &[f32], want: &[f32]) {
    let cosine = dot(&unit(got), &unit(want));
    assert!(cosine >= COSINE, "{what}: cosine {cosine}");
}

fn assert_near(what: &str, got: &[f32], want: &[f32], within: f32) {
    assert_eq!(got.len(), want.len(), "{what}");
    for (at, (g, w)) in got.iter().zip(want).enumerate() {
        assert!((g - w).abs() <= within, "{what} [{at}]: {g} against {w}");
    }
}

fn corners(area: Option<pb::Box>) -> [f32; 4] {
    let area = area.expect("a box");
    [area.x1, area.y1, area.x2, area.y2]
}

/// The rows of `scores`, best first, ties in the engine's order (the contract's "best first").
fn best_first(mut rows: Vec<usize>, scores: &[f32]) -> Vec<usize> {
    rows.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]));
    rows
}

/// The picture's size as layer 1 states it.
fn size_of(outputs: &Outputs) -> (f32, f32) {
    let size = outputs.i32s("size");
    (size[0] as f32, size[1] as f32)
}

/// Every detection of layer 1 as the product states it, one per row of the engine: the letterbox
/// undone, shares of the picture, clamped.
fn boxes_of(outputs: &Outputs) -> Vec<[f32; 4]> {
    let letterbox = outputs.f64s("letterbox");
    let (scale, pad) = (letterbox[0], [letterbox[1], letterbox[2]]);
    let (width, height) = size_of(outputs);
    let side = [f64::from(width), f64::from(height)];
    let share = |v: f32, axis: usize| {
        (((f64::from(v) - pad[axis]) / scale / side[axis]) as f32).clamp(0.0, 1.0)
    };
    outputs
        .f32s("det_boxes")
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&[x1, y1, x2, y2]| [share(x1, 0), share(y1, 1), share(x2, 0), share(y2, 1)])
        .collect()
}

/// The class name `labels.txt` gives the engine's row `row`, as the product names it.
fn name_of<'a>(outputs: &Outputs, names: &'a [String], row: usize) -> &'a str {
    let class = outputs.i32s("det_classes")[row];
    &names[usize::try_from(class).expect("a class")]
}

/// The engine's rows of the detections `keep` lets through, in the order they are answered.
fn detected_rows(outputs: &Outputs, keep: impl Fn(usize) -> bool) -> Vec<usize> {
    let scores = outputs.f32s("det_scores");
    best_first(
        (0..scores.len()).filter(|&row| keep(row)).collect(),
        &scores,
    )
}

/// `Detect` against the engine's rows `rows` of layer 1.
fn check_detect(
    what: &str,
    got: &pb::DetectResult,
    outputs: &Outputs,
    names: &[String],
    rows: &[usize],
) {
    let (boxes, scores) = (boxes_of(outputs), outputs.f32s("det_scores"));
    assert_eq!(got.detections.len(), rows.len(), "{what}: detections");
    for (detection, &row) in got.detections.iter().zip(rows) {
        assert_eq!(
            detection.class_name,
            name_of(outputs, names, row),
            "{what}: row {row}"
        );
        assert_near(
            &format!("{what}: box of row {row}"),
            &corners(detection.r#box),
            &boxes[row],
            WITHIN,
        );
        assert_near(
            &format!("{what}: score of row {row}"),
            &[detection.score],
            &[scores[row]],
            WITHIN,
        );
    }
}

/// `Pose` against layer 1, which already states shares of the picture. No product route exists.
fn check_pose(what: &str, got: &pb::PoseResult, outputs: &Outputs) -> Vec<usize> {
    let boxes = outputs.f32s("pose_boxes");
    let scores = outputs.f32s("pose_scores");
    let points = outputs.f32s("pose_keypoints");
    let rows = best_first((0..scores.len()).collect(), &scores);
    assert_eq!(got.people.len(), rows.len(), "{what}: people");
    let width = points.len() / scores.len().max(1);
    for (person, &row) in got.people.iter().zip(&rows) {
        let label = format!("{what}: person of row {row}");
        assert_near(
            &label,
            &corners(person.r#box),
            &boxes[row * 4..][..4],
            WITHIN,
        );
        assert_near(&label, &[person.score], &[scores[row]], WITHIN);
        let answered: Vec<f32> = person
            .keypoints
            .iter()
            .flat_map(|k| {
                let point = k.point.expect("a point");
                [point.x, point.y, k.score]
            })
            .collect();
        assert_near(&label, &answered, &points[row * width..][..width], WITHIN);
    }
    rows
}

/// The product's face quality from the box in pixels (`_quality` of `src/services/engine_faces.py`).
fn quality([x1, y1, x2, y2]: [f32; 4], (width, height): (f32, f32)) -> f32 {
    let (w, h) = (x2 - x1, y2 - y1);
    let size = (w * h / (width * height) * 10.0).clamp(0.0, 1.0);
    let at_edge =
        x1 < width * 0.02 || x2 > width * 0.98 || y1 < height * 0.02 || y2 > height * 0.98;
    let edge = if at_edge { 0.8 } else { 1.0 };
    let aspect = w.min(h) / (w.max(h) + 1e-6);
    (size * edge * aspect).clamp(0.0, 1.0)
}

/// `Faces` against layer 1 as `face_result` maps it: clipped to the picture, a face of no area
/// dropped. A face with no vector is answered with an empty one. Gives the number of faces.
fn check_faces(what: &str, got: &pb::FacesResult, outputs: &Outputs) -> usize {
    let (width, height) = size_of(outputs);
    let pixels = outputs.f32s("face_boxes");
    let scores = outputs.f32s("face_scores");
    let landmarks = outputs.f32s("face_landmarks");
    let vectors = outputs.f32s("face_embeddings");
    let embedded = outputs.bools("face_embedded");
    let judged = outputs.f32s("face_expressions");
    let expressed = outputs.bools("face_expressed");
    let share = |[x1, y1, x2, y2]: [f32; 4]| {
        [x1 / width, y1 / height, x2 / width, y2 / height].map(|v| v.clamp(0.0, 1.0))
    };
    let area = |row: usize| <[f32; 4]>::try_from(&pixels[row * 4..][..4]).expect("four");
    let inside = |row: &usize| {
        let [x1, y1, x2, y2] = share(area(*row));
        x2 > x1 && y2 > y1
    };
    let rows = best_first((0..scores.len()).filter(inside).collect(), &scores);
    assert_eq!(got.faces.len(), rows.len(), "{what}: faces");
    for (face, &row) in got.faces.iter().zip(&rows) {
        let label = format!("{what}: face of row {row}");
        assert_near(&label, &corners(face.r#box), &share(area(row)), WITHIN);
        assert_near(&label, &[face.score], &[scores[row]], WITHIN);
        let wanted = quality(area(row), (width, height));
        assert_near(&label, &[face.quality], &[wanted], QUALITY_WITHIN);
        let five: Vec<f32> = face.five_points.iter().flat_map(|p| [p.x, p.y]).collect();
        let wanted: Vec<f32> = landmarks[row * 10..][..10]
            .iter()
            .enumerate()
            .map(|(at, v)| v / if at % 2 == 0 { width } else { height })
            .collect();
        assert_near(&label, &five, &wanted, WITHIN);
        let identity = face.identity.as_ref().expect("identity was asked");
        if embedded[row] {
            assert_same_vector(&label, &identity.values, &vectors[row * 512..][..512]);
        } else {
            assert!(identity.values.is_empty(), "{label}: a vector of no face");
        }
        match face.expressions {
            Some(e) => assert_near(
                &label,
                &[e.eyes_closed, e.smile],
                &judged[row * 2..][..2],
                WITHIN,
            ),
            None => assert!(!expressed[row], "{label}: judged and not answered"),
        }
    }
    rows.len()
}

/// The lines of layer 1 the product answers: both floors of the product, the engine's order.
fn lines_of(outputs: &Outputs) -> Vec<(String, [f32; 8])> {
    let floors = default_of("text_floors");
    let floor = |name: &str| floors[name].as_f64().expect("a floor") as f32;
    let (min_det, min_rec) = (floor("min_det_score"), floor("min_rec_score"));
    let (width, height) = size_of(outputs);
    let quads = outputs.f32s("ocr_quads");
    let texts = outputs.texts("ocr_texts");
    let scores = outputs.f32s("ocr_scores");
    let detector = outputs.f32s("ocr_det_scores");
    texts
        .into_iter()
        .enumerate()
        .filter(|&(row, _)| detector[row] >= min_det && scores[row] >= min_rec)
        .map(|(row, text)| {
            let quad = std::array::from_fn(|at| {
                let side = if at % 2 == 0 { width } else { height };
                (quads[row * 8 + at] / side).clamp(0.0, 1.0)
            });
            (text, quad)
        })
        .collect()
}

/// `Text` against layer 1: the same texts in the same order at the same places.
fn check_text(what: &str, got: &pb::TextResult, outputs: &Outputs) -> usize {
    let wanted = lines_of(outputs);
    let texts: Vec<&str> = got.lines.iter().map(|line| line.text.as_str()).collect();
    let expected: Vec<&str> = wanted.iter().map(|(text, _)| text.as_str()).collect();
    assert_eq!(texts, expected, "{what}: lines");
    for (line, (text, quad)) in got.lines.iter().zip(&wanted) {
        let q = line.quad.expect("a quad");
        let answered: Vec<f32> = [q.top_left, q.top_right, q.bottom_right, q.bottom_left]
            .into_iter()
            .flat_map(|p| {
                let p = p.expect("a corner");
                [p.x, p.y]
            })
            .collect();
        assert_near(&format!("{what}: {text:?}"), &answered, quad, WITHIN);
    }
    wanted.len()
}

/// The crop vectors of a call against layer 1's, `first_pose` the engine's row the pose boxes begin
/// at. Each vector is its own row's and no other's, so an order moved by one fails.
fn check_crop_vectors(
    what: &str,
    got: &pb::EmbedBoxesResult,
    outputs: &Outputs,
    (detected, people): (&[usize], &[usize]),
) {
    let first_pose = outputs.rows("det_boxes");
    let rows: Vec<(pb::Task, usize)> = detected
        .iter()
        .map(|&row| (pb::Task::Detect, row))
        .chain(people.iter().map(|&row| (pb::Task::Pose, first_pose + row)))
        .collect();
    assert_eq!(got.vectors.len(), rows.len(), "{what}: crop vectors");
    let all = outputs.f32s("crop_embeddings");
    let embedded = outputs.bools("crop_embedded");
    let width = all.len() / embedded.iter().filter(|&&picked| picked).count().max(1);
    // the matrix has a row per box that got a vector, in box order
    let row_of = |row: usize| {
        let before = embedded[..row].iter().filter(|&&picked| picked).count();
        &all[before * width..][..width]
    };
    for (at, (vector, &(task, row))) in got.vectors.iter().zip(&rows).enumerate() {
        let label = format!("{what}: vector {at}, engine row {row}");
        let origin = vector.origin.expect("an origin");
        let within_task = if task == pb::Task::Detect {
            at
        } else {
            at - detected.len()
        };
        assert_eq!(origin.task(), task, "{label}");
        assert_eq!(
            usize::try_from(origin.index).ok(),
            Some(within_task),
            "{label}"
        );
        assert_eq!(vector.embedded, embedded[row], "{label}");
        if !embedded[row] {
            continue;
        }
        let answered = &vector.vector.as_ref().expect("a vector").values;
        assert_same_vector(&label, answered, row_of(row));
    }
}

fn detect_spec(filter: Option<pb::BoxFilter>) -> pb::DetectSpec {
    pb::DetectSpec {
        filter,
        ..Default::default()
    }
}

fn faces_spec() -> pb::FacesSpec {
    pb::FacesSpec {
        identity_vectors: true,
        expressions: true,
        ..Default::default()
    }
}

fn text_spec(max_lines: Option<i32>) -> pb::TextSpec {
    pb::TextSpec { max_lines }
}

/// What the pictures held, so that a run over pictures with nothing in them does not pass.
#[derive(Debug, Default)]
struct Seen {
    detections: usize,
    people: usize,
    faces: usize,
    lines: usize,
    filtered_out: usize,
}

/// One picture through `Analyze` and through each method of its own, against one layer 1 answer.
async fn check_picture(
    card: &Card,
    (name, image): (&str, &Bytes),
    names: &[String],
    seen: &mut Seen,
) {
    let outputs = card.photo(image, &product_plan(), None).await;
    let max_lines = default_of("text")["max_lines"].as_i64().expect("a limit");
    let max_lines = i32::try_from(max_lines).expect("small");
    let mut vision = card.vision();

    let before = card.photos_answered();
    let all = vision
        .analyze(call(pb::AnalyzeRequest {
            image: Some(content(image)),
            detect: Some(detect_spec(None)),
            pose: Some(pb::PoseSpec::default()),
            faces: Some(faces_spec()),
            text: Some(text_spec(Some(max_lines))),
            embed_image: Some(pb::EmbedImageSpec::default()),
            embed_boxes: Some(pb::EmbedBoxesSpec::default()),
            ..Default::default()
        }))
        .await
        .unwrap_or_else(|status| panic!("{name}: Analyze: {status}"))
        .into_inner();
    assert_eq!(card.photos_answered() - before, 1, "{name}: one decode");

    let detect = all.detect.expect("detect");
    let detected = detected_rows(&outputs, |_| true);
    check_detect(name, &detect, &outputs, names, &detected);
    let pose = all.pose.expect("pose");
    let people = check_pose(name, &pose, &outputs);
    seen.detections += detected.len();
    seen.people += people.len();
    seen.faces += check_faces(name, &all.faces.expect("faces"), &outputs);
    seen.lines += check_text(name, &all.text.expect("text"), &outputs);
    let whole = outputs.f32s("whole_embedding");
    let vector = all.embed_image.expect("an image vector").vector;
    assert_same_vector(name, &vector.expect("a vector").values, &whole);
    let vectors = all.embed_boxes.expect("crop vectors");
    check_crop_vectors(name, &vectors, &outputs, (&detected, &people));

    let alone = vision
        .detect(call(pb::DetectRequest {
            image: Some(content(image)),
            spec: Some(detect_spec(None)),
            ..Default::default()
        }))
        .await
        .unwrap_or_else(|status| panic!("{name}: Detect: {status}"))
        .into_inner();
    let result = alone.result.expect("a result");
    check_detect(name, &result, &outputs, names, &detected);
    let alone = vision
        .pose(call(pb::PoseRequest {
            image: Some(content(image)),
            ..Default::default()
        }))
        .await
        .unwrap_or_else(|status| panic!("{name}: Pose: {status}"))
        .into_inner();
    check_pose(name, &alone.result.expect("a result"), &outputs);
    let alone = vision
        .faces(call(pb::FacesRequest {
            image: Some(content(image)),
            spec: Some(faces_spec()),
            ..Default::default()
        }))
        .await
        .unwrap_or_else(|status| panic!("{name}: Faces: {status}"))
        .into_inner();
    check_faces(name, &alone.result.expect("a result"), &outputs);
    let alone = vision
        .embed_image(call(pb::EmbedImageRequest {
            image: Some(content(image)),
            ..Default::default()
        }))
        .await
        .unwrap_or_else(|status| panic!("{name}: EmbedImage: {status}"))
        .into_inner();
    let vector = alone.result.expect("a result").vector.expect("a vector");
    assert_same_vector(name, &vector.values, &whole);

    check_given_boxes(card, (name, image), &detect).await;
    check_class_filter(card, (name, image), (&outputs, names), seen).await;
    check_score_and_count(card, (name, image), (&outputs, names)).await;
}

/// `EmbedBoxes` over boxes the caller names, against the layer 1 plan of stored boxes.
async fn check_given_boxes(card: &Card, (name, image): (&str, &Bytes), detect: &pb::DetectResult) {
    let boxes: Vec<pb::Box> = detect.detections.iter().filter_map(|d| d.r#box).collect();
    if boxes.is_empty() {
        return;
    }
    let stored: Vec<[f64; 4]> = boxes
        .iter()
        .map(|b| [b.x1, b.y1, b.x2, b.y2].map(f64::from))
        .collect();
    let plan = json!({
        "version": 1,
        "branches": ["embed_crops"],
        "crop_embed": embed_specs().1,
    });
    let outputs = card.photo(image, &plan, Some(&stored)).await;
    let answer = card
        .vision()
        .embed_boxes(call(pb::EmbedBoxesRequest {
            image: Some(content(image)),
            spec: Some(pb::EmbedBoxesSpec {
                boxes,
                ..Default::default()
            }),
            ..Default::default()
        }))
        .await
        .unwrap_or_else(|status| panic!("{name}: EmbedBoxes: {status}"))
        .into_inner();
    let result = answer.result.expect("a result");
    assert_eq!(
        result.vectors.len(),
        stored.len(),
        "{name}: one vector a box"
    );
    let all = outputs.f32s("crop_embeddings");
    let width = all.len() / stored.len();
    for (at, vector) in result.vectors.iter().enumerate() {
        let answered = &vector.vector.as_ref().expect("a vector").values;
        if vector.embedded {
            let wanted = &all[at * width..][..width];
            assert_same_vector(&format!("{name}: given box {at}"), answered, wanted);
        }
    }
}

/// A class filter in `Analyze` leaves the other detections without a crop vector, and the vectors
/// that stay are still each their own box's.
///
/// The vectors are held against a plan that embeds the same classes. The FP16 encoder answers a full
/// batch of 32 by other kernels than a smaller one (cosine down to 0.9986), so a plan that embeds
/// every box puts a crop in another batch and asks another question.
async fn check_class_filter(
    card: &Card,
    (name, image): (&str, &Bytes),
    (outputs, names): (&Outputs, &[String]),
    seen: &mut Seen,
) {
    let classes: BTreeSet<i32> = outputs.i32s("det_classes").into_iter().collect();
    let Some(&class) = classes.first() else {
        return;
    };
    if classes.len() < 2 {
        return;
    }
    let wanted = names[usize::try_from(class).expect("a class")].clone();
    let filter = pb::BoxFilter {
        class_names: vec![wanted.clone()],
        ..Default::default()
    };
    let answer = card
        .vision()
        .analyze(call(pb::AnalyzeRequest {
            image: Some(content(image)),
            detect: Some(detect_spec(Some(filter))),
            pose: Some(pb::PoseSpec::default()),
            embed_boxes: Some(pb::EmbedBoxesSpec::default()),
            ..Default::default()
        }))
        .await
        .unwrap_or_else(|status| panic!("{name}: Analyze of {wanted}: {status}"))
        .into_inner();
    let detect = answer.detect.expect("detect");
    let detected = detected_rows(outputs, |row| name_of(outputs, names, row) == wanted);
    check_detect(name, &detect, outputs, names, &detected);
    let people = check_pose(name, &answer.pose.expect("pose"), outputs);
    seen.filtered_out += outputs.rows("det_boxes") - detected.len();
    let vectors = answer.embed_boxes.expect("crop vectors");
    let mut plan = product_plan();
    plan["branches"] = json!(["detect", "pose", "embed_crops"]);
    plan["embed_classes"] = json!([class]);
    // a plan holds no settings of a branch it does not run
    let fields = plan.as_object_mut().expect("a plan");
    fields.retain(|name, _| !["embed", "faces", "expressions", "ocr"].contains(&name.as_str()));
    let same = card.photo(image, &plan, None).await;
    let what = format!("{name}: only {wanted}");
    check_crop_vectors(&what, &vectors, &same, (&detected, &people));
}

/// `score_min` and `max_results` cut inside the engine, which no host test can show. The default
/// detector has no overlap suppression of its own, so what stays is what the score keeps.
async fn check_score_and_count(
    card: &Card,
    (name, image): (&str, &Bytes),
    (outputs, names): (&Outputs, &[String]),
) {
    let scores = outputs.f32s("det_scores");
    if scores.len() < 2 {
        return;
    }
    let mut sorted = scores.clone();
    sorted.sort_by(f32::total_cmp);
    // between two scores, so that no rounding decides a row
    let floor = (sorted[sorted.len() / 2 - 1] + sorted[sorted.len() / 2]) / 2.0;
    if sorted[sorted.len() / 2] - floor <= WITHIN {
        return;
    }
    let score_min = pb::BoxFilter {
        score_min: Some(floor),
        ..Default::default()
    };
    let one = pb::BoxFilter {
        max_results: Some(1),
        ..Default::default()
    };
    let above = detected_rows(outputs, |row| scores[row] >= floor);
    let best = detected_rows(outputs, |_| true)[..1].to_vec();
    for (filter, rows) in [(score_min, above), (one, best)] {
        let answer = card
            .vision()
            .detect(call(pb::DetectRequest {
                image: Some(content(image)),
                spec: Some(detect_spec(Some(filter))),
                ..Default::default()
            }))
            .await
            .unwrap_or_else(|status| panic!("{name}: Detect filtered: {status}"))
            .into_inner();
        let result = answer.result.expect("a result");
        check_detect(name, &result, outputs, names, &rows);
    }
}

/// The token ids the product makes, one row per text of the fixture that the engine takes.
fn token_rows() -> Vec<(String, Vec<i64>)> {
    let fixture: Value = serde_json::from_str(include_str!(
        "../../../../tests/fixtures/vision/token_ids.json"
    ))
    .expect("token_ids.json");
    let cases = fixture["cases"].as_array().expect("cases");
    cases
        .iter()
        // where only `ftfy` changes the ids the engine is known to differ (svc-tokenizer), and a
        // blank text is refused
        .filter(|case| case["pe"]["known_difference"] != true)
        .filter_map(|case| {
            let text = case["text"].as_str().expect("a text");
            let ids = case["pe"]["ids"].as_array().expect("ids");
            let ids = ids.iter().map(|id| id.as_i64().expect("an id")).collect();
            (!text.trim().is_empty() && text.len() <= 2048).then(|| (text.to_owned(), ids))
        })
        .collect()
}

/// `EmbedText` against the text tower fed the product's ids, and `Score` against the two vectors.
async fn check_words(card: &Card, image: &Bytes) {
    let rows = token_rows();
    assert!(rows.len() > 300, "{} token cases", rows.len());
    let mut first: Vec<(String, Vec<f32>)> = Vec::new();
    for chunk in rows.chunks(TEXT_BATCH) {
        let context = chunk[0].1.len();
        let ids: Vec<u8> = chunk
            .iter()
            .flat_map(|(_, ids)| ids.iter().flat_map(|id| id.to_le_bytes()))
            .collect();
        let shape = vec![
            i64::try_from(chunk.len()).expect("small"),
            i64::try_from(context).expect("small"),
        ];
        let input = ("text_tokens", "INT64", shape, Bytes::from(ids));
        let tower = card.infer("pe_text_encoder", vec![input]).await;
        let wanted = tower.f32s("text_embeddings");
        let width = wanted.len() / chunk.len();
        let answer = card
            .vision()
            .embed_text(call(pb::EmbedTextRequest {
                texts: chunk.iter().map(|(text, _)| text.clone()).collect(),
                ..Default::default()
            }))
            .await
            .unwrap_or_else(|status| panic!("EmbedText: {status}"))
            .into_inner();
        assert_eq!(answer.vectors.len(), chunk.len(), "one vector a text");
        for (at, ((text, _), got)) in chunk.iter().zip(&answer.vectors).enumerate() {
            let got = &got.vector.as_ref().expect("a vector").values;
            assert_same_vector(&format!("{text:?}"), got, &wanted[at * width..][..width]);
            if first.len() < 3 {
                first.push((text.clone(), got.clone()));
            }
        }
    }
    let mut vision = card.vision();
    let picture = vision
        .embed_image(call(pb::EmbedImageRequest {
            image: Some(content(image)),
            ..Default::default()
        }))
        .await
        .expect("EmbedImage")
        .into_inner()
        .result
        .and_then(|result| result.vector)
        .expect("a vector");
    let scored = vision
        .score(call(pb::ScoreRequest {
            images: vec![content(image)],
            texts: first.iter().map(|(text, _)| text.clone()).collect(),
            ..Default::default()
        }))
        .await
        .expect("Score")
        .into_inner();
    assert_eq!(scored.image_status.len(), 1);
    assert_eq!(scored.image_status[0].state(), pb::ItemState::Ok);
    let wanted: Vec<f32> = first
        .iter()
        .map(|(_, text)| dot(&unit(&picture.values), &unit(text)))
        .collect();
    assert_near("Score", &scored.similarities, &wanted, WITHIN);
}

#[tokio::test(flavor = "multi_thread")]
#[ignore = "needs a card: scripts/test/gpu_device_tests.sh runs it"]
async fn each_method_answers_what_the_product_plan_answers_over_the_tensor_route() {
    gpu_parity::inputs::require_gpu_switch();
    let root = models();
    let detector = default_of("detector")["model"]
        .as_str()
        .expect("a model name")
        .to_owned();
    let labels = root.join(&detector).join("labels.txt");
    let names: Vec<String> = std::fs::read_to_string(&labels)
        .unwrap_or_else(|e| panic!("{}: {e}", labels.display()))
        .lines()
        .map(str::to_owned)
        .collect();
    let pictures = pictures();
    let card = Card::start(&root, &start_list()).await;

    let mut seen = Seen::default();
    for (name, image) in &pictures {
        check_picture(&card, (name, image), &names, &mut seen).await;
    }
    // with `max_lines` unset the engine asks for every line, a plan the product never sends
    let (name, card_of_lines) = pictures.last().expect("the card of lines");
    let unlimited = card
        .vision()
        .text(call(pb::TextRequest {
            images: vec![content(card_of_lines)],
            spec: Some(text_spec(None)),
            ..Default::default()
        }))
        .await
        .unwrap_or_else(|status| panic!("{name}: Text: {status}"))
        .into_inner();
    let mut plan = default_of("text");
    plan["max_lines"] = json!(4096);
    let plan = json!({"version": 1, "branches": ["ocr"], "ocr": plan});
    let outputs = card.photo(card_of_lines, &plan, None).await;
    let page = unlimited.pages[0].result.as_ref().expect("a page");
    assert!(check_text(name, page, &outputs) > 0, "{name}: no line read");

    check_words(&card, &pictures[0].1).await;
    card.close().await;
    assert!(
        seen.detections > 0
            && seen.people > 0
            && seen.faces > 0
            && seen.lines > 0
            && seen.filtered_out > 0,
        "the pictures must show objects of two classes, people, faces and text: {seen:?}"
    );
}

/// Faces, text and vector of each frame of a clip, against layer 1 over the picture of that frame.
#[tokio::test(flavor = "multi_thread")]
#[ignore = "needs a card: scripts/test/gpu_device_tests.sh runs it"]
async fn a_frame_of_a_clip_has_what_the_product_plan_finds_on_the_same_decoded_frame() {
    gpu_parity::inputs::require_gpu_switch();
    let max_lines = default_of("text")["max_lines"].as_i64().expect("a limit");
    let max_lines = i32::try_from(max_lines).expect("small");
    let taken = clips::Taken::new();
    let card = Card::with_clips(&models(), &start_list(), &taken).await;
    // the faces of all the clips, and the lines of the last one, the card
    let (mut faces, mut lines) = (0, 0);
    for path in clips::clips() {
        let asked = pb::VideoStart {
            sampling: Some(pb::Sampling {
                max_frames: FRAMES,
                ..Default::default()
            }),
            faces: Some(faces_spec()),
            text: Some(text_spec(Some(max_lines))),
            embed_frame: Some(pb::EmbedImageSpec::default()),
            ..Default::default()
        };
        let frames = taken.frames(&card, &path, asked).await;
        assert!(!frames.is_empty(), "{}: no frame", path.display());
        lines = 0;
        for (frame, picture) in frames {
            let what = format!("{} at {:?}", path.display(), frame.time_offset);
            let failed = |o: &pb::TaskOutcome| o.state() != pb::TaskState::Ok;
            assert!(
                !frame.outcomes.iter().any(failed),
                "{what}: {:?}",
                frame.outcomes
            );
            let outputs = card.photo(&picture, &product_plan(), None).await;
            let size = frame.image.as_ref().expect("the picture's facts");
            let size = (size.width_px as f32, size.height_px as f32);
            assert_eq!(size, size_of(&outputs), "{what}");
            faces += check_faces(&what, &frame.faces.expect("faces"), &outputs);
            lines += check_text(&what, &frame.text.expect("text"), &outputs);
            let vector = frame.embed_frame.expect("a vector").vector;
            let whole = outputs.f32s("whole_embedding");
            assert_same_vector(&what, &vector.expect("a vector").values, &whole);
        }
    }
    card.close().await;
    assert!(faces > 0, "the clips of the list must show faces");
    assert!(
        lines > 0,
        "the turned card of lines is read: it was shown upright"
    );
}

const CLASSIFIER: &str = "classifier_under_test";

#[tokio::test(flavor = "multi_thread")]
#[ignore = "needs a card: scripts/test/gpu_device_tests.sh runs it"]
async fn classify_answers_what_the_crop_classifier_branch_answers() {
    gpu_parity::inputs::require_gpu_switch();
    let source = gpu_parity::inputs::required_path(
        "OP_CLS_TEST_MODEL_DIR",
        "the folder of one converted classify model (model.json and its weights)",
    );
    let manifest = Manifest::read(&source).expect("model.json");
    let spec = Spec::from_manifest(&manifest).expect("a built-in template");
    assert_eq!(spec.task, Task::Classify, "{}", manifest.name);
    let side = default_of("classify")["size"].as_u64().expect("a size");
    let side = usize::try_from(side).expect("small");
    let classes = manifest.class_names.len();
    let root = classifier_repository(CLASSIFIER, &source, &manifest, ((side, side), classes));
    let (_, image) = pictures().swap_remove(0);
    let card = Card::start(root.path(), &[CLASSIFIER.to_owned()]).await;

    let boxes = [[0.0, 0.0, 1.0, 1.0], [0.25, 0.25, 0.75, 0.75]];
    let mut branch = default_of("classify");
    branch["model"] = json!(CLASSIFIER);
    branch["batch"] = json!(1);
    branch["top_k"] = json!(2);
    let plan = json!({"version": 1, "branches": ["classify_crops"], "crop_classify": branch});
    let stored = boxes.map(|b| b.map(f64::from));
    let outputs = card.photo(&image, &plan, Some(&stored)).await;
    let answer = card
        .vision()
        .classify(call(pb::ClassifyRequest {
            image: Some(content(&image)),
            spec: Some(pb::ClassifySpec {
                model: CLASSIFIER.to_owned(),
                boxes: boxes
                    .map(|[x1, y1, x2, y2]: [f32; 4]| pb::Box { x1, y1, x2, y2 })
                    .to_vec(),
                top_k: 2,
            }),
            ..Default::default()
        }))
        .await
        .unwrap_or_else(|status| panic!("Classify: {status}"))
        .into_inner();
    let ids = outputs.i32s("crop_class_ids");
    let scores = outputs.f32s("crop_class_scores");
    let regions = answer.result.expect("a result").regions;
    assert_eq!(regions.len(), boxes.len());
    let top = scores.len() / boxes.len();
    for (at, region) in regions.iter().enumerate() {
        assert!(region.classified, "box {at}");
        assert_eq!(region.classes.len(), top, "box {at}");
        for (rank, class) in region.classes.iter().enumerate() {
            let id = usize::try_from(ids[at * top + rank]).expect("a class");
            assert_eq!(class.class_name, manifest.class_names[id], "box {at}");
            let wanted = [scores[at * top + rank]];
            assert_near("Classify", &[class.score], &wanted, WITHIN);
        }
    }
    card.close().await;
}
