//! The vision service's names and mapping (plan 38, card `svc-map`): every golden of
//! `tests/fixtures/vision/mapping/` (made from the product's own readers of the same tensors), and
//! what no product function does: limits, the class filter, faults, statuses and settings. No card.

use std::path::Path;
use std::sync::Arc;

use bytes::Bytes;
use frame_engine::front::vision::labels::{COCO_KEYPOINTS, Labels, LabelsError, model_ref};
use frame_engine::front::vision::map::{
    Answered, FaceModels, Filter, Floors, MapFault, Region, box_vectors, branch_outcome, classes,
    detections, faces, image_vector, people, photo_refusal, text, unit,
};
use frame_engine::front::vision::spaces::{Spaces, SpacesError, Subject};
use frame_engine::pipeline::Tensor;
use frame_engine::wire::branch_status::{BranchState, DEPENDENCY_FAILED, MODEL_ERROR};
use frame_engine::wire::contract;
use op_vision_proto::reason::Reason;
use op_vision_proto::v1beta1 as pb;
use serde_json::{Value, json};
use tempfile::TempDir;

type Outputs = Vec<(String, Tensor)>;

const TOLERANCE: f64 = 1e-6;

fn golden(name: &str) -> Vec<Value> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../../tests/fixtures/vision/mapping")
        .join(name);
    let text = std::fs::read_to_string(&path).expect("golden file");
    let document: Value = serde_json::from_str(&text).expect("golden JSON");
    let cases = document["cases"].as_array().expect("cases").clone();
    assert!(!cases.is_empty(), "{name} holds no case");
    cases
}

fn array(value: &Value) -> &[Value] {
    value.as_array().expect("an array")
}

fn number(value: &Value) -> f64 {
    value.as_f64().expect("a number")
}

fn integer(value: &Value) -> i64 {
    value
        .as_i64()
        .unwrap_or_else(|| i64::from(value.as_bool().expect("a whole number or a flag")))
}

fn numbers(value: &Value) -> Vec<f64> {
    array(value).iter().map(number).collect()
}

/// A float of a golden tensor: `null` is NaN.
fn float(value: &Value) -> f64 {
    value.as_f64().unwrap_or(f64::NAN)
}

fn tensor(spec: &Value) -> (String, Tensor) {
    let shape: Vec<i64> = array(&spec["shape"]).iter().map(integer).collect();
    let data = array(&spec["data"]);
    let tensor = match spec["datatype"].as_str().expect("datatype") {
        "FP32" => Tensor::Fp32 {
            shape,
            data: data.iter().map(|v| float(v) as f32).collect(),
        },
        "FP64" => Tensor::Fp64 {
            shape,
            data: data.iter().map(float).collect(),
        },
        "INT32" => Tensor::Int32 {
            shape,
            data: data
                .iter()
                .map(|v| i32::try_from(integer(v)).expect("int32"))
                .collect(),
        },
        "INT64" => Tensor::Int64 {
            shape,
            data: data.iter().map(integer).collect(),
        },
        "BOOL" => Tensor::Bool {
            shape,
            data: data.iter().map(|v| integer(v) != 0).collect(),
        },
        "BYTES" => Tensor::Bytes(
            data.iter()
                .map(|v| Bytes::from(v.as_str().expect("text").to_owned()))
                .collect(),
        ),
        other => panic!("datatype {other}"),
    };
    (spec["name"].as_str().expect("name").to_owned(), tensor)
}

fn tensors(case: &Value) -> Outputs {
    array(&case["tensors"]).iter().map(tensor).collect()
}

fn answered(outputs: &Outputs) -> Answered<'_> {
    Answered::of(outputs).expect("a size")
}

#[track_caller]
fn close(got: f32, wanted: f64, what: &str) {
    assert!(
        (f64::from(got) - wanted).abs() <= TOLERANCE,
        "{what}: {got} is not {wanted}"
    );
}

#[track_caller]
fn close_all(got: &[f32], wanted: &[f64], what: &str) {
    assert_eq!(got.len(), wanted.len(), "{what}: count");
    for (g, w) in got.iter().zip(wanted) {
        close(*g, *w, what);
    }
}

fn corners(area: Option<pb::Box>) -> [f32; 4] {
    let b = area.expect("a box");
    [b.x1, b.y1, b.x2, b.y2]
}

/// A manifest of the repository's tiny detector with these class names.
fn manifest(names: &[&str]) -> String {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../yolors/tests/fixtures/tiny_detect");
    let text = std::fs::read_to_string(path.join("model.json")).expect("the tiny manifest");
    let mut value: Value = serde_json::from_str(&text).expect("JSON");
    value["class_names"] = json!(names);
    value["num_classes"] = json!(names.len());
    value.to_string()
}

fn install(root: &Path, model: &str, version: u32, names: &[&str]) {
    let folder = root.join(model).join(version.to_string());
    std::fs::create_dir_all(&folder).expect("version folder");
    std::fs::write(folder.join("model.json"), manifest(names)).expect("manifest");
}

fn labels_of(names: &[&str]) -> (TempDir, Arc<Labels>) {
    let root = TempDir::new().expect("temp dir");
    install(root.path(), "made_up", 1, names);
    let labels = Labels::of(root.path(), "made_up").expect("labels");
    (root, labels)
}

fn golden_labels(case: &Value) -> (TempDir, Arc<Labels>) {
    let names: Vec<&str> = array(&case["labels"]["names"])
        .iter()
        .map(|v| v.as_str().expect("a name"))
        .collect();
    labels_of(&names)
}

fn every_row(labels: &Labels) -> Filter {
    Filter::of(None, labels).expect("no names to know")
}

#[test]
fn detect_matches_every_golden() {
    for case in golden("detect.json") {
        let name = case["name"].as_str().expect("name");
        let (_root, labels) = golden_labels(&case);
        let outputs = tensors(&case);
        let (got, _) = detections(&answered(&outputs), &labels, &every_row(&labels)).expect(name);
        let wanted = array(&case["answer"]["detections"]);
        assert_eq!(got.detections.len(), wanted.len(), "{name}");
        for (g, w) in got.detections.iter().zip(wanted) {
            assert_eq!(
                g.class_name,
                w["class_name"].as_str().expect("name"),
                "{name}"
            );
            close(g.score, number(&w["confidence"]), name);
            let box_wanted = ["x1", "y1", "x2", "y2"].map(|k| number(&w[k]));
            close_all(&corners(g.r#box), &box_wanted, name);
        }
        let model = got.model.expect("model");
        assert_eq!(model.name, "made_up", "{name}");
        assert_eq!(model.revision.len(), 64, "{name}");
    }
}

/// The spaces of a deployment with no model setting.
fn shipped() -> Spaces {
    Spaces::from_settings(&|_| None).expect("the embedded file")
}

fn face_models() -> FaceModels {
    let model = |name: &str| pb::ModelRef {
        name: name.to_owned(),
        revision: "r".to_owned(),
    };
    let spaces = shipped();
    let space = spaces.face();
    FaceModels {
        models: vec![model("detector"), model(&space.image_model)],
        identity_space: space.message(model(&space.image_model)),
    }
}

fn face_spec(identity_vectors: bool, expressions: bool) -> pb::FacesSpec {
    pb::FacesSpec {
        identity_vectors,
        expressions,
        ..pb::FacesSpec::default()
    }
}

/// Holds the faces `got` to the product's answer `wanted`, face by face.
fn faces_equal(got: &[&pb::Face], wanted: &Value, name: &str) {
    let boxes = array(&wanted["face_boxes"]);
    assert_eq!(got.len(), boxes.len(), "{name}: faces");
    let (height, width) = (
        number(&wanted["orig_shape"][0]),
        number(&wanted["orig_shape"][1]),
    );
    assert!(height > 0.0 && width > 0.0, "{name}");
    for (at, face) in got.iter().enumerate() {
        close_all(&corners(face.r#box), &numbers(&boxes[at]), name);
        close(face.score, number(&wanted["face_scores"][at]), name);
        close(face.quality, number(&wanted["face_quality"][at]), name);
        let points: Vec<f32> = face.five_points.iter().flat_map(|p| [p.x, p.y]).collect();
        close_all(&points, &numbers(&wanted["face_landmarks"][at]), name);
        let sharpness = f64::from(face.sharpness.expect("sharpness"));
        let product = number(&wanted["face_sharpness"][at]);
        assert!(
            (sharpness - product).abs() <= TOLERANCE * product.abs().max(1.0),
            "{name}: sharpness {sharpness} is not {product} (face {at})"
        );
    }
}

#[test]
fn faces_match_every_golden() {
    let made_by = face_models();
    for case in golden("faces.json") {
        let name = case["name"].as_str().expect("name");
        let expressions = case["expressions"].as_bool().expect("flag");
        let outputs = tensors(&case);
        let answer = answered(&outputs);

        let plain = faces(&answer, &face_spec(false, expressions), &made_by).expect(name);
        let all: Vec<&pb::Face> = plain.faces.iter().collect();
        faces_equal(&all, &case["without_vectors"], name);
        assert!(plain.identity_space.is_none(), "{name}");
        assert!(all.iter().all(|f| f.identity.is_none()), "{name}");
        let overflowed = case["tensors"]
            .as_array()
            .and_then(|t| t.iter().find(|t| t["name"] == "face_overflow"))
            .is_some_and(|t| integer(&t["data"][0]) > 0);
        assert_eq!(plain.truncated, overflowed, "{name}");
        for (at, face) in plain.faces.iter().enumerate() {
            let score = |column: &str| case["without_vectors"][column][at].as_f64();
            match face.expressions {
                Some(e) => {
                    close(
                        e.eyes_closed,
                        score("face_eyes_closed").expect("judged"),
                        name,
                    );
                    close(e.smile, score("face_smile").expect("judged"), name);
                }
                None => assert!(
                    !expressions || score("face_eyes_closed").is_none(),
                    "{name}: face {at} has scores"
                ),
            }
        }

        let identified = faces(&answer, &face_spec(true, expressions), &made_by).expect(name);
        assert_eq!(identified.faces.len(), plain.faces.len(), "{name}");
        assert_eq!(
            identified.identity_space,
            Some(made_by.identity_space.clone())
        );
        let with: Vec<&pb::Face> = identified
            .faces
            .iter()
            .filter(|f| {
                !f.identity
                    .as_ref()
                    .expect("a vector message")
                    .values
                    .is_empty()
            })
            .collect();
        faces_equal(&with, &case["with_vectors"], name);
        for (at, face) in with.iter().enumerate() {
            let vector = &face.identity.as_ref().expect("vector").values;
            let wanted = numbers(&case["with_vectors"]["face_embeddings"][at]);
            close_all(vector, &wanted, name);
        }
    }
}

#[test]
fn text_matches_every_golden() {
    for case in golden("text.json") {
        let name = case["name"].as_str().expect("name");
        let shipped = Floors::shipped().expect("the embedded file");
        close(
            shipped.min_det_score,
            number(&case["floors"]["min_det_score"]),
            name,
        );
        close(
            shipped.min_rec_score,
            number(&case["floors"]["min_rec_score"]),
            name,
        );
        let every = Floors {
            min_det_score: 0.0,
            min_rec_score: 0.0,
        };
        let outputs = tensors(&case);
        let answer = answered(&outputs);
        let (width, height) = answer.size;
        for (floors, key) in [(every, "all_lines"), (shipped, "at_floors")] {
            let got = text(&answer, &pb::TextSpec::default(), floors, Vec::new()).expect(name);
            let wanted = &case[key];
            let texts: Vec<&str> = got.lines.iter().map(|l| l.text.as_str()).collect();
            let product: Vec<&str> = array(&wanted["texts"])
                .iter()
                .map(|v| v.as_str().expect("text"))
                .collect();
            assert_eq!(texts, product, "{name} {key}");
            assert!(!got.truncated, "{name} {key}");
            for (at, line) in got.lines.iter().enumerate() {
                close(line.score, number(&wanted["rec_scores"][at]), name);
                close(line.detector_score, number(&wanted["det_scores"][at]), name);
                let q = line.quad.expect("quad");
                let points = [q.top_left, q.top_right, q.bottom_right, q.bottom_left]
                    .into_iter()
                    .flat_map(|p| {
                        let p = p.expect("point");
                        [p.x, p.y]
                    })
                    .collect::<Vec<f32>>();
                let shares: Vec<f64> = numbers(&wanted["boxes"][at])
                    .iter()
                    .enumerate()
                    .map(|(i, v)| v / f64::from(if i % 2 == 0 { width } else { height }))
                    .collect();
                close_all(&points, &shares, name);
            }
        }
    }
}

#[test]
fn pose_matches_every_golden() {
    for case in golden("pose.json") {
        let name = case["name"].as_str().expect("name");
        let (_root, labels) = golden_labels(&case);
        let outputs = tensors(&case);
        let (got, _) = people(&answered(&outputs), &labels, &every_row(&labels)).expect(name);
        let wanted = array(&case["answer"]);
        assert_eq!(got.people.len(), wanted.len(), "{name}");
        let points = usize::try_from(integer(&case["keypoint_count"])).expect("count");
        for (person, w) in got.people.iter().zip(wanted) {
            close_all(&corners(person.r#box), &numbers(&w["box"]), name);
            close(person.score, number(&w["score"]), name);
            let flat: Vec<f32> = person
                .keypoints
                .iter()
                .flat_map(|k| {
                    let p = k.point.expect("point");
                    [p.x, p.y, k.score]
                })
                .collect();
            close_all(&flat, &numbers(&w["keypoints"]), name);
            let names: Vec<&str> = person.keypoints.iter().map(|k| k.name.as_str()).collect();
            if points == 17 {
                assert_eq!(names, COCO_KEYPOINTS, "{name}");
            } else {
                assert_eq!(names, vec![""; points], "{name}");
            }
        }
    }
}

fn whole_picture(count: usize) -> Vec<Region> {
    vec![
        Region {
            area: None,
            origin: None
        };
        count
    ]
}

#[test]
fn classify_matches_every_golden() {
    for case in golden("classify.json") {
        let name = case["name"].as_str().expect("name");
        let (_root, labels) = golden_labels(&case);
        let outputs = tensors(&case);
        let wanted = array(&case["answer"]);
        let got = classes(
            &answered(&outputs),
            &labels,
            &whole_picture(wanted.len()),
            false,
        )
        .expect(name);
        assert_eq!(got.regions.len(), wanted.len(), "{name}");
        for (region, w) in got.regions.iter().zip(wanted) {
            assert_eq!(region.classified, !w.is_null(), "{name}");
            if let Some(best) = region.classes.first() {
                assert_eq!(best.class_name, w["name"].as_str().expect("name"), "{name}");
                close(best.score, number(&w["confidence"]), name);
                assert_eq!(
                    region.classes.len(),
                    usize::try_from(integer(&case["top_k"])).expect("top_k"),
                    "{name}"
                );
            } else {
                assert!(w.is_null(), "{name}");
            }
        }
    }
}

#[test]
fn unit_length_matches_every_golden() {
    for case in golden("vectors.json") {
        let name = case["name"].as_str().expect("name");
        let width = usize::try_from(integer(&case["shape"][1])).expect("width");
        let data: Vec<f32> = array(&case["data"])
            .iter()
            .map(|v| float(v) as f32)
            .collect();
        let wanted = array(&case["answer"]);
        assert_eq!(data.len(), width * wanted.len(), "{name}");
        for (row, w) in data.chunks(width).zip(wanted) {
            let product = numbers(w);
            match unit(row) {
                Some(got) => close_all(&got, &product, name),
                None => assert!(product.iter().all(|v| *v == 0.0), "{name}: {row:?}"),
            }
        }
    }
}

#[test]
fn a_replaced_model_gives_its_new_names() {
    let (root, first) = labels_of(&["cat", "dog"]);
    assert_eq!(first.name(1), Some("dog"));
    // The same version folder, written again.
    install(root.path(), "made_up", 1, &["cat", "wolf"]);
    let second = Labels::of(root.path(), "made_up").expect("labels");
    assert_eq!(second.name(1), Some("wolf"));
    assert_ne!(first.model_ref().revision, second.model_ref().revision);
    // A newer version folder.
    install(root.path(), "made_up", 2, &["cat", "fox"]);
    let third = Labels::of(root.path(), "made_up").expect("labels");
    assert_eq!(third.name(1), Some("fox"));
    assert_eq!(
        model_ref(root.path(), "made_up").expect("ref"),
        third.model_ref()
    );
    assert_eq!(third.name(2), None);
    assert_eq!(third.name(-1), None);
}

#[test]
fn a_promoted_models_names_are_the_products() {
    let (root, weights) = labels_of(&["class0", "class1"]);
    assert_eq!(weights.name(1), Some("class1"), "no class name file");
    let file = root.path().join("made_up/labels.txt");
    std::fs::write(&file, "sedan\n pickup truck \n").expect("labels.txt");
    let promoted = Labels::of(root.path(), "made_up").expect("labels");
    assert_eq!(promoted.name(0), Some("sedan"));
    assert_eq!(promoted.name(1), Some("pickup truck"));
    assert!(!promoted.has("class1"));
    assert_eq!(promoted.model_ref(), weights.model_ref(), "same weights");
    // the file alone is written again
    std::fs::write(&file, "sedan\n\n").expect("labels.txt");
    let renamed = Labels::of(root.path(), "made_up").expect("labels");
    assert_eq!(renamed.name(1), None, "a blank line names nothing");
    std::fs::write(&file, "\n").expect("labels.txt");
    assert_eq!(
        Labels::of(root.path(), "made_up").expect_err("no names"),
        LabelsError::NoNames("made_up".to_owned())
    );
}

#[test]
fn a_model_without_names_is_refused() {
    let root = TempDir::new().expect("temp dir");
    install(root.path(), "nameless", 1, &[]);
    let refused = Labels::of(root.path(), "nameless").expect_err("no names");
    assert_eq!(refused, LabelsError::NoNames("nameless".to_owned()));
    assert_eq!(LabelsError::REASON, Reason::ModelNotInstalled);
    for absent in ["absent", "../nameless"] {
        assert!(Labels::of(root.path(), absent).is_err(), "{absent}");
    }
}

/// Three boxes of a 100 by 100 picture, classes 0, 1, 0, scores rising with no order kept.
fn three_boxes() -> Outputs {
    vec![
        tensor(&json!({"name": "size", "datatype": "INT32", "shape": [2], "data": [100, 100]})),
        tensor(
            &json!({"name": "det_boxes", "datatype": "FP32", "shape": [3, 4],
            "data": [0, 0, 10, 10, 10, 10, 20, 20, 20, 20, 30, 30]}),
        ),
        tensor(
            &json!({"name": "det_scores", "datatype": "FP32", "shape": [3],
            "data": [0.5, 0.9, 0.7]}),
        ),
        tensor(
            &json!({"name": "det_classes", "datatype": "INT32", "shape": [3],
            "data": [0, 1, 0]}),
        ),
        tensor(&json!({"name": "letterbox", "datatype": "FP64", "shape": [3], "data": [1, 0, 0]})),
    ]
}

fn detected(outputs: &Outputs, labels: &Labels, filter: &pb::BoxFilter) -> Vec<(String, f32)> {
    let filter = Filter::of(Some(filter), labels).expect("known names");
    detections(&answered(outputs), labels, &filter)
        .expect("detections")
        .0
        .detections
        .into_iter()
        .map(|d| (d.class_name, d.score))
        .collect()
}

#[test]
fn detections_are_filtered_ranked_and_cut() {
    let (_root, labels) = labels_of(&["cat", "dog"]);
    let outputs = three_boxes();
    let cat = |score: f32| ("cat".to_owned(), score);
    let dog = |score: f32| ("dog".to_owned(), score);
    assert_eq!(
        detected(&outputs, &labels, &pb::BoxFilter::default()),
        [dog(0.9), cat(0.7), cat(0.5)]
    );
    let cats = pb::BoxFilter {
        class_names: vec!["cat".to_owned()],
        max_results: Some(1),
        ..pb::BoxFilter::default()
    };
    assert_eq!(detected(&outputs, &labels, &cats), [cat(0.7)]);
    // the row of each in the engine's answer, which a crop of it is found by
    let (_, rows) = detections(&answered(&outputs), &labels, &every_row(&labels)).expect("rows");
    assert_eq!(rows, [1, 2, 0]);
    let unknown = pb::BoxFilter {
        class_names: vec!["cat".to_owned(), "cow".to_owned()],
        ..pb::BoxFilter::default()
    };
    assert_eq!(
        Filter::of(Some(&unknown), &labels),
        Err(Reason::ClassNameUnknown)
    );
}

#[test]
fn a_class_number_without_a_name_is_a_fault() {
    let (_root, labels) = labels_of(&["cat"]);
    let outputs = three_boxes();
    let fault = detections(&answered(&outputs), &labels, &every_row(&labels)).expect_err("dog");
    assert_eq!(
        fault,
        MapFault::ClassName {
            model: "made_up".to_owned(),
            class: 1
        }
    );
    assert_eq!(MapFault::REASON, Reason::EngineFault);

    let case = golden("classify.json").remove(0);
    let outputs = tensors(&case);
    let regions = whole_picture(array(&case["answer"]).len());
    let fault = classes(&answered(&outputs), &labels, &regions, false).expect_err("no name");
    assert!(matches!(fault, MapFault::ClassName { .. }), "{fault}");

    let case = golden("pose.json").remove(0);
    let mut outputs = tensors(&case);
    replace(
        &mut outputs,
        &json!({"name": "pose_classes", "datatype": "INT32", "shape": [2], "data": [0, 7]}),
    );
    let fault = people(&answered(&outputs), &labels, &every_row(&labels)).expect_err("class 7");
    assert!(
        matches!(fault, MapFault::ClassName { class: 7, .. }),
        "{fault}"
    );
}

fn replace(outputs: &mut Outputs, spec: &Value) {
    let (name, tensor) = tensor(spec);
    outputs.retain(|(held, _)| *held != name);
    outputs.push((name, tensor));
}

#[test]
fn a_missing_or_misshapen_output_is_a_fault_never_an_empty_answer() {
    let (_root, labels) = labels_of(&["cat", "dog"]);
    let fault_of = |outputs: &Outputs| {
        detections(&answered(outputs), &labels, &every_row(&labels)).expect_err("a fault")
    };
    for name in ["det_boxes", "det_scores", "det_classes", "letterbox"] {
        let mut outputs = three_boxes();
        outputs.retain(|(held, _)| held != name);
        assert_eq!(fault_of(&outputs), MapFault::Missing(name));
    }
    for bad in [
        json!({"name": "det_boxes", "datatype": "FP32", "shape": [3, 3],
            "data": [0, 0, 0, 0, 0, 0, 0, 0, 0]}),
        json!({"name": "det_scores", "datatype": "FP32", "shape": [2], "data": [0.5, 0.9]}),
        json!({"name": "det_classes", "datatype": "FP32", "shape": [3], "data": [0, 1, 0]}),
        json!({"name": "letterbox", "datatype": "FP64", "shape": [2], "data": [1, 0]}),
    ] {
        let mut outputs = three_boxes();
        replace(&mut outputs, &bad);
        let fault = fault_of(&outputs);
        assert!(
            matches!(fault, MapFault::Shape { .. } | MapFault::Datatype { .. }),
            "{bad}: {fault}"
        );
    }
    let mut unsized_answer = three_boxes();
    unsized_answer.retain(|(name, _)| name != "size");
    assert_eq!(
        Answered::of(&unsized_answer).map(|a| a.size),
        Err(MapFault::Missing("size"))
    );
}

#[test]
fn faces_past_max_faces_are_cut() {
    let case = golden("faces.json").remove(1);
    let outputs = tensors(&case);
    let spec = pb::FacesSpec {
        max_faces: Some(2),
        ..pb::FacesSpec::default()
    };
    let got = faces(&answered(&outputs), &spec, &face_models()).expect("faces");
    let scores: Vec<f32> = got.faces.iter().map(|f| f.score).collect();
    assert_eq!(scores, [0.98, 0.7]);
    assert!(got.truncated);
}

#[test]
fn lines_past_max_lines_lose_the_weakest_and_quads_stay_inside() {
    let outputs: Outputs = [
        json!({"name": "size", "datatype": "INT32", "shape": [2], "data": [100, 50]}),
        json!({"name": "ocr_quads", "datatype": "FP32", "shape": [3, 8], "data": [
            -5, -1, 120, 0, 110, 60, 0, 55,
            0, 0, 10, 0, 10, 10, 0, 10,
            0, 0, 10, 0, 10, 10, 0, 10]}),
        json!({"name": "ocr_texts", "datatype": "BYTES", "shape": [3],
            "data": ["first", "weak", "last"]}),
        json!({"name": "ocr_scores", "datatype": "FP32", "shape": [3], "data": [0.9, 0.9, 0.9]}),
        json!({"name": "ocr_det_scores", "datatype": "FP32", "shape": [3],
            "data": [0.7, 0.6, 0.9]}),
        json!({"name": "ocr_overflow", "datatype": "INT32", "shape": [1], "data": [0]}),
    ]
    .iter()
    .map(tensor)
    .collect();
    let spec = pb::TextSpec { max_lines: Some(2) };
    let floors = Floors::shipped().expect("the embedded file");
    let got = text(&answered(&outputs), &spec, floors, Vec::new()).expect("text");
    let texts: Vec<&str> = got.lines.iter().map(|l| l.text.as_str()).collect();
    assert_eq!(texts, ["first", "last"]);
    assert!(got.truncated);
    let q = got.lines[0].quad.expect("quad");
    let at = |p: Option<pb::Point>| {
        let p = p.expect("point");
        (p.x, p.y)
    };
    assert_eq!(at(q.top_left), (0.0, 0.0));
    assert_eq!(at(q.top_right), (1.0, 0.0));
    assert_eq!(at(q.bottom_right), (1.0, 1.0));
    assert_eq!(at(q.bottom_left), (0.0, 1.0));
}

#[test]
fn box_vectors_say_which_boxes_have_none() {
    let spaces = shipped();
    let space = spaces.named("pe_core_l14_crop224_v1").expect("space");
    let mut space = space.message(pb::ModelRef::default());
    space.dimension = 2;
    let regions: Vec<Region> = (0..3)
        .map(|index| Region {
            area: Some(pb::Box::default()),
            origin: Some(pb::BoxOrigin { task: 0, index }),
        })
        .collect();
    let mut outputs: Outputs = [
        json!({"name": "size", "datatype": "INT32", "shape": [2], "data": [10, 10]}),
        json!({"name": "crop_embeddings", "datatype": "FP32", "shape": [2, 2],
            "data": [0, 0, 3, 4]}),
        json!({"name": "crop_embedded", "datatype": "BOOL", "shape": [3],
            "data": [true, false, true]}),
    ]
    .iter()
    .map(tensor)
    .collect();
    let got = box_vectors(&answered(&outputs), space.clone(), &regions, true).expect("vectors");
    let embedded: Vec<bool> = got.vectors.iter().map(|v| v.embedded).collect();
    // The first row is zero: no vector was made of it.
    assert_eq!(embedded, [false, false, true]);
    assert_eq!(
        got.vectors[2].vector.as_ref().expect("v").values,
        [0.6, 0.8]
    );
    assert!(got.vectors[1].vector.as_ref().expect("v").values.is_empty());
    assert_eq!(got.vectors[2].origin.expect("origin").index, 2);
    assert!(got.truncated);

    let other_count = box_vectors(&answered(&outputs), space.clone(), &regions[..2], false);
    assert!(matches!(other_count, Err(MapFault::Shape { .. })));
    let mut wider = space.clone();
    wider.dimension = 3;
    let other_width = box_vectors(&answered(&outputs), wider, &regions, false);
    assert!(matches!(other_width, Err(MapFault::Shape { .. })));

    replace(
        &mut outputs,
        &json!({"name": "whole_embedding", "datatype": "FP32", "shape": [2], "data": [0, 2]}),
    );
    let whole = image_vector(&answered(&outputs), space.clone()).expect("vector");
    assert_eq!(whole.vector.expect("v").values, [0.0, 1.0]);
    space.dimension = 3;
    let narrow = image_vector(&answered(&outputs), space);
    assert!(matches!(narrow, Err(MapFault::Shape { .. })));
}

#[test]
fn every_photo_status_and_branch_state_has_its_reason() {
    let c = contract();
    let statuses = c
        .photo_statuses
        .iter()
        .chain(c.read_by_key.photo_statuses.iter().map(|s| &s.status));
    for status in statuses {
        let reason = photo_refusal(status);
        match status.as_str() {
            "ok" => assert_eq!(reason, None),
            // Layer 2 writes no file.
            "derived_failed" => assert_eq!(reason, Some(Reason::EngineFault)),
            _ => assert!(
                reason.is_some_and(|r| r != Reason::EngineFault),
                "{status}: {reason:?}"
            ),
        }
    }
    assert_eq!(photo_refusal("gpu_memory"), Some(Reason::MemoryBudget));
    assert_eq!(photo_refusal("a new word"), Some(Reason::EngineFault));
    assert_eq!(branch_outcome(&BranchState::Ok), None);
    assert_eq!(branch_outcome(&BranchState::NotRun), None);
    assert_eq!(
        branch_outcome(&BranchState::Error(MODEL_ERROR)),
        Some(Reason::ModelError)
    );
    assert_eq!(
        branch_outcome(&BranchState::Error(DEPENDENCY_FAILED)),
        Some(Reason::DependencyFailed)
    );
    assert_eq!(
        branch_outcome(&BranchState::Error("a new word")),
        Some(Reason::EngineFault)
    );
}

#[test]
fn the_shipped_spaces_start_with_the_default_encoder() {
    let spaces = shipped();
    let names: Vec<&str> = spaces.image().iter().map(|s| s.space.as_str()).collect();
    assert_eq!(
        names,
        [
            "pe_core_l14_336_v1",
            "pe_core_l14_crop224_v1",
            "mobileclip2_s2_v2"
        ]
    );
    let default = |subject, installed: &str| {
        spaces
            .default_space(subject, |model| model == installed)
            .map(|s| s.space.as_str())
    };
    assert_eq!(default(Subject::Frame, "none"), Some("pe_core_l14_336_v1"));
    assert_eq!(
        default(Subject::Crop, "none"),
        Some("pe_core_l14_crop224_v1")
    );
    assert_eq!(
        default(Subject::Frame, "mobileclip2_s2_image_encoder"),
        Some("mobileclip2_s2_v2")
    );
    assert_eq!(spaces.face().image_model, "arcface_w600k_r50_uint8");
}

#[test]
fn a_deployments_settings_replace_the_encoder_the_crop_size_and_the_models() {
    let settings = |name: &str| {
        let value = match name {
            "OP_CORE_ENCODER" => "MobileCLIP",
            "PE_CROP_SIZE" => "336",
            "PE_IMAGE_MODEL" => "my_frame_encoder",
            "PE_CROP_MODEL" => "my_crop_encoder",
            "PE_TEXT_MODEL" => "my_text_encoder",
            "CLIP_IMAGE_MODEL" => "my_clip_image",
            // Compose passes an unset variable as empty.
            "CLIP_TEXT_MODEL" => "",
            _ => return None,
        };
        Some(value.to_owned())
    };
    let spaces = Spaces::from_settings(&settings).expect("settings");
    let rows: Vec<(&str, &str, &str)> = spaces
        .image()
        .iter()
        .map(|s| {
            (
                s.space.as_str(),
                s.image_model.as_str(),
                s.text.model.as_str(),
            )
        })
        .collect();
    assert_eq!(
        rows,
        [
            (
                "mobileclip2_s2_v2",
                "my_clip_image",
                "mobileclip2_s2_text_encoder"
            ),
            ("pe_core_l14_336_v1", "my_frame_encoder", "my_text_encoder"),
            (
                "pe_core_l14_crop336_v1",
                "my_crop_encoder",
                "my_text_encoder"
            ),
        ]
    );
    for (name, value) in [("OP_CORE_ENCODER", "clip"), ("PE_CROP_SIZE", "448")] {
        let refused = Spaces::from_settings(&|asked| (asked == name).then(|| value.to_owned()))
            .expect_err(value);
        assert!(
            matches!(&refused, SpacesError::Setting { name: n, value: v, .. } if (*n, v.as_str()) == (name, value)),
            "{refused}"
        );
    }
}
