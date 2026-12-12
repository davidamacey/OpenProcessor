use bytes::Bytes;

use super::*;
use crate::models::yolo::{OUTPUT_ROWS, pack_posed};

/// `output0` of a pose model with `keypoints` key points per row: `rows` then zero rows up to 300.
fn answer(rows: &[Vec<f32>], keypoints: usize) -> Vec<OutputTensor> {
    let width = 6 + 3 * keypoints;
    let mut data = Vec::new();
    for r in rows {
        assert_eq!(r.len(), width);
        data.extend(r.iter().flat_map(|v| v.to_le_bytes()));
    }
    data.extend(std::iter::repeat_n(
        0u8,
        (OUTPUT_ROWS - rows.len()) * width * 4,
    ));
    vec![OutputTensor {
        name: OUTPUT.into(),
        datatype: "FP32".into(),
        shape: vec![1, OUTPUT_ROWS as i64, width as i64],
        data: Bytes::from(data),
    }]
}

fn fp32(t: &Tensor) -> (&[i64], &[f32]) {
    match t {
        Tensor::Fp32 { shape, data } => (shape, data),
        other => panic!("{other:?}"),
    }
}

fn tensor<'a>(out: &'a [(&'static str, Tensor)], name: &str) -> &'a Tensor {
    &out.iter().find(|(n, _)| *n == name).expect(name).1
}

#[test]
fn the_pose_model_is_letterboxed_as_the_detector_is() {
    let c = canvas(640, 114, 1000, 750).expect("canvas");
    assert_eq!(c, detect::canvas(640, 114, 1000, 750).expect("canvas"));
    assert_eq!(c.input.shape, [1, 3, 640, 640]);
    assert_eq!(c.fill, 114);
}

#[test]
fn a_row_counts_when_its_score_is_above_zero_and_the_width_gives_the_key_points() {
    let lb = detect::canvas(640, 114, 200, 100)
        .expect("canvas")
        .letterbox;
    let person = |score: f32, class: f32| {
        vec![
            10.0, 200.0, 90.0, 300.0, score, class, 1.0, 2.0, 0.5, 3.0, 4.0, 0.25,
        ]
    };
    let rows = [person(0.9, 0.0), person(0.0, 0.0), person(0.4, 3.9)];
    let found = settle(&answer(&rows, 2), &lb, 200, 100).expect("settles");
    assert_eq!(found.per_box, 2);
    assert_eq!(found.detections.scores, [0.9, 0.4]);
    assert_eq!(
        found.detections.classes,
        [0, 3],
        "classes truncate toward zero"
    );
    assert_eq!(found.keypoints.len(), 2);
    assert_eq!(found.keypoints[0], [[1.0, 2.0, 0.5], [3.0, 4.0, 0.25]]);
}

#[test]
fn a_detectors_answer_or_a_cut_row_is_refused_naming_the_width() {
    let lb = detect::canvas(640, 114, 200, 100)
        .expect("canvas")
        .letterbox;
    let detector = answer(&[vec![0.0; 6]], 0);
    let refused = settle(&detector, &lb, 200, 100).expect_err("refused");
    assert!(refused.contains("a detector's answer"), "{refused}");
    let mut odd = answer(&[], 1);
    odd[0].shape = vec![1, 300, 8];
    odd[0].data = Bytes::from(vec![0u8; 300 * 8 * 4]);
    let refused = settle(&odd, &lb, 200, 100).expect_err("refused");
    assert!(refused.contains("8 values"), "{refused}");
    let mut flat = answer(&[], 1);
    flat[0].shape = vec![300, 9];
    assert!(settle(&flat, &lb, 200, 100).is_err());
    assert!(settle(&[], &lb, 200, 100).is_err(), "no output0");
}

#[test]
fn the_tensors_are_normalised_to_the_frame_the_model_saw_after_orientation() {
    // One person with one key point at 0.25 of the frame on each axis, at the frame's own pixels
    // (50, 25) of 200 x 100 and (25, 50) of 100 x 200: the same place in a landscape frame and in
    // the frame the portrait orientation of it gives, each through its own letterbox (scale 3.2,
    // a margin of 160 rows or columns).
    for (w, h, lb_x, lb_y) in [
        (200u32, 100u32, 160.0f32, 240.0f32),
        (100, 200, 240.0, 160.0),
    ] {
        let lb = detect::canvas(640, 114, w, h).expect("canvas").letterbox;
        let (x, y) = (f64::from(w) / 4.0, f64::from(h) / 4.0);
        assert!(
            (x * lb.scale + lb.pad_w - f64::from(lb_x)).abs() < 1e-9,
            "{w}x{h}"
        );
        assert!(
            (y * lb.scale + lb.pad_h - f64::from(lb_y)).abs() < 1e-9,
            "{w}x{h}"
        );
        let row = vec![
            lb_x,
            lb_y,
            lb_x + 3.2 * 20.0,
            lb_y + 3.2 * 10.0,
            0.9,
            0.0,
            lb_x,
            lb_y,
            0.75,
        ];
        let found = settle(&answer(&[row], 1), &lb, w, h).expect("settles");
        let out = outputs(&found, w, h);
        let (shape, keypoints) = fp32(tensor(&out, "pose_keypoints"));
        assert_eq!(shape, [1, 3]);
        let want = [0.25, 0.25, 0.75];
        for (got, want) in keypoints.iter().zip(want) {
            assert!((got - want).abs() < 1e-6, "{w}x{h}: {keypoints:?}");
        }
        let (shape, boxes) = fp32(tensor(&out, "pose_boxes"));
        assert_eq!(shape, [1, 4]);
        let want_box = [0.25, 0.25, 0.25 + 20.0 / w as f32, 0.25 + 10.0 / h as f32];
        for (got, want) in boxes.iter().zip(want_box) {
            assert!((got - want).abs() < 1e-6, "{w}x{h}: {boxes:?}");
        }
    }
}

#[test]
fn a_box_or_key_point_outside_the_frame_is_on_its_edge_and_the_answer_names_every_tensor() {
    let lb = detect::canvas(640, 114, 200, 100)
        .expect("canvas")
        .letterbox;
    // left of and above the frame's margin, and past its right edge
    let row = vec![
        -50.0, 100.0, 700.0, 600.0, 0.9, 1.0, -10.0, 0.0, 1.0, 700.0, 639.0, 0.0,
    ];
    let found = settle(&answer(&[row], 2), &lb, 200, 100).expect("settles");
    let out = outputs(&found, 200, 100);
    let names: Vec<&str> = out.iter().map(|(n, _)| *n).collect();
    assert_eq!(
        names,
        [
            "pose_boxes",
            "pose_keypoints",
            "pose_scores",
            "pose_classes"
        ]
    );
    let (_, points) = fp32(tensor(&out, "pose_keypoints"));
    assert_eq!(points, [0.0, 0.0, 1.0, 1.0, 1.0, 0.0]);
    let (_, boxes) = fp32(tensor(&out, "pose_boxes"));
    assert!(boxes.iter().all(|v| (0.0..=1.0).contains(v)), "{boxes:?}");
    let Tensor::Int32 { shape, data } = tensor(&out, "pose_classes") else {
        panic!("pose_classes is INT32")
    };
    assert_eq!((shape.as_slice(), data.as_slice()), (&[1i64][..], &[1][..]));
}

#[test]
fn no_person_is_empty_tensors_that_still_say_how_wide_a_row_is() {
    let lb = detect::canvas(640, 114, 200, 100)
        .expect("canvas")
        .letterbox;
    let found = settle(&answer(&[], 17), &lb, 200, 100).expect("settles");
    let out = outputs(&found, 200, 100);
    assert_eq!(fp32(tensor(&out, "pose_keypoints")).0, [0, 51]);
    assert_eq!(fp32(tensor(&out, "pose_boxes")).0, [0, 4]);
    assert_eq!(fp32(tensor(&out, "pose_scores")).0, [0]);
}

/// The committed tiny pose models of the `yolors` crate, run by its FP32 host reference (the
/// CPU tier): what the branch reads from the packed rows of the family is what the model said.
#[test]
fn the_branch_reads_what_the_yolors_reference_forward_answers_within_a_thousandth_of_a_pixel() {
    use yolors::arch::{Spec, Task, Template, lower};
    use yolors::exec::HostSession;
    use yolors::manifest::Manifest;
    use yolors::reference::Weights;

    // `tiny_pose11` has key points of two values (x, y): the family refuses such a model (see
    // `models::yolo`), so its rows are given the visibility 1 here to hold the YOLO11 tail's
    // positions to the reference
    for (name, keypoints) in [("tiny_pose26", 5usize), ("tiny_pose11", 4)] {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../yolors/tests/fixtures")
            .join(name);
        let manifest = Manifest::read(&dir).expect("the fixture's model.json");
        let task = Task::parse(manifest.task.as_deref().unwrap_or("")).expect("a task");
        let template = Template::builtin(&manifest.architecture, task)
            .expect("a template")
            .with_scale("t", [0.5, 0.03125, 1024.0]);
        let spec = Spec::from_manifest_with(&manifest, &template).expect("the fixture's spec");
        let hw = (64, 64);
        let plan = lower(&spec, hw).expect("lowers").weights;
        let loaded = yolors::weights::load(&dir, &manifest, &plan).expect("verified weights");
        let (session, _) = HostSession::new(&spec, hw, loaded).expect("a session");
        let golden = Weights::read(&dir.join("golden.safetensors")).expect("golden");
        let input: Vec<u8> = golden
            .get("small/input")
            .data
            .iter()
            .map(|v| *v as u8)
            .collect();
        let answers: Vec<yolors::Answer> = session
            .run(2, &input)
            .expect("a run")
            .into_iter()
            .map(|a| match a {
                yolors::Answer::Posed(mut poses) => {
                    for point in poses.rows.iter_mut().flat_map(|r| r.keypoints.iter_mut()) {
                        point.visible = point.visible.or(Some(1.0));
                    }
                    yolors::Answer::Posed(poses)
                }
                other => other,
            })
            .collect();

        // a 128 x 96 photo whose letterbox in the model's 64-pixel square has scale 0.5 and a margin of 8 rows
        let (w, h) = (128u32, 96u32);
        let lb = detect::canvas(64, 114, w, h).expect("canvas").letterbox;
        for (image, answer) in answers.iter().enumerate() {
            let want = answer.posed().expect("a pose answer");
            assert!(
                !want.rows.is_empty(),
                "{name} image {image}: the fixture finds people"
            );
            let packed = pack_posed(std::slice::from_ref(answer), keypoints).expect("packs");
            let width = 6 + 3 * keypoints;
            let served = vec![OutputTensor {
                name: OUTPUT.into(),
                datatype: "FP32".into(),
                shape: vec![1, OUTPUT_ROWS as i64, width as i64],
                data: Bytes::from(
                    packed
                        .iter()
                        .flat_map(|v| v.to_le_bytes())
                        .collect::<Vec<u8>>(),
                ),
            }];
            let found = settle(&served, &lb, w, h).expect("settles");
            assert_eq!(found.per_box, keypoints, "{name}");
            let out = outputs(&found, w, h);
            let (_, points) = fp32(tensor(&out, "pose_keypoints"));
            let (_, scores) = fp32(tensor(&out, "pose_scores"));
            assert_eq!(scores.len(), want.rows.len(), "{name} image {image}");
            let (mut worst, mut checked) = (0.0f64, 0);
            for (person, row) in want.rows.iter().enumerate() {
                assert_eq!(scores[person], row.detection.score, "{name}");
                for (k, point) in row.keypoints.iter().enumerate() {
                    let at = (person * keypoints + k) * 3;
                    // the reference's key point in the photo's pixels, clamped to the photo
                    let rx = ((f64::from(point.x) - lb.pad_w) / lb.scale).clamp(0.0, f64::from(w));
                    let ry = ((f64::from(point.y) - lb.pad_h) / lb.scale).clamp(0.0, f64::from(h));
                    worst = worst
                        .max((f64::from(points[at]) * f64::from(w) - rx).abs())
                        .max((f64::from(points[at + 1]) * f64::from(h) - ry).abs());
                    let visible = point.visible.expect("a visibility");
                    assert!((points[at + 2] - visible).abs() < 1e-4, "{name} visibility");
                    checked += 1;
                }
            }
            assert!(checked > 0, "{name}: key points were compared");
            assert!(
                worst < 1e-3,
                "{name} image {image}: {worst} px from the reference"
            );
        }
    }
}
