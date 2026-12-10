//! The YOLO11 detector (tiny, random weights, written and verified by the converter, `PyTorch`'s
//! `NMSModel` output as the golden), the one-to-many head with its DFL and the axis-aligned NMS (kernels K8
//! and K10), against `PyTorch`, against the FP32 reference and through the lowered program on the host
//! runner and the device lowering:
//!
//! - the spec the manifest records (recipe, `reg_max`, head) and its tensor table;
//! - the reference's layers, raw head and served rows equal `PyTorch`'s;
//! - through the host runner the keep set equals `PyTorch`'s, best first, and an image gives the same bits
//!   alone or in a batch;
//! - planted defects (a wrong `IoU` threshold, a higher score floor, a scaled head tensor) change the keep set
//!   and are caught (the class offset of class-wise NMS needs overlapping boxes of different classes, which
//!   this model's two kept classes never produce: `gpu_nn`'s `numerics_nms` plants it on a crowd that does);
//! - the device lowering names the DFL, the box decode and the two NMS launches and no one-to-one decode;
//!   the YOLO26 detector (the plate detector's family) still lowers through the one-to-one decode alone.

mod common;

use common::{assert_close, bytes, same_rows, served_rows, task_dir, task_model, tiny};
use gpu_nn::net::cuda::launches;
use gpu_nn::net::fp16::Precision;
use gpu_nn::shape::{Suppress, SuppressParams};
use yolors::arch::{Module, Spec, Task, expected_tensors, lower};
use yolors::exec::HostSession;
use yolors::reference::{Tensor, Weights, forward};
use yolors::{Answer, plan, weights};

const NAME: &str = "tiny_detect11";

fn weights_of() -> Weights {
    Weights::read(&task_dir(NAME).join("model.safetensors")).expect("weights")
}

fn golden() -> Weights {
    Weights::read(&task_dir(NAME).join("golden.safetensors")).expect("golden")
}

fn entries_of(spec: &Spec) -> Vec<&'static str> {
    let lowered = lower(spec, (64, 64)).expect("lowers");
    let arena = plan::arena(&lowered.program, 2, Precision::Fp32).expect("a plan");
    let ops = launches(&lowered.program, &arena, 2).expect("the device lowering");
    ops.ops
        .iter()
        .flat_map(|op| op.entries().iter().map(|(_, e)| *e))
        .collect()
}

#[test]
fn the_manifest_names_the_head_the_bins_and_the_recipe() {
    let (manifest, spec) = task_model(NAME);
    assert_eq!(spec.task, Task::Detect);
    assert!(!spec.end2end);
    assert_eq!(spec.reg_max, 16);
    assert!(matches!(
        spec.layers.last().expect("a head").module,
        Module::Detect
    ));
    assert_eq!(
        spec.nms.map(|r| (r.conf, r.iou, r.agnostic)),
        Some((0.25, 0.7, true)),
        "the export's recipe: floor 0.25, IoU 0.7, class-agnostic"
    );
    let plan = expected_tensors(&spec).expect("the tensors");
    assert_eq!(plan.len(), manifest.tensors.len());
    for w in &plan {
        assert_eq!(manifest.tensors[&w.name].shape, w.shape, "{}", w.name);
    }
}

/// The reference's output, after its layers and raw head equal `PyTorch`'s.
fn reference(spec: &Spec, w: &Weights, gold: &Weights) -> yolors::reference::Forward {
    let out = forward(spec, w, gold.get("small/input"));
    for (i, layer) in out.layers.iter().enumerate() {
        assert_close(
            &format!("layer {i}"),
            &layer.data,
            &gold.get(&format!("small/layer.{i}")).data,
            2e-4,
        );
    }
    for (what, got, key) in [
        ("boxes", &out.boxes, "small/head.boxes"),
        ("logits", &out.logits, "small/head.scores"),
    ] {
        assert_close(what, &got.data, &gold.get(key).data, 2e-4);
    }
    out
}

#[test]
fn the_reference_equals_pytorch() {
    let (_, spec) = task_model(NAME);
    let gold = golden();
    let out = reference(&spec, &weights_of(), &gold);
    let want = gold.get("small/rows");
    assert_eq!(out.rows.shape, want.shape);
    for image in 0..2 {
        let (got, want) = (served_rows(&out.rows, image), served_rows(want, image));
        assert!(want.len() >= 4, "a case with detections");
        same_rows(&format!("image {image}"), &got, &want).expect("the keep set of PyTorch");
    }
}

fn session() -> (HostSession, Vec<u8>) {
    let (manifest, spec) = task_model(NAME);
    let hw = (64, 64);
    let planned = lower(&spec, hw).expect("lowers").weights;
    let loaded = weights::load(&task_dir(NAME), &manifest, &planned).expect("verified weights");
    let (session, _) = HostSession::new(&spec, hw, loaded).expect("a session");
    (session, bytes(golden().get("small/input")))
}

#[test]
fn the_host_runner_keeps_what_pytorch_keeps_best_first_without_padding_rows() {
    let (session, input) = session();
    let gold = golden();
    let want = gold.get("small/rows");
    for (image, answer) in session.run(2, &input).expect("a run").iter().enumerate() {
        let Answer::Detections(found) = answer else {
            panic!("a detector's answer, got {answer:?}")
        };
        let got: Vec<Vec<f32>> = found
            .rows
            .iter()
            .map(|d| {
                vec![
                    d.bbox[0],
                    d.bbox[1],
                    d.bbox[2],
                    d.bbox[3],
                    d.score,
                    d.class as f32,
                ]
            })
            .collect();
        same_rows(&format!("image {image}"), &got, &served_rows(want, image))
            .expect("the keep set of PyTorch");
        assert!(found.rows.windows(2).all(|w| w[0].score >= w[1].score));
        assert!(
            found.rows.iter().all(|d| d.score > 0.25),
            "the zero rows that pad the 300 are not detections"
        );
    }
}

#[test]
fn an_image_gives_the_same_bits_alone_or_in_a_batch() {
    let (session, input) = session();
    let together = session.run(2, &input).expect("a batch");
    let alone = session
        .run(1, &input[..input.len() / 2])
        .expect("one image");
    assert_eq!(together[0], alone[0]);
}

#[test]
fn planted_defects_change_the_keep_set_and_are_caught() {
    let (_, spec) = task_model(NAME);
    let gold = golden();
    let want = gold.get("small/rows");
    let w = weights_of();
    let image = gold.get("small/input");
    let rows = |rule: Suppress| {
        let mut planted = spec.clone();
        planted.nms = Some(rule);
        forward(&planted, &w, image).rows
    };
    let same = |rows: &Tensor| {
        (0..2).try_for_each(|i| same_rows("planted", &served_rows(rows, i), &served_rows(want, i)))
    };
    let rule = spec.nms.expect("the recipe");
    assert_eq!(same(&rows(rule)), Ok(()));
    for (planted, defect) in [
        (Suppress { iou: 0.95, ..rule }, "IoU threshold 0.95"),
        (Suppress { iou: 0.2, ..rule }, "IoU threshold 0.2"),
        (Suppress { conf: 0.45, ..rule }, "score floor 0.45"),
    ] {
        assert!(same(&rows(planted)).is_err(), "{defect} is caught");
    }
    // A scaled head tensor.
    let key = format!("model.{}.cv2.0.2.weight", spec.layers.len() - 1);
    let t = w.get(&key).clone();
    let mut scaled = weights_of();
    scaled.insert(
        &key,
        Tensor::new(t.shape.clone(), t.data.iter().map(|v| v * 1.5).collect()),
    );
    assert!(
        same(&forward(&spec, &scaled, image).rows).is_err(),
        "a scaled box weight"
    );
}

#[test]
fn the_yolo11_detector_lowers_through_the_nms_and_the_yolo26_one_through_the_decode_alone() {
    let (_, spec) = task_model(NAME);
    let entries = entries_of(&spec);
    for want in [
        "yolo_dfl_f32",
        "yolo_boxes_f32",
        "yolo_nms_f32",
        "yolo_rows_nms_f32",
    ] {
        assert!(entries.contains(&want), "{want}");
    }
    assert!(!entries.contains(&"yolo_decode_rows_f32"));
    let lowered = lower(&spec, (64, 64)).expect("lowers");
    assert_eq!(
        lowered.program.buffers[lowered.program.output.0 as usize].c, 6,
        "rows of six values"
    );
    // The plate detector's family: the NMS-free one-to-one head, untouched by K10.
    let (_, e2e) = tiny();
    let entries = entries_of(&e2e);
    assert!(entries.contains(&"yolo_decode_rows_f32"));
    assert!(
        !entries
            .iter()
            .any(|e| e.contains("nms") || e.contains("boxes") || *e == "yolo_dfl_f32"),
        "{entries:?}"
    );
}

fn rows_of(answers: &[Answer]) -> Vec<Vec<[f32; 6]>> {
    answers
        .iter()
        .map(|a| {
            let Answer::Detections(found) = a else {
                panic!("a detector's answer");
            };
            found
                .rows
                .iter()
                .map(|d| {
                    [
                        d.bbox[0],
                        d.bbox[1],
                        d.bbox[2],
                        d.bbox[3],
                        d.score,
                        d.class as f32,
                    ]
                })
                .collect()
        })
        .collect()
}

#[test]
fn the_settings_a_call_gives_replace_the_models_for_that_image_only() {
    let (session, input) = session();
    let own = session.program().suppression().expect("the model's recipe");
    assert_eq!(
        (own.rule.conf, own.rule.iou, own.rule.agnostic, own.max_det),
        (0.25, 0.7, true, 84),
        "the model's own settings are the export's recipe and every row it has room for (its 84 anchors)"
    );
    let base = rows_of(&session.run(2, &input).expect("own settings"));
    let same = rows_of(
        &session
            .run_suppressed(2, &input, &[own, own])
            .expect("the same settings given"),
    );
    assert_eq!(
        same, base,
        "the settings it was exported with change nothing"
    );
    // A floor above every score keeps nothing of the image that asks for it, and only that one.
    let high = SuppressParams {
        rule: Suppress {
            conf: 0.99,
            ..own.rule
        },
        ..own
    };
    let some = rows_of(
        &session
            .run_suppressed(2, &input, &[own, high])
            .expect("a run"),
    );
    assert_eq!(some[0], base[0]);
    assert!(some[1].is_empty(), "{:?}", some[1]);
    // One row, at most, for the image that asks for one.
    let one = SuppressParams { max_det: 1, ..own };
    let limited = rows_of(
        &session
            .run_suppressed(2, &input, &[one, own])
            .expect("a run"),
    );
    assert_eq!(limited[0].len(), base[0].len().min(1));
    assert_eq!(limited[0].first(), base[0].first());
    assert_eq!(limited[1], base[1]);
    // Out of bounds values and a wrong count are refused, not clamped.
    for bad in [
        vec![own],
        vec![own, SuppressParams { max_det: 0, ..own }],
        vec![
            own,
            SuppressParams {
                rule: Suppress {
                    iou: 1.5,
                    ..own.rule
                },
                ..own
            },
        ],
    ] {
        assert!(session.run_suppressed(2, &input, &bad).is_err(), "{bad:?}");
    }
}

#[test]
fn a_head_without_suppression_has_no_settings_to_give() {
    let (manifest, spec) = tiny();
    let lowered = lower(&spec, (64, 64)).expect("lowers");
    assert_eq!(
        lowered.program.suppression(),
        None,
        "the one-to-one head of {} keeps its top rows with no suppression",
        manifest.architecture
    );
}
