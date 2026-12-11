//! The class-wise form of the suppression (`agnostic: false`, the recipe of the original `YOLOv5`'s
//! `non_max_suppression` and of Ultralytics' `NMSModel` without `agnostic`) on the tiny original-`YOLOv5`
//! fixture: the manifest is accepted by every one-to-many head, the served rows keep a box of another class
//! under the best box that the class-agnostic run drops, and the keep set equals an independent greedy
//! per-class suppression written here over every candidate.

mod common;

use common::{served_rows, task_dir, task_golden};
use gpu_nn::shape::Suppress;
use serde_json::{Value, json};
use yolors::SpecError;
use yolors::arch::{Spec, Task, Template};
use yolors::manifest::Manifest;
use yolors::reference::{Weights, forward};

const NAME: &str = "tiny_detect_v5";

fn manifest_with(edit: impl FnOnce(&mut Value)) -> Manifest {
    manifest_of(NAME, edit)
}

fn manifest_of(name: &str, edit: impl FnOnce(&mut Value)) -> Manifest {
    let text = std::fs::read_to_string(task_dir(name).join("model.json")).expect("model.json");
    let mut value: Value = serde_json::from_str(&text).expect("json");
    edit(&mut value["spec"]["postprocess"]);
    Manifest::parse(&value.to_string()).expect("a manifest")
}

fn spec_of(manifest: &Manifest) -> Result<Spec, SpecError> {
    let task = Task::parse(manifest.task.as_deref().unwrap_or("")).expect("a task");
    let template = Template::builtin(&manifest.architecture, task)
        .expect("a template")
        .with_scale("t", [0.5, 0.03125, 1024.0]);
    Spec::from_manifest_with(manifest, &template)
}

fn iou(a: &[f32], b: &[f32]) -> f32 {
    let w = (a[2].min(b[2]) - a[0].max(b[0])).max(0.0);
    let h = (a[3].min(b[3]) - a[1].max(b[1])).max(0.0);
    let inter = w * h;
    inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)
}

/// `NMSModel`'s class-wise trick (Ultralytics 8.4.220 `engine/exporter.py`): a box is divided by the longer
/// side of the input and shifted by `class / classes`, so boxes of two classes meet only where a box reaches
/// outside the frame by more than its own class's slot.
fn shifted(row: &[f32], (size, classes): (f32, f32)) -> Vec<f32> {
    let shift = row[5] / classes;
    (0..4).map(|i| row[i] / size / classes + shift).collect()
}

/// Greedy suppression in score order over `rows`, a box dropped by a kept box of its own class only.
fn per_class(rows: &[Vec<f32>], threshold: f32, scale: (f32, f32)) -> Vec<Vec<f32>> {
    let mut order: Vec<&Vec<f32>> = rows.iter().collect();
    order.sort_by(|a, b| b[4].total_cmp(&a[4]));
    let mut kept: Vec<Vec<f32>> = Vec::new();
    for row in order {
        let hit = kept
            .iter()
            .any(|k| iou(&shifted(k, scale), &shifted(row, scale)) > threshold);
        if !hit {
            kept.push(row.clone());
        }
    }
    kept
}

#[test]
fn a_class_wise_recipe_is_accepted_for_the_anchor_head() {
    let manifest = manifest_with(|p| {
        p["agnostic"] = json!(false);
        p["conf"] = json!(0.7999);
        p["iou"] = json!(0.45);
    });
    let spec = spec_of(&manifest).expect("a class-wise recipe fits the anchor head");
    let rule = spec.nms.expect("the recipe");
    assert_eq!((rule.conf, rule.iou, rule.agnostic), (0.7999, 0.45, false));
}

#[test]
fn the_class_wise_keep_set_equals_an_independent_greedy_suppression_and_differs_from_agnostic() {
    let manifest = manifest_with(|p| p["agnostic"] = json!(false));
    let spec = spec_of(&manifest).expect("spec");
    let weights = Weights::read(&task_dir(NAME).join("model.safetensors")).expect("weights");
    let image = task_golden(NAME).get("small/input").clone();
    let rule = spec.nms.expect("the recipe");
    let rows_of = |rule: Suppress, i: usize| {
        let mut s = spec.clone();
        s.nms = Some(rule);
        served_rows(&forward(&s, &weights, &image).rows, i)
    };
    let mut distinct = 0;
    for i in 0..2 {
        let everything = rows_of(Suppress { iou: 1.0, ..rule }, i);
        for threshold in [0.1_f32, 0.3, 0.5, 0.7] {
            let want = per_class(&everything, threshold, (64.0, 3.0));
            let got = rows_of(
                Suppress {
                    iou: threshold,
                    agnostic: false,
                    ..rule
                },
                i,
            );
            common::same_rows(&format!("image {i} iou {threshold}"), &got, &want)
                .expect("the class-wise keep set");
            let agnostic = rows_of(
                Suppress {
                    iou: threshold,
                    agnostic: true,
                    ..rule
                },
                i,
            );
            assert!(agnostic.len() <= got.len(), "agnostic never keeps more");
            distinct += got.len() - agnostic.len();
        }
    }
    assert!(
        distinct > 0,
        "a box of another class survives class-wise that agnostic drops"
    );
}

#[test]
fn the_detect_segment_and_pose_heads_accept_the_class_wise_recipe_with_their_extras_following_the_box()
 {
    for name in [
        "tiny_detect11",
        "tiny_seg11",
        "tiny_pose11",
        "tiny_detect_v5",
    ] {
        let manifest = manifest_of(name, |p| p["agnostic"] = json!(false));
        let spec = spec_of(&manifest).unwrap_or_else(|e| panic!("{name}: {e:?}"));
        assert!(!spec.nms.expect("the recipe").agnostic, "{name}");
    }
}
