//! The detectors of the older Ultralytics families: `YOLOv8` (`C2f` blocks, a head of two 3x3 convolutions per
//! class tower) and `YOLOv5u`, the anchor-free `YOLOv5` (`C3` blocks, a 6 x 6 stem with padding 2). Tiny models with
//! random weights, written and verified by the converter, with `PyTorch`'s `NMSModel` rows as the golden:
//!
//! - the spec the manifest records (family, class tower, recipe) agrees with the family's template and its
//!   tensor table is the lowering's;
//! - the reference's layers, raw head and served rows equal `PyTorch`'s;
//! - through the host runner the keep set equals `PyTorch`'s and an image gives the same bits alone or in a batch;
//! - a template that disagrees (the other family's, a wrong tower) is refused, and a planted defect is caught.

mod common;

use common::{assert_close, bytes, same_rows, served_rows, task_dir, task_golden, task_model};
use yolors::arch::{ClassTower, Module, Spec, Task, Template};
use yolors::exec::HostSession;
use yolors::manifest::Manifest;
use yolors::reference::{Tensor, Weights, forward};
use yolors::{Answer, SpecError, arch, weights};

const MODELS: [(&str, &str, ClassTower); 2] = [
    ("tiny_detect8", "yolov8", ClassTower::Plain),
    ("tiny_detect5u", "yolov5u", ClassTower::Plain),
];

fn weights_of(name: &str) -> Weights {
    Weights::read(&task_dir(name).join("model.safetensors")).expect("weights")
}

#[test]
fn the_manifest_names_the_family_the_tower_and_the_recipe() {
    for (name, family, tower) in MODELS {
        let (manifest, spec) = task_model(name);
        assert_eq!(spec.family, family, "{name}");
        assert_eq!(spec.class_tower, tower, "{name}");
        assert_eq!(spec.task, Task::Detect);
        assert!(!spec.end2end);
        assert_eq!(spec.reg_max, 16);
        assert!(matches!(
            spec.layers.last().expect("a head").module,
            Module::Detect
        ));
        assert_eq!(
            spec.nms.map(|r| (r.conf, r.iou, r.agnostic)),
            Some((0.25, 0.7, true))
        );
        let plan = arch::expected_tensors(&spec).expect("the tensors");
        assert_eq!(plan.len(), manifest.tensors.len(), "{name}");
        for w in &plan {
            assert_eq!(
                manifest.tensors[&w.name].shape, w.shape,
                "{name} {}",
                w.name
            );
        }
    }
}

#[test]
fn the_modules_are_the_families_own() {
    let (_, v8) = task_model("tiny_detect8");
    assert!(
        v8.layers
            .iter()
            .any(|l| matches!(l.module, Module::C2f { shortcut: true, .. }))
    );
    assert!(v8.layers.iter().any(|l| matches!(
        l.module,
        Module::C2f {
            shortcut: false,
            ..
        }
    )));
    let (_, v5) = task_model("tiny_detect5u");
    assert!(matches!(
        v5.layers[0].module,
        Module::Conv { k: 6, s: 2, .. }
    ));
    assert!(
        v5.layers
            .iter()
            .any(|l| matches!(l.module, Module::C3 { shortcut: true, .. }))
    );
    assert!(v5.layers.iter().any(|l| matches!(
        l.module,
        Module::C3 {
            shortcut: false,
            ..
        }
    )));
}

#[test]
fn the_other_familys_template_or_tower_is_refused() {
    let manifest = Manifest::read(&task_dir("tiny_detect8")).expect("manifest");
    let wrong = Template::builtin("yolov5u", Task::Detect)
        .expect("a template")
        .with_scale("t", [0.5, 0.03125, 1024.0]);
    assert!(matches!(
        Spec::from_manifest_with(&manifest, &wrong),
        Err(SpecError::Disagrees { .. })
    ));
    let depthwise = Template::parse(&include_str!("../src/arch/templates/yolov8.json").replace(
        "\"class_tower\": \"plain\"",
        "\"class_tower\": \"depthwise\"",
    ))
    .expect("a template")
    .with_scale("t", [0.5, 0.03125, 1024.0])
    .for_task(Task::Detect)
    .expect("a head row");
    assert!(
        matches!(
            Spec::from_manifest_with(&manifest, &depthwise),
            Err(SpecError::Disagrees { .. })
        ),
        "a depthwise tower in the template of a model with plain ones"
    );
}

#[test]
fn the_reference_equals_pytorch() {
    for (name, _, _) in MODELS {
        let (_, spec) = task_model(name);
        let gold = task_golden(name);
        let out = forward(&spec, &weights_of(name), gold.get("small/input"));
        for (i, layer) in out.layers.iter().enumerate() {
            assert_close(
                &format!("{name} layer {i}"),
                &layer.data,
                &gold.get(&format!("small/layer.{i}")).data,
                2e-4,
            );
        }
        for (what, got, key) in [
            ("boxes", &out.boxes, "small/head.boxes"),
            ("logits", &out.logits, "small/head.scores"),
        ] {
            assert_close(
                &format!("{name} {what}"),
                &got.data,
                &gold.get(key).data,
                2e-4,
            );
        }
        let want = gold.get("small/rows");
        for image in 0..2 {
            let (got, want) = (served_rows(&out.rows, image), served_rows(want, image));
            assert!(want.len() >= 4, "{name}: a case with detections");
            same_rows(&format!("{name} image {image}"), &got, &want).expect("the keep set");
        }
    }
}

fn session(name: &str) -> (HostSession, Vec<u8>) {
    let (manifest, spec) = task_model(name);
    let hw = (64, 64);
    let planned = arch::lower(&spec, hw).expect("lowers").weights;
    let loaded = weights::load(&task_dir(name), &manifest, &planned).expect("verified weights");
    let (session, _) = HostSession::new(&spec, hw, loaded).expect("a session");
    (session, bytes(task_golden(name).get("small/input")))
}

#[test]
fn the_host_runner_keeps_what_pytorch_keeps_and_an_image_is_the_same_alone_or_in_a_batch() {
    for (name, _, _) in MODELS {
        let (session, input) = session(name);
        let gold = task_golden(name);
        let together = session.run(2, &input).expect("a run");
        for (image, answer) in together.iter().enumerate() {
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
            same_rows(
                &format!("{name} image {image}"),
                &got,
                &served_rows(gold.get("small/rows"), image),
            )
            .expect("the keep set of PyTorch");
        }
        let alone = session
            .run(1, &input[..input.len() / 2])
            .expect("one image");
        assert_eq!(together[0], alone[0], "{name}");
    }
}

#[test]
fn a_scaled_head_tensor_or_a_shifted_stem_changes_the_rows_and_is_caught() {
    for (name, _, _) in MODELS {
        let (_, spec) = task_model(name);
        let gold = task_golden(name);
        let want = gold.get("small/rows");
        let w = weights_of(name);
        let image = gold.get("small/input");
        let same = |rows: &Tensor| {
            (0..2).try_for_each(|i| same_rows(name, &served_rows(rows, i), &served_rows(want, i)))
        };
        assert_eq!(same(&forward(&spec, &w, image).rows), Ok(()));
        for key in [
            format!("model.{}.cv2.0.2.weight", spec.layers.len() - 1),
            "model.0.conv.weight".to_owned(),
        ] {
            let t = w.get(&key).clone();
            let mut scaled = weights_of(name);
            scaled.insert(
                &key,
                Tensor::new(t.shape.clone(), t.data.iter().map(|v| v * 1.5).collect()),
            );
            assert!(
                same(&forward(&spec, &scaled, image).rows).is_err(),
                "{name}: a scaled {key}"
            );
        }
    }
}
