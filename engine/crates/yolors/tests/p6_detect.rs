//! The P6 detectors: a fourth level at stride 64 (a 1 x 1 map at the fixtures' 64 px), as the P6 yamls of
//! Ultralytics 8.4.220 (`cfg/models/v8/yolov8-p6.yaml`, `cfg/models/v5/yolov5-p6.yaml`) and the `yolov5s6.yaml`
//! of `ultralytics/yolov5` v7.0 build them. Tiny models with random weights, written and verified by the
//! converter, with `PyTorch`'s `NMSModel` (anchor-free) and `non_max_suppression` (original) rows as the golden:
//!
//! - the spec the manifest records (family, four strides, head) agrees with the family's template and its tensor
//!   table is the lowering's; `YOLOv8`'s neck has the `C2` block (`cat(m(a), b)`);
//! - the reference's layers, raw head and served rows equal `PyTorch`'s, the fourth level's anchors included;
//! - through the host runner the keep set equals `PyTorch`'s and an image gives the same bits alone or in a batch;
//! - the device lowering decodes four levels (the box decode of the DFL heads, the anchor decode of the original);
//! - a three-level family's template, or a family with no P6 form, refuses the file; a planted defect on the
//!   fourth level's tensors changes the head's boxes and is caught.

mod common;

use common::{
    assert_close, assert_within, bytes, same_rows, served_rows, task_dir, task_golden, task_model,
};
use gpu_nn::net::Step;
use yolors::arch::{Module, Spec, Task, Template, expected_tensors, lower};
use yolors::exec::HostSession;
use yolors::manifest::Manifest;
use yolors::reference::{Tensor, Weights, forward};
use yolors::{Answer, SpecError, weights};

/// The anchor-free ones: fixture, family, the head's layer index.
const DFL: [(&str, &str, usize); 2] = [
    ("tiny_detect8_p6", "yolov8-p6", 30),
    ("tiny_detect5u_p6", "yolov5u-p6", 33),
];
const ORIGINAL: &str = "tiny_detect_v5_p6";
const ORIGINAL_HEAD: usize = 33;
const STRIDES: [usize; 4] = [8, 16, 32, 64];
/// Pixels of the four levels of a 64 x 64 input.
const LEVELS: [usize; 4] = [64, 16, 4, 1];
const NA: usize = 3;

fn weights_of(name: &str) -> Weights {
    Weights::read(&task_dir(name).join("model.safetensors")).expect("weights")
}

fn all() -> Vec<&'static str> {
    DFL.iter().map(|m| m.0).chain([ORIGINAL]).collect()
}

/// `PyTorch`'s order of anchors of the original head (level, anchor, row, column) as this crate's (level, row,
/// column, anchor), for every image of `torch`, whose anchors have `width` values each.
fn torch_to_ours(torch: &[f32], width: usize) -> Vec<f32> {
    let per_image = LEVELS.iter().sum::<usize>() * NA * width;
    let mut out = vec![0.0; torch.len()];
    for (image, theirs) in torch.chunks(per_image).enumerate() {
        let ours = &mut out[image * per_image..(image + 1) * per_image];
        let (mut level_start, mut pixel_start) = (0, 0);
        for pixels in LEVELS {
            for a in 0..NA {
                for p in 0..pixels {
                    let from = level_start + a * pixels + p;
                    let to = (pixel_start + p) * NA + a;
                    ours[to * width..(to + 1) * width]
                        .copy_from_slice(&theirs[from * width..(from + 1) * width]);
                }
            }
            level_start += pixels * NA;
            pixel_start += pixels;
        }
    }
    out
}

#[test]
fn the_manifest_names_the_family_the_four_levels_and_the_recipe() {
    for (name, family, head) in DFL {
        let (manifest, spec) = task_model(name);
        assert_eq!(spec.family, family, "{name}");
        assert_eq!(spec.strides, STRIDES, "{name}");
        assert_eq!((spec.reg_max, spec.end2end), (16, false), "{name}");
        let last = spec.layers.last().expect("a head");
        assert!(matches!(last.module, Module::Detect), "{name}");
        assert_eq!(
            (last.from.len(), spec.layers.len() - 1),
            (4, head),
            "{name}"
        );
        assert_eq!(
            spec.nms.map(|r| (r.conf, r.iou, r.agnostic)),
            Some((0.25, 0.7, true))
        );
        let plan = expected_tensors(&spec).expect("the tensors");
        assert_eq!(plan.len(), manifest.tensors.len(), "{name}");
        for w in &plan {
            assert_eq!(
                manifest.tensors[&w.name].shape, w.shape,
                "{name} {}",
                w.name
            );
        }
        assert!(
            plan.iter()
                .any(|w| w.name == format!("model.{head}.cv2.3.2.weight")),
            "{name}: the fourth level's box branch"
        );
    }
}

#[test]
fn the_original_manifest_names_four_levels_and_four_sets_of_anchors() {
    let (manifest, spec) = task_model(ORIGINAL);
    assert_eq!(spec.family, "yolov5-p6");
    assert_eq!(spec.strides, STRIDES);
    let last = spec.layers.last().expect("a head");
    assert!(matches!(last.module, Module::DetectAnchors { na: 3 }));
    assert_eq!(last.from.len(), 4);
    let plan = expected_tensors(&spec).expect("the tensors");
    assert_eq!(plan.len(), manifest.tensors.len());
    assert!(
        plan.iter()
            .any(|w| w.name == format!("model.{ORIGINAL_HEAD}.anchors") && w.shape == [4, 3, 2])
    );
}

#[test]
fn yolov8s_neck_has_the_c2_block_of_both_shortcut_forms() {
    let (_, v8) = task_model("tiny_detect8_p6");
    assert!(
        v8.layers
            .iter()
            .any(|l| matches!(l.module, Module::C2 { shortcut: false, n, .. } if n >= 1))
    );
    assert!(
        v8.layers
            .iter()
            .any(|l| matches!(l.module, Module::C2f { .. }))
    );
}

#[test]
fn the_reference_equals_pytorch() {
    for name in all() {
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
        if name == ORIGINAL {
            let boxes = torch_to_ours(&gold.get("small/head.boxes").data, 4);
            assert_within(&format!("{name} boxes"), &out.boxes.data, &boxes, 1e-3);
            let scores = torch_to_ours(&gold.get("small/head.scores").data, 3);
            assert_close(&format!("{name} scores"), &out.logits.data, &scores, 2e-4);
        } else {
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
    let planned = lower(&spec, hw).expect("lowers").weights;
    let loaded = weights::load(&task_dir(name), &manifest, &planned).expect("verified weights");
    let (session, _) = HostSession::new(&spec, hw, loaded).expect("a session");
    (session, bytes(task_golden(name).get("small/input")))
}

#[test]
fn the_host_runner_keeps_what_pytorch_keeps_and_an_image_is_the_same_alone_or_in_a_batch() {
    for name in all() {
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
fn the_device_lowering_decodes_four_levels() {
    for (name, _, _) in DFL {
        let (_, spec) = task_model(name);
        let lowered = lower(&spec, (64, 64)).expect("lowers");
        let decodes: Vec<_> = lowered
            .program
            .steps
            .iter()
            .filter_map(|s| match s {
                Step::BoxDecode(d) => Some(d),
                _ => None,
            })
            .collect();
        assert_eq!(decodes.len(), 1, "{name}");
        let levels = decodes[0].levels;
        assert_eq!(decodes[0].anchors, 85, "{name}");
        assert_eq!(
            (levels.count, levels.widths, levels.offsets, levels.strides),
            (4, [8, 4, 2, 1], [0, 64, 80, 84], [8.0, 16.0, 32.0, 64.0]),
            "{name}"
        );
    }
    let (_, spec) = task_model(ORIGINAL);
    let lowered = lower(&spec, (64, 64)).expect("lowers");
    let decode = lowered
        .program
        .steps
        .iter()
        .find_map(|s| match s {
            Step::AnchorDecode(a) => Some(a),
            _ => None,
        })
        .expect("the anchor decode");
    assert_eq!(decode.levels.count, 4);
    assert_eq!(decode.pixels, 85);
}

fn differs(a: &Tensor, b: &Tensor) -> bool {
    a.data
        .iter()
        .zip(&b.data)
        .any(|(x, y)| (x - y).abs() > 1e-3)
}

#[test]
fn a_planted_defect_on_the_fourth_level_changes_the_head_and_is_caught() {
    for (name, _, head) in DFL {
        let (_, spec) = task_model(name);
        let gold = task_golden(name);
        let image = gold.get("small/input");
        let w = weights_of(name);
        let base = forward(&spec, &w, image);
        for key in [
            format!("model.{head}.cv2.3.2.weight"),
            format!("model.{head}.cv2.3.2.bias"),
        ] {
            let t = w.get(&key).clone();
            let mut planted = weights_of(name);
            planted.insert(
                &key,
                Tensor::new(t.shape.clone(), t.data.iter().map(|v| v * 1.5).collect()),
            );
            assert!(
                differs(&forward(&spec, &planted, image).boxes, &base.boxes),
                "{name}: a scaled {key}"
            );
        }
    }
    let (_, spec) = task_model(ORIGINAL);
    let image = task_golden(ORIGINAL).get("small/input").clone();
    let w = weights_of(ORIGINAL);
    let base = forward(&spec, &w, &image);
    for key in [
        format!("model.{ORIGINAL_HEAD}.m.3.weight"),
        format!("model.{ORIGINAL_HEAD}.anchors"),
    ] {
        let t = w.get(&key).clone();
        let mut planted = weights_of(ORIGINAL);
        let scale = if key.ends_with("anchors") { 1.3 } else { 1.5 };
        planted.insert(
            &key,
            Tensor::new(t.shape.clone(), t.data.iter().map(|v| v * scale).collect()),
        );
        let out = forward(&spec, &planted, &image);
        assert!(
            differs(&out.boxes, &base.boxes) || differs(&out.logits, &base.logits),
            "a scaled {key}"
        );
    }
}

#[test]
fn a_three_level_template_or_a_family_with_no_p6_form_refuses_the_file() {
    for (name, _, _) in DFL {
        let manifest = Manifest::read(&task_dir(name)).expect("manifest");
        for family in ["yolov8", "yolov5u"] {
            let wrong = Template::builtin(family, Task::Detect)
                .expect("a template")
                .with_scale("t", [0.5, 0.03125, 1024.0]);
            assert!(
                matches!(
                    Spec::from_manifest_with(&manifest, &wrong),
                    Err(SpecError::Disagrees { .. } | SpecError::Live(_))
                ),
                "{name} against {family}"
            );
        }
    }
    for family in ["yolo11-p6", "yolo26-p6", "yolov9-p6"] {
        assert!(
            matches!(
                Template::builtin(family, Task::Detect),
                Err(SpecError::UnknownArchitecture(_))
            ),
            "{family}"
        );
    }
}
