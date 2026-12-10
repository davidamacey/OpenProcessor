//! The original `YOLOv5` detector (anchor-based head, objectness times class) as `PyTorch`'s `Detect.forward` and
//! `non_max_suppression` give it, on tiny models with random weights written by the converter from a checkpoint in
//! the repository's pickle layout (`make_yolov5_fixture.py`; the second has the v5.0 stem and pyramid pooling,
//! written as a 6 x 6 convolution and `SPPF`):
//!
//! - the spec the manifest records agrees with the template and its tensor table is the lowering's (the
//!   anchors are a tensor);
//! - the reference's layers, decoded boxes, scores and served rows equal `PyTorch`'s;
//! - through the host runner the keep set equals `PyTorch`'s, and an image gives the same bits alone or in a batch;
//! - planted defects (scaled head or anchor tensor, a changed overlap threshold) change the keep set and are caught;
//! - the device lowering names the anchor decode and the two suppression launches and nothing of the DFL head.

mod common;

use common::{
    assert_close, assert_within, bytes, same_rows, served_rows, task_dir, task_golden, task_model,
};
use gpu_nn::net::cuda::launches;
use gpu_nn::net::fp16::Precision;
use gpu_nn::shape::Suppress;
use yolors::arch::{Module, Spec, Task, expected_tensors, lower};
use yolors::exec::HostSession;
use yolors::reference::{Tensor, Weights, forward};
use yolors::{Answer, plan, weights};

const MODELS: [&str; 2] = ["tiny_detect_v5", "tiny_detect_v5_focus"];
/// The v5.0 graph (a `Focus` stem, `SPP`, repeats 3/9/9) is a family of its own.
fn family_of(name: &str) -> &'static str {
    if name.ends_with("_focus") {
        "yolov5-v5"
    } else {
        "yolov5"
    }
}
const NA: usize = 3;
/// Pixels of the three levels of a 64 x 64 input.
const LEVELS: [usize; 3] = [64, 16, 4];

fn weights_of(name: &str) -> Weights {
    Weights::read(&task_dir(name).join("model.safetensors")).expect("weights")
}

/// `PyTorch`'s order of anchors (level, anchor, row, column) as this crate's (level, row, column, anchor), for
/// every image of `torch`, whose anchors have `width` values each.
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
fn the_manifest_names_the_head_the_recipe_and_the_anchor_tensor() {
    for name in MODELS {
        let (manifest, spec) = task_model(name);
        assert_eq!(spec.family, family_of(name), "{name}");
        assert_eq!(spec.task, Task::Detect);
        assert!(!spec.end2end);
        assert!(matches!(
            spec.layers.last().expect("a head").module,
            Module::DetectAnchors { na: 3 }
        ));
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
                .any(|w| w.name == "model.24.anchors" && w.shape == [3, 3, 2])
        );
    }
}

#[test]
fn the_reference_equals_pytorch() {
    for name in MODELS {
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
        for (what, got, key, width) in [
            ("boxes", &out.boxes, "small/head.boxes", 4),
            ("scores", &out.logits, "small/head.scores", 3),
        ] {
            let want = torch_to_ours(&gold.get(key).data, width);
            let what = format!("{name} {what}");
            if width == 4 {
                assert_within(&what, &got.data, &want, 1e-3); // pixels: the bar of the detection rows
            } else {
                assert_close(&what, &got.data, &want, 2e-4);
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
    for name in MODELS {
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
fn planted_defects_change_the_keep_set_and_are_caught() {
    let name = MODELS[0];
    let (_, spec) = task_model(name);
    let gold = task_golden(name);
    let want = gold.get("small/rows");
    let w = weights_of(name);
    let image = gold.get("small/input");
    let same = |rows: &Tensor| {
        (0..2).try_for_each(|i| same_rows(name, &served_rows(rows, i), &served_rows(want, i)))
    };
    assert_eq!(same(&forward(&spec, &w, image).rows), Ok(()));
    let rule = spec.nms.expect("the recipe");
    for (planted, defect) in [
        (Suppress { iou: 0.95, ..rule }, "IoU threshold 0.95"),
        (Suppress { conf: 0.6, ..rule }, "score floor 0.6"),
    ] {
        let mut s: Spec = spec.clone();
        s.nms = Some(planted);
        assert!(same(&forward(&s, &w, image).rows).is_err(), "{defect}");
    }
    for key in [
        "model.24.m.0.weight",
        "model.24.anchors",
        "model.0.conv.weight",
    ] {
        let t = w.get(key).clone();
        let mut scaled = weights_of(name);
        scaled.insert(
            key,
            Tensor::new(t.shape.clone(), t.data.iter().map(|v| v * 1.3).collect()),
        );
        assert!(
            same(&forward(&spec, &scaled, image).rows).is_err(),
            "a scaled {key}"
        );
    }
}

#[test]
fn the_device_lowering_names_the_anchor_decode_and_the_suppression_only() {
    let (_, spec) = task_model(MODELS[0]);
    let lowered = lower(&spec, (64, 64)).expect("lowers");
    let arena = plan::arena(&lowered.program, 2, Precision::Fp32).expect("a plan");
    let ops = launches(&lowered.program, &arena, 2).expect("the device lowering");
    let entries: Vec<&str> = ops
        .ops
        .iter()
        .flat_map(|op| op.entries().iter().map(|(_, e)| *e))
        .collect();
    for want in ["anchor_decode_f32", "yolo_nms_f32", "yolo_rows_nms_f32"] {
        assert!(entries.contains(&want), "{want}");
    }
    assert!(!entries.contains(&"yolo_dfl_f32"));
    assert!(!entries.contains(&"yolo_boxes_f32"));
    assert_eq!(
        lowered.program.buffers[lowered.program.output.0 as usize].c, 6,
        "rows of six values"
    );
}

#[test]
fn a_template_of_the_anchor_free_family_is_refused() {
    use yolors::SpecError;
    use yolors::arch::Template;
    use yolors::manifest::Manifest;
    let manifest = Manifest::read(&task_dir(MODELS[0])).expect("manifest");
    let wrong = Template::builtin("yolov5u", Task::Detect).expect("a template");
    assert!(matches!(
        Spec::from_manifest_with(&manifest, &wrong),
        Err(SpecError::Disagrees { .. } | SpecError::Live(_))
    ));
}

#[test]
fn the_v5_graph_is_refused_by_the_template_of_the_later_yamls_and_the_reverse() {
    use yolors::SpecError;
    use yolors::arch::Template;
    use yolors::manifest::Manifest;
    for (name, wrong) in [
        ("tiny_detect_v5_focus", "yolov5"),
        ("tiny_detect_v5", "yolov5-v5"),
    ] {
        let manifest = Manifest::read(&task_dir(name)).expect("manifest");
        let template = Template::builtin(wrong, Task::Detect).expect("a template");
        assert!(
            matches!(
                Spec::from_manifest_with(&manifest, &template),
                Err(SpecError::Disagrees { .. } | SpecError::Live(_))
            ),
            "{name} against the {wrong} template"
        );
    }
}
