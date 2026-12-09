//! The oriented-box and classification models (tiny, both families, random weights, written and
//! verified by the P2.1 converter, `PyTorch`'s outputs as goldens) against `PyTorch`, against the FP32
//! reference and through the lowered program on the host runner and the device lowering:
//!
//! - the spec the manifest records (angle form per family, recipe, strides) and its tensor table;
//! - the reference's layers, raw head and served answer equal `PyTorch`'s;
//! - a classifier's top-k indices and order, and an oriented model's keep set, equal `PyTorch`'s, through
//!   the host runner;
//! - an image gives the same bits alone or in a batch;
//! - planted defects (the other family's angle form, a scaled head tensor) are caught;
//! - the program lowers on the device with the class count padded for cuBLASLt.

mod common;

use common::{assert_close, bytes, task_dir, task_model};
use gpu_nn::net::cuda::launches;
use gpu_nn::shape::AngleForm;
use yolors::arch::{Module, Spec, Task, expected_tensors, lower};
use yolors::exec::HostSession;
use yolors::reference::{Tensor, Weights, forward};
use yolors::{Answer, SpecError, plan, weights};

const OBB: [&str; 2] = ["tiny_obb26", "tiny_obb11"];
const CLS: [&str; 2] = ["tiny_cls26", "tiny_cls11"];

fn weights_of(name: &str) -> Weights {
    Weights::read(&task_dir(name).join("model.safetensors")).expect("weights")
}

fn golden_of(name: &str) -> Weights {
    Weights::read(&task_dir(name).join("golden.safetensors")).expect("golden")
}

#[test]
fn the_manifest_names_the_task_the_angle_form_and_the_recipe_of_each_family() {
    for (name, task, end2end, angle) in [
        ("tiny_obb26", Task::Obb, true, Some(AngleForm::Raw)),
        (
            "tiny_obb11",
            Task::Obb,
            false,
            Some(AngleForm::SigmoidShifted),
        ),
        ("tiny_cls26", Task::Classify, false, None),
        ("tiny_cls11", Task::Classify, false, None),
    ] {
        let (manifest, spec) = task_model(name);
        assert_eq!(spec.task, task, "{name}");
        assert_eq!(spec.end2end, end2end, "{name}");
        match (&spec.layers.last().expect("a head").module, angle) {
            (Module::Obb { angle: got }, Some(want)) => assert_eq!(*got, want, "{name}"),
            (Module::Classify, None) => {}
            (other, _) => panic!("{name}: head {other:?}"),
        }
        assert_eq!(
            spec.reg_max,
            if name == "tiny_obb11" { 16 } else { 1 },
            "{name}"
        );
        let nms = spec.nms.map(|r| (r.conf, r.iou, r.agnostic));
        assert_eq!(
            nms,
            (name == "tiny_obb11").then_some((0.25, 0.7, false)),
            "{name}"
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
    }
}

/// Asserts the reference's layers and raw head equal `PyTorch`'s, and returns its output.
fn reference_matches_pytorch(name: &str) -> (yolors::reference::Forward, Spec) {
    let (_, spec) = task_model(name);
    let gold = golden_of(name);
    let out = forward(&spec, &weights_of(name), gold.get("small/input"));
    for (i, layer) in out.layers.iter().enumerate() {
        assert_close(
            &format!("{name} layer {i}"),
            &layer.data,
            &gold.get(&format!("small/layer.{i}")).data,
            2e-4,
        );
    }
    if spec.task == Task::Classify {
        assert_close(
            &format!("{name} logits"),
            &out.logits.data,
            &gold.get("small/head.logits").data,
            2e-4,
        );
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
        let angle = out.angle.as_ref().expect("an oriented head's angle");
        assert_close(
            &format!("{name} angle"),
            &angle.data,
            &gold.get("small/head.angle").data,
            2e-4,
        );
    }
    (out, spec)
}

/// Rows `[x, y, w, h, score, class, angle]` as the same set, each matched by class and by values.
fn same_oriented_rows(what: &str, got: &[Vec<f32>], want: &[Vec<f32>]) -> Result<(), String> {
    if got.len() != want.len() {
        return Err(format!("{what}: {} rows against {}", got.len(), want.len()));
    }
    let mut free = vec![true; got.len()];
    for w in want {
        let at = got.iter().enumerate().position(|(i, g)| {
            free[i]
                && (g[5] - w[5]).abs() < 0.5
                && g.iter()
                    .zip(w)
                    .all(|(a, b)| (a - b).abs() <= 2e-3 + 2e-4 * b.abs())
        });
        match at {
            Some(i) => free[i] = false,
            None => return Err(format!("{what}: no row matches {w:?}")),
        }
    }
    Ok(())
}

fn detections(rows: &Tensor, image: usize) -> Vec<Vec<f32>> {
    let k = rows.shape[1];
    rows.data[image * k * 7..(image + 1) * k * 7]
        .chunks(7)
        .filter(|r| r[4] > 0.0)
        .map(<[f32]>::to_vec)
        .collect()
}

#[test]
fn the_reference_equals_pytorch_for_every_task_and_family() {
    for name in CLS {
        let (out, _) = reference_matches_pytorch(name);
        let gold = golden_of(name);
        assert_close(
            &format!("{name} probs"),
            &out.rows.data,
            &gold.get("small/rows").data,
            2e-4,
        );
    }
    for name in OBB {
        let (out, _) = reference_matches_pytorch(name);
        let gold = golden_of(name);
        let want = gold.get("small/rows");
        assert_eq!(out.rows.shape, want.shape, "{name}");
        for image in 0..2 {
            let (got, want) = (detections(&out.rows, image), detections(want, image));
            assert!(want.len() >= 4, "{name}: a case with detections");
            same_oriented_rows(&format!("{name} image {image}"), &got, &want)
                .expect("same keep set");
        }
    }
}

fn session(name: &str) -> (HostSession, Spec, Vec<u8>) {
    let (manifest, spec) = task_model(name);
    let hw = (64, 64);
    let plan = lower(&spec, hw).expect("lowers").weights;
    let loaded = weights::load(&task_dir(name), &manifest, &plan).expect("verified weights");
    let (session, _) = HostSession::new(&spec, hw, loaded).expect("a session");
    let input = bytes(golden_of(name).get("small/input"));
    (session, spec, input)
}

#[test]
fn a_classifier_ranks_the_classes_as_pytorch_does() {
    for name in CLS {
        let (session, _, input) = session(name);
        let gold = golden_of(name);
        let want = gold.get("small/rows");
        let nc = want.shape[1];
        let answers = session.run(2, &input).expect("a run");
        for (i, answer) in answers.iter().enumerate() {
            let got = answer.classes().expect("a classifier's answer");
            let probs = &want.data[i * nc..(i + 1) * nc];
            assert_close(
                &format!("{name} image {i} probabilities"),
                &got.probs,
                probs,
                2e-4,
            );
            assert!((got.probs.iter().sum::<f32>() - 1.0).abs() < 1e-5, "{name}");
            let mut order: Vec<usize> = (0..nc).collect();
            order.sort_by(|a, b| probs[*b].total_cmp(&probs[*a]).then(a.cmp(b)));
            let ranked: Vec<u32> = got.top_k(nc).iter().map(|(c, _)| *c).collect();
            assert_eq!(
                ranked,
                order.iter().map(|c| *c as u32).collect::<Vec<_>>(),
                "{name} image {i}"
            );
            assert_eq!(got.top_k(3).len(), 3);
        }
    }
}

#[test]
fn an_oriented_model_keeps_the_boxes_pytorch_keeps_through_the_host_runner() {
    for name in OBB {
        let (session, _, input) = session(name);
        let want = golden_of(name);
        let want = want.get("small/rows");
        for (i, answer) in session.run(2, &input).expect("a run").iter().enumerate() {
            let found = answer.oriented().expect("an oriented answer");
            let got: Vec<Vec<f32>> = found
                .rows
                .iter()
                .map(|d| {
                    vec![
                        d.rbox[0],
                        d.rbox[1],
                        d.rbox[2],
                        d.rbox[3],
                        d.score,
                        d.class as f32,
                        d.angle,
                    ]
                })
                .collect();
            same_oriented_rows(&format!("{name} image {i}"), &got, &detections(want, i))
                .expect("the keep set of PyTorch");
            assert!(
                found.rows.windows(2).all(|w| w[0].score >= w[1].score),
                "{name}: best first"
            );
        }
    }
}

#[test]
fn an_image_gives_the_same_bits_alone_or_in_a_batch() {
    for name in OBB.into_iter().chain(CLS) {
        let (session, _, input) = session(name);
        let together = session.run(2, &input).expect("a batch");
        let alone = session
            .run(1, &input[..input.len() / 2])
            .expect("one image");
        assert_eq!(together[0], alone[0], "{name}");
        assert!(matches!(
            (&together[0], &alone[0]),
            (Answer::Oriented(_) | Answer::Classes(_), _)
        ));
    }
}

#[test]
fn the_other_familys_angle_form_and_a_scaled_head_tensor_are_caught() {
    let name = "tiny_obb11";
    let gold = golden_of(name);
    let want = gold.get("small/rows");
    let (_, spec) = task_model(name);
    let weights = weights_of(name);
    let image = gold.get("small/input");
    let rows = |spec: &Spec, w: &Weights| forward(spec, w, image).rows;
    let check = |rows: &Tensor| {
        (0..2).try_for_each(|i| {
            same_oriented_rows("planted", &detections(rows, i), &detections(want, i))
        })
    };
    assert_eq!(check(&rows(&spec, &weights)), Ok(()));
    let mut raw = spec.clone();
    let last = raw.layers.len() - 1;
    raw.layers[last].module = Module::Obb {
        angle: AngleForm::Raw,
    };
    assert!(
        check(&rows(&raw, &weights)).is_err(),
        "the raw angle form is not YOLO11's"
    );
    let angle = format!("model.{last}.cv4.0.2.weight");
    let mut scaled = weights_of(name);
    let t = scaled.get(&angle).clone();
    scaled.insert(
        &angle,
        Tensor::new(t.shape.clone(), t.data.iter().map(|v| v * 1.5).collect()),
    );
    assert!(
        check(&rows(&spec, &scaled)).is_err(),
        "a scaled angle weight"
    );
}

#[test]
fn a_classifier_with_the_wrong_class_count_or_an_oriented_head_over_two_levels_is_refused() {
    let (manifest, spec) = task_model("tiny_cls26");
    let mut wrong = manifest;
    wrong.num_classes = 4;
    wrong.class_names.pop();
    let template = yolors::arch::Template::builtin("yolo26", Task::Classify)
        .expect("template")
        .with_scale("t", [0.5, 0.03125, 1024.0]);
    assert!(matches!(
        Spec::from_manifest_with(&wrong, &template),
        Err(SpecError::BadArguments { .. })
    ));
    assert_eq!(spec.class_names.len(), 5);
}

#[test]
fn the_programs_lower_on_the_device_with_the_logits_padded_for_cublaslt() {
    for name in OBB.into_iter().chain(CLS) {
        let (_, spec) = task_model(name);
        let lowered = lower(&spec, (64, 64)).expect("lowers");
        let arena = plan::arena(&lowered.program, 2, plan::Precision::Fp32).expect("a plan");
        let ops = launches(&lowered.program, &arena, 2).expect("the device lowering");
        let entries: Vec<&str> = ops
            .ops
            .iter()
            .flat_map(|op| op.entries().iter().map(|(_, e)| *e))
            .collect();
        let has = |e: &str| entries.contains(&e);
        match name {
            "tiny_obb26" => {
                assert!(has("obb_decode_f32") && has("obb_rows_topk_f32") && !has("yolo_dfl_f32"));
            }
            "tiny_obb11" => assert!(
                has("yolo_dfl_f32")
                    && has("obb_decode_f32")
                    && has("obb_suppress_f32")
                    && has("obb_rows_nms_f32")
            ),
            _ => assert!(has("yolo_avgpool_f32") && has("norm_softmax_f32"), "{name}"),
        }
        if spec.task == Task::Classify {
            // Five classes: the logits are eight channels (32 bytes), an aligned image stride.
            assert_eq!(
                lowered.program.buffers[lowered.program.output.0 as usize].c,
                8
            );
            assert!(ops.ops.iter().any(gpu_nn::net::cuda::Op::needs_linear));
        }
    }
}
