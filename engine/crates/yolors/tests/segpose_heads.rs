//! The segmentation and pose models (tiny, both families, random weights, written and verified by the
//! converter, Ultralytics' outputs as goldens) against `PyTorch`, against the FP32 reference and through the
//! lowered program on the host runner and the device lowering:
//!
//! - the spec the manifest records (head form per family, prototype head, keypoint form) and its tensor table;
//! - the reference's layers, raw head, prototypes, coefficients, keypoints, served rows and the first masks
//!   equal `PyTorch`'s and `process_mask`'s;
//! - through the host runner a segmentation answer's keep set, coefficients and masks and a pose answer's
//!   keep set and keypoints equal the reference's;
//! - an image gives the same bits alone or in a batch;
//! - planted defects (a scaled keypoint, coefficient or prototype tensor) are caught;
//! - the YOLO26 programs lower on the device with the new kernels, the YOLO11 ones through the DFL, the box
//!   decode and the axis-aligned NMS (kernel K10), and a YOLO11 answer keeps what `NMSModel` keeps.

mod common;

use common::{
    assert_close, bytes, same_rows, served_rows, task_dir, task_model, widened, widened_spec,
};
use gpu_nn::net::cuda::{Op, launches, launches_fp16};
use gpu_nn::net::fp16::{Cast, Format, Fp16Program, Precision};
use gpu_nn::net::host::{HostError, run_fp16, run_walked};
use gpu_nn::net::tune::{Tiles, TuneTable};
use gpu_nn::net::{BufferId, Program, Step};
use gpu_nn::shape::KeypointForm;
use yolors::arch::{Module, Spec, Task, expected_tensors, lower};
use yolors::exec::HostSession;
use yolors::reference::{Tensor, Weights, forward, masks_of};
use yolors::{Answer, plan, weights};

const SEG: [&str; 2] = ["tiny_seg26", "tiny_seg11"];
const POSE: [&str; 2] = ["tiny_pose26", "tiny_pose11"];
const E2E: [&str; 2] = ["tiny_seg26", "tiny_pose26"];
/// Rows of the golden masks per image.
const MASK_ROWS: usize = 8;

fn weights_of(name: &str) -> Weights {
    Weights::read(&task_dir(name).join("model.safetensors")).expect("weights")
}

fn golden_of(name: &str) -> Weights {
    Weights::read(&task_dir(name).join("golden.safetensors")).expect("golden")
}

#[test]
fn the_manifest_names_the_task_the_head_form_and_the_recipe_of_each_family() {
    for (name, task, end2end) in [
        ("tiny_seg26", Task::Segment, true),
        ("tiny_seg11", Task::Segment, false),
        ("tiny_pose26", Task::Pose, true),
        ("tiny_pose11", Task::Pose, false),
    ] {
        let (manifest, spec) = task_model(name);
        assert_eq!(spec.task, task, "{name}");
        assert_eq!(spec.end2end, end2end, "{name}");
        assert_eq!(spec.reg_max, if end2end { 1 } else { 16 }, "{name}");
        match (&spec.layers.last().expect("a head").module, name) {
            (Module::Segment { nm, proto26, .. }, "tiny_seg26" | "tiny_seg11") => {
                assert_eq!((*nm, *proto26), (32, end2end), "{name}");
            }
            (Module::Pose { kpt, form }, "tiny_pose26") => {
                assert_eq!((*kpt, *form), ([5, 3], KeypointForm::Plain), "{name}");
            }
            (Module::Pose { kpt, form }, "tiny_pose11") => {
                assert_eq!((*kpt, *form), ([4, 2], KeypointForm::Scaled), "{name}");
            }
            (other, _) => panic!("{name}: head {other:?}"),
        }
        if end2end {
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
}

#[test]
fn the_yolo11_heads_lower_through_the_box_decode_and_the_suppression_kernels() {
    for name in ["tiny_seg11", "tiny_pose11"] {
        let (_, spec) = task_model(name);
        let lowered = lower(&spec, (64, 64)).expect("lowers");
        let arena = plan::arena(&lowered.program, 2, Precision::Fp32).expect("a plan");
        let ops = launches(&lowered.program, &arena, 2).expect("the device lowering");
        let entries: Vec<&str> = ops
            .ops
            .iter()
            .flat_map(|op| op.entries().iter().map(|(_, e)| *e))
            .collect();
        let has = |e: &str| entries.contains(&e);
        assert!(
            has("yolo_dfl_f32")
                && has("yolo_boxes_f32")
                && has("yolo_nms_f32")
                && has("yolo_rows_nms_f32"),
            "{name}"
        );
        assert!(
            !has("yolo_rows_extra_f32") && !has("yolo_decode_rows_f32"),
            "{name}: no one-to-one decode"
        );
        let out = lowered.program.buffers[lowered.program.output.0 as usize];
        let want = if name == "tiny_seg11" {
            6 + 32 + 64 * 64 / 4
        } else {
            6 + 8
        };
        assert_eq!(out.c, want, "{name}");
    }
}

#[test]
fn the_widened_segmentation_models_have_an_fp16_form_and_upsample_on_the_tensor_cores() {
    // The prototype head's upsample was a step of the FP32 island, and the FP16 convolution after it
    // read the map the island wrote, for which there is no cast.
    for name in SEG {
        let (_, spec) = widened_spec(name);
        let lowered = lower(&spec, (64, 64)).expect("lowers");
        let fp = Fp16Program::new(&lowered.program).expect("an FP16 form");
        let arena = plan::arena_fp16(&fp, 4).expect("a plan");
        let launch =
            launches_fp16(&fp, &arena, 4, &Tiles(&TuneTable::new())).expect("the device lowering");
        let upsamples = launch
            .ops
            .iter()
            .filter(|op| matches!(op, Op::ConvT2Mma(_)))
            .count();
        assert_eq!(upsamples, 1, "{name}");
    }
}

#[test]
fn no_other_task_has_an_upsample_step_and_each_keeps_its_fp16_form() {
    // What the transposed convolution's FP16 arms can reach: the prototype head alone.
    for name in [
        "tiny_pose26",
        "tiny_pose11",
        "tiny_obb26",
        "tiny_obb11",
        "tiny_cls26",
        "tiny_cls11",
    ] {
        let (_, spec) = widened_spec(name);
        let lowered = lower(&spec, (64, 64)).expect("lowers");
        let upsamples = lowered
            .program
            .steps
            .iter()
            .filter(|step| matches!(step, Step::ConvT2(_)))
            .count();
        assert_eq!(upsamples, 0, "{name}");
        assert!(Fp16Program::new(&lowered.program).is_ok(), "{name}");
    }
}

/// The buffer the masks read their prototypes from, and the mask step's index.
fn prototypes_of(program: &Program) -> (BufferId, usize) {
    let found = program
        .steps
        .iter()
        .enumerate()
        .find_map(|(at, step)| match step {
            Step::Masks(masks) => Some((masks.protos.buf, at)),
            _ => None,
        });
    found.expect("a segmentation program has a mask step")
}

fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|v| v.to_bits()).collect()
}

/// The buffer of each anchor's mask coefficients: what the step that builds the answer's rows copies from.
fn coefficients_of(program: &Program) -> BufferId {
    let found = program.steps.iter().find_map(|step| match step {
        Step::RowsExtra(rows) => Some(rows.extra),
        Step::Nms(nms) => nms.extra,
        _ => None,
    });
    found.expect("a segmentation program carries coefficients")
}

/// Asserts every value of `half` within 4 units of FP16 (2^-11) of the largest value of `full` (a chosen bar:
/// the branch has no derived one).
fn assert_near(what: &str, half: &[f32], full: &[f32]) {
    let widest = full.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    assert!(widest > 0.1, "{what}: values to compare");
    assert_eq!(half.len(), full.len(), "{what}");
    for (at, (half, full)) in half.iter().zip(full).enumerate() {
        assert!(
            (half - full).abs() <= widest / 512.0,
            "{what} value {at}: {half} against {full}, largest {widest}"
        );
    }
}

#[test]
fn the_lowered_fp16_program_of_a_segmentation_model_walks_as_the_fp16_emulation_and_near_fp32() {
    // The FP16 emulation runs a program before its rewrite for the card, so it never met a twin
    // or a cast, and the missing cast behind the FP32 upsample was seen by no host test.
    for name in SEG {
        let model = widened(name);
        let lowered = lower(&model.spec, (64, 64)).expect("lowers");
        let loaded = weights::load(model.dir.path(), &model.manifest, &lowered.weights)
            .expect("verified weights");
        let fp = Fp16Program::new(&lowered.program).expect("an FP16 form");
        let input = bytes(golden_of(name).get("small/input"));
        let (protos, masks_at) = prototypes_of(&lowered.program);
        let coefficients = coefficients_of(&lowered.program);
        let walk = |casts: &[Cast], batch: usize| {
            let program = (&fp.program, casts, &fp.fp16_steps[..]);
            let images = &input[..input.len() / 2 * batch];
            run_walked(program, &loaded, (batch, images), &[protos, coefficients])
        };
        let walked = walk(&fp.casts, 2).expect("the walk");

        let arena = plan::arena(&lowered.program, 2, Precision::Fp32).expect("a plan");
        let plain = run_fp16(&lowered.program, &loaded, &arena, 2, &input).expect("a run");
        assert_eq!(bits(&walked[0]), bits(&plain), "{name}");

        // The mask step reads the prototypes through a cast from their FP16 twin. The walk sees
        // that cast left out, or run after its reader.
        let at = fp
            .casts
            .iter()
            .position(|c| c.to == Format::F32 && c.dst.buf == protos)
            .expect("a cast of the prototypes");
        let mut late = fp.casts.clone();
        late[at].at = masks_at + 1;
        let mut without = fp.casts.clone();
        without.remove(at);
        let alone = walk(&fp.casts, 1).expect("the walk of one image");
        for (what, casts) in [("without", without), ("late", late)] {
            match walk(&casts, 1) {
                Err(HostError::Operands(why)) => {
                    assert!(why.contains("before it is written"), "{name} {what}: {why}");
                }
                Ok(out) => assert_ne!(bits(&out[0]), bits(&alone[0]), "{name} {what}"),
                Err(other) => panic!("{name} {what}: {other}"),
            }
        }

        // The mask branch's two results, the prototypes and each anchor's coefficients: the step that
        // puts them together is FP32 at both precisions. The kept rows are not compared: they are
        // the detector's, and on random weights the YOLO11 suppression keeps other boxes of a tie.
        let program = (&lowered.program, &[][..], &[][..]);
        let reference = run_walked(program, &loaded, (2, &input), &[protos, coefficients])
            .expect("the FP32 reference");
        assert_near(&format!("{name} prototypes"), &walked[1], &reference[1]);
        assert_near(&format!("{name} coefficients"), &walked[2], &reference[2]);
    }
}

/// The golden tensor `key` of image `image` as a `[1, ...]` tensor.
fn image_of(gold: &Weights, key: &str, image: usize) -> Tensor {
    let t = gold.get(key);
    let each: usize = t.shape[1..].iter().product();
    let mut shape = t.shape.clone();
    shape[0] = 1;
    Tensor::new(shape, t.data[image * each..(image + 1) * each].to_vec())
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
    if spec.task == Task::Segment {
        let coeffs = out.coeffs.as_ref().expect("coefficients");
        let protos = out.protos.as_ref().expect("prototypes");
        assert_close(
            &format!("{name} coefficients"),
            &coeffs.data,
            &gold.get("small/head.coeffs").data,
            2e-4,
        );
        assert_close(
            &format!("{name} prototypes"),
            &protos.data,
            &gold.get("small/head.protos").data,
            2e-4,
        );
    } else {
        let kpts = out.kpts.as_ref().expect("keypoints");
        assert_close(
            &format!("{name} raw keypoints"),
            &kpts.data,
            &gold.get("small/head.kpts").data,
            2e-4,
        );
    }
    (out, spec)
}

/// The share of pixels on which two sets of 0/1 masks differ.
fn mask_mismatch(got: &[Vec<u8>], want: &[f32]) -> f64 {
    let flat: Vec<u8> = got.iter().flatten().copied().collect();
    assert_eq!(flat.len(), want.len(), "mask pixels");
    flat.iter()
        .zip(want)
        .filter(|(g, w)| (f32::from(**g) - **w).abs() > 0.5)
        .count() as f64
        / want.len() as f64
}

#[test]
fn the_reference_equals_pytorch_for_every_task_and_family() {
    for name in SEG.into_iter().chain(POSE) {
        let (out, spec) = reference_matches_pytorch(name);
        let gold = golden_of(name);
        let want = gold.get("small/rows");
        assert_eq!(out.rows.shape, want.shape, "{name}");
        for image in 0..2 {
            let (got, want) = (served_rows(&out.rows, image), served_rows(want, image));
            assert!(want.len() >= 4, "{name}: a case with detections");
            same_rows(&format!("{name} image {image}"), &got, &want).expect("same keep set");
        }
        if spec.task == Task::Segment {
            let protos = out.protos.as_ref().expect("prototypes");
            let masks = masks_of(&out.rows, protos, ((64, 64), MASK_ROWS));
            let want = gold.get("small/masks");
            assert!(
                want.data.iter().any(|v| *v > 0.0),
                "{name}: masks with pixels"
            );
            let miss = mask_mismatch(&masks, &want.data);
            assert!(miss < 1e-3, "{name}: {miss} of the mask pixels differ");
        }
    }
}

fn session(name: &str) -> (HostSession, Vec<u8>) {
    let (manifest, spec) = task_model(name);
    let hw = (64, 64);
    let plan = lower(&spec, hw).expect("lowers").weights;
    let loaded = weights::load(&task_dir(name), &manifest, &plan).expect("verified weights");
    let (session, _) = HostSession::new(&spec, hw, loaded).expect("a session");
    (session, bytes(golden_of(name).get("small/input")))
}

#[test]
fn a_segmentation_model_keeps_the_rows_and_masks_pytorch_does_through_the_host_runner() {
    for name in SEG {
        segmentation_matches_pytorch(name);
    }
}

fn segmentation_matches_pytorch(name: &str) {
    let (session, input) = session(name);
    let gold = golden_of(name);
    let want = gold.get("small/rows");
    for (image, answer) in session.run(2, &input).expect("a run").iter().enumerate() {
        let Answer::Segmented(found) = answer else {
            panic!("a segmentation answer, got {answer:?}")
        };
        let got: Vec<Vec<f32>> = found
            .rows
            .iter()
            .map(|r| {
                let mut row = [r.detection.bbox.as_slice(), &[r.detection.score]].concat();
                row.push(r.detection.class as f32);
                row.extend(&r.coefficients);
                row
            })
            .collect();
        same_rows(
            &format!("{name} image {image}"),
            &got,
            &served_rows(want, image),
        )
        .expect("the keep set of PyTorch");
        assert!(
            found
                .rows
                .windows(2)
                .all(|w| w[0].detection.score >= w[1].detection.score)
        );
        let masks: Vec<Vec<u8>> = found
            .rows
            .iter()
            .take(MASK_ROWS)
            .map(|r| r.mask.clone())
            .collect();
        let golden = image_of(&gold, "small/masks", image);
        let miss = mask_mismatch(&masks, &golden.data);
        assert!(
            miss < 1e-3,
            "image {image}: {miss} of the mask pixels differ"
        );
        assert_eq!(found.mask_hw, (64, 64));
    }
}

#[test]
fn a_pose_model_keeps_the_rows_and_keypoints_pytorch_does_through_the_host_runner() {
    for name in POSE {
        let (session, input) = session(name);
        let want = golden_of(name);
        let want = want.get("small/rows");
        for (image, answer) in session.run(2, &input).expect("a run").iter().enumerate() {
            let Answer::Posed(found) = answer else {
                panic!("a pose answer, got {answer:?}")
            };
            let got: Vec<Vec<f32>> = found
                .rows
                .iter()
                .map(|r| {
                    let mut row = [r.detection.bbox.as_slice(), &[r.detection.score]].concat();
                    row.push(r.detection.class as f32);
                    for k in &r.keypoints {
                        row.extend([k.x, k.y]);
                        row.extend(k.visible);
                    }
                    row
                })
                .collect();
            same_rows(
                &format!("{name} image {image}"),
                &got,
                &served_rows(want, image),
            )
            .expect("the keep set and keypoints of PyTorch");
            let count = if name == "tiny_pose26" { 5 } else { 4 };
            assert!(found.rows.iter().all(|r| r.keypoints.len() == count));
        }
    }
}

#[test]
fn an_image_gives_the_same_bits_alone_or_in_a_batch() {
    for name in E2E {
        let (session, input) = session(name);
        let together = session.run(2, &input).expect("a batch");
        let alone = session
            .run(1, &input[..input.len() / 2])
            .expect("one image");
        assert_eq!(together[0], alone[0], "{name}");
    }
}

#[test]
fn planted_defects_are_caught() {
    // A scaled head tensor in each model.
    for (name, tensor) in [
        ("tiny_pose26", "cv4_kpts.0.weight"),
        ("tiny_seg26", "cv4.0.2.weight"),
        ("tiny_seg26", "proto.upsample.weight"),
    ] {
        let gold = golden_of(name);
        let want = gold.get("small/rows");
        let (_, spec) = task_model(name);
        let mut w = weights_of(name);
        let last = spec.layers.len() - 1;
        let key = if tensor.starts_with("cv4") {
            format!("model.{last}.one2one_{tensor}")
        } else {
            format!("model.{last}.{tensor}")
        };
        let t = w.get(&key).clone();
        w.insert(
            &key,
            Tensor::new(t.shape.clone(), t.data.iter().map(|v| v * 1.5).collect()),
        );
        let out = forward(&spec, &w, gold.get("small/input"));
        let mut same = (0..2).all(|i| {
            same_rows("planted", &served_rows(&out.rows, i), &served_rows(want, i)).is_ok()
        });
        if let Some(protos) = &out.protos {
            // The prototypes only change the masks, not the rows.
            let masks = masks_of(&out.rows, protos, ((64, 64), MASK_ROWS));
            same &= mask_mismatch(&masks, &gold.get("small/masks").data) < 1e-3;
        }
        assert!(!same, "{name}: a scaled {tensor} is caught");
    }
}

#[test]
fn the_yolo26_programs_lower_on_the_device_with_the_new_kernels() {
    for name in E2E {
        let (_, spec) = task_model(name);
        let lowered = lower(&spec, (64, 64)).expect("lowers");
        let arena = plan::arena(&lowered.program, 2, Precision::Fp32).expect("a plan");
        let ops = launches(&lowered.program, &arena, 2).expect("the device lowering");
        let entries: Vec<&str> = ops
            .ops
            .iter()
            .flat_map(|op| op.entries().iter().map(|(_, e)| *e))
            .collect();
        let has = |e: &str| entries.contains(&e);
        assert!(
            has("yolo_rows_extra_f32") && has("yolo_decode_rows_f32"),
            "{name}"
        );
        if name == "tiny_seg26" {
            assert!(
                has("yolo_convt2_f32") && has("yolo_mask_logits_f32") && has("yolo_masks_f32"),
                "{name}"
            );
            // 32 coefficients and the packed masks of 64 x 64 pixels follow the six values of a row.
            let out = lowered.program.buffers[lowered.program.output.0 as usize];
            assert_eq!(out.c, 6 + 32 + 64 * 64 / 4);
        } else {
            assert!(has("yolo_kpts_f32"), "{name}");
            assert_eq!(
                lowered.program.buffers[lowered.program.output.0 as usize].c,
                6 + 15
            );
        }
    }
}
