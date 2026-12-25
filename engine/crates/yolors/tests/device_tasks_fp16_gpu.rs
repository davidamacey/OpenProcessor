//! FP16 on a card for the segmentation, pose, oriented-box and classification models against the host FP16 emulation,
//! and the FP32 comparison the YOLO11 segmentation and pose fixtures did not have in `device_gpu.rs`.
//!
//! The committed tiny task fixtures (`make_task_fixtures.py`, width 0.03125) hold convolutions that read 2 or 4
//! channels, which have no tensor-core kernel, so they have no FP16 form. The FP16 tests build each fixture's
//! architecture at the width of `tiny_detect_w8` (every channel count a multiple of 8) from the fixture's own
//! manifest, with synthetic weights.
//!
//! Needs `--features kernels`, a card of compute capability 8.0 or newer and `CUDAKIT_REQUIRE_GPU=1`:
//! `CUDAKIT_REQUIRE_GPU=1 cargo test -p yolors --features kernels --test device_tasks_fp16_gpu -- --ignored`

mod common;
mod device_support;

use std::f32::consts::PI;
use std::path::Path;

use common::wide_tower::noise;
use common::{assert_close, bytes, task_dir, task_golden, task_model, widened_spec};
use device_support::{Card, card};
use gpu_nn::net::fp16::Precision;
use gpu_nn::net::tune::TuneTable;
use gpu_runtime::{ModelId, Sha256Digest};
use safetensors::Dtype;
use safetensors::tensor::TensorView;
use yolors::arch::{Spec, WeightPlan, expected_tensors, lower};
use yolors::exec::{DeviceSession, HostSession, ModelFiles};
use yolors::manifest::Manifest;
use yolors::{Answer, Detection, weights};

/// One FP16 step of a score or a probability.
const STEP: f32 = 1.0 / 1024.0;
/// One FP16 step of a box coordinate of the 64 pixel input.
const PIXELS: f32 = 64.0 * STEP;
/// One FP16 step of a raw keypoint offset below 8 cells (1/256) at stride 32, doubled by YOLO11's decode.
const KEYPOINT: f32 = 2.0 * 32.0 / 256.0;

/// A fixture's architecture widened ([`widened_spec`]), as a model folder on disk (deleted on drop).
struct Widened {
    dir: tempfile::TempDir,
    manifest: Manifest,
    spec: Spec,
}

fn widened(name: &str) -> Widened {
    let (_, spec) = widened_spec(name);
    let dir = tempfile::tempdir().expect("a folder");
    let text = std::fs::read_to_string(task_dir(name).join("model.json")).expect("model.json");
    let mut json: serde_json::Value = serde_json::from_str(&text).expect("json");
    json["tensors"] = write_weights(&spec, &dir.path().join("model.safetensors")).into();
    let manifest = Manifest::parse(&json.to_string()).expect("a manifest");
    Widened {
        dir,
        manifest,
        spec,
    }
}

/// Writes every tensor `spec` reads, with fixed pseudo-random values, and returns the manifest's table of them.
fn write_weights(spec: &Spec, path: &Path) -> serde_json::Map<String, serde_json::Value> {
    let plan = expected_tensors(spec).expect("the tensors");
    let tensors: Vec<(String, Vec<usize>, Vec<u8>)> = plan
        .iter()
        .flat_map(WeightPlan::parts)
        .enumerate()
        .map(|(at, part)| {
            let taps: usize = part.shape.iter().skip(1).product();
            // A one-to-many head keeps only the rows above a score floor: class biases near zero keep some.
            let scale = if part.shape.len() == 1 && part.name.contains(".cv3.") {
                0.5
            } else {
                1.5 / (taps as f32).sqrt()
            };
            let data = noise(part.shape.iter().product(), at as u32 * 7919 + 1)
                .flat_map(|v| (v * scale).to_le_bytes())
                .collect();
            (part.name, part.shape, data)
        })
        .collect();
    let views = tensors.iter().map(|(name, shape, data)| {
        let view = TensorView::new(Dtype::F32, shape.clone(), data).expect("a tensor view");
        (name.as_str(), view)
    });
    safetensors::serialize_to_file(views, None, path).expect("the weights file");
    tensors
        .iter()
        .map(|(name, shape, data)| {
            let entry = serde_json::json!({
                "shape": shape,
                "precision": "fp32",
                "sha256": Sha256Digest::of(data).to_string(),
            });
            (name.clone(), entry)
        })
        .collect()
}

/// An answer as rows of `(value, how far it may differ between two FP16 runs)`; a segmented row's mask is not
/// among them ([`assert_same_answer`]).
fn cells(answer: &Answer) -> Vec<Vec<(f32, f32)>> {
    let boxed = |d: &Detection| {
        let mut row: Vec<(f32, f32)> = d.bbox.iter().map(|v| (*v, PIXELS)).collect();
        row.extend([(d.score, STEP), (d.class as f32, 0.0)]);
        row
    };
    match answer {
        Answer::Posed(p) => p
            .rows
            .iter()
            .map(|r| {
                let mut row = boxed(&r.detection);
                for k in &r.keypoints {
                    row.extend([(k.x, KEYPOINT), (k.y, KEYPOINT)]);
                    row.extend(k.visible.map(|v| (v, STEP)));
                }
                row
            })
            .collect(),
        Answer::Oriented(o) => o
            .rows
            .iter()
            .map(|r| {
                let mut row: Vec<(f32, f32)> = r.rbox.iter().map(|v| (*v, PIXELS)).collect();
                row.extend([(r.score, STEP), (r.class as f32, 0.0), (r.angle, PI * STEP)]);
                row
            })
            .collect(),
        Answer::Classes(c) => vec![c.probs.iter().map(|p| (*p, STEP)).collect()],
        Answer::Segmented(s) => s
            .rows
            .iter()
            .map(|r| {
                let mut row = boxed(&r.detection);
                // One FP16 step at the coefficient's own size.
                row.extend(r.coefficients.iter().map(|c| (*c, STEP * c.abs().max(1.0))));
                row
            })
            .collect(),
        Answer::Detections(_) => panic!("no FP16 test for {answer:?}"),
    }
}

/// Asserts the same rows, each matched once: two near-equal scores may swap places between two runs. Returns, for
/// each row of `want`, the row of `got` it matched.
fn assert_same_cells(what: &str, got: &Answer, want: &Answer) -> Vec<usize> {
    let (got, want) = (cells(got), cells(want));
    assert!(!want.is_empty(), "{what}: nothing to compare");
    assert_eq!(got.len(), want.len(), "{what}: rows");
    let mut free = vec![true; got.len()];
    let mut matched = Vec::with_capacity(want.len());
    for w in &want {
        let at = got.iter().enumerate().position(|(i, g)| {
            free[i]
                && g.len() == w.len()
                && g.iter()
                    .zip(w)
                    .all(|((a, _), (b, step))| (a - b).abs() <= *step)
        });
        let i = at.unwrap_or_else(|| panic!("{what}: no row matches {w:?}"));
        free[i] = false;
        matched.push(i);
    }
    matched
}

/// [`assert_same_cells`], then for segmentations each matched pair of masks: at most one pixel in a thousand
/// differs, since a logit near zero may fall on either side.
fn assert_same_answer(what: &str, got: &Answer, want: &Answer) {
    let matched = assert_same_cells(what, got, want);
    let (Answer::Segmented(got), Answer::Segmented(want)) = (got, want) else {
        return;
    };
    for (i, w) in matched.into_iter().zip(&want.rows) {
        let mask = &got.rows[i].mask;
        assert_eq!(mask.len(), w.mask.len(), "{what}");
        let off = mask.iter().zip(&w.mask).filter(|(x, y)| x != y).count();
        assert!(off * 1000 <= mask.len(), "{what}: {off} mask pixels differ");
    }
}

/// `batch` images (`name`'s two golden inputs, repeated) in FP16: the card answers what the host FP16 emulation
/// answers, and the first image alone answers the bits it answers in the batch.
fn fp16_is_the_host_fp16(card: &Card, name: &str, batch: usize) {
    let model = widened(name);
    let files = ModelFiles {
        folder: model.dir.path(),
        manifest: &model.manifest,
        spec: &model.spec,
    };
    let lowered = lower(&model.spec, (64, 64)).expect("lowers");
    let plan = weights::load(files.folder, files.manifest, &lowered.weights).expect("weights");
    let (host, _) = HostSession::new(&model.spec, (64, 64), plan).expect("a host session");
    let image: Vec<u8> = bytes(task_golden(name).get("small/input"))
        .into_iter()
        .cycle()
        .take(batch * 3 * 64 * 64)
        .collect();
    let want = host
        .run_at(Precision::Fp16, batch, &image)
        .expect("host FP16 run");
    let mut device = DeviceSession::with_precision(
        &card.runtime,
        (&card.store, &ModelId::new(&format!("{name}_w8"))),
        files,
        ((64, 64), batch),
        (Precision::Fp16, &TuneTable::new()),
    )
    .expect("an FP16 device session");
    let got = device
        .run_at(Precision::Fp16, batch, &image)
        .expect("device");
    assert_eq!(got.precision, Precision::Fp16, "{name}");
    assert_eq!(got.answers.len(), want.answers.len(), "{name}: images");
    for (i, (g, w)) in got.answers.iter().zip(&want.answers).enumerate() {
        assert_same_answer(&format!("{name} image {i}"), g, w);
    }
    let alone = device
        .run_at(Precision::Fp16, 1, &image[..image.len() / batch])
        .expect("one image");
    assert_eq!(
        alone.answers[0], got.answers[0],
        "{name}: alone or in a batch, the same bits"
    );
}

#[test]
#[ignore = "needs a card: scripts/test/gpu_device_tests.sh runs it"]
fn the_fp16_pose_rows_on_the_card_are_the_host_fp16_rows_and_batch_invariant() {
    let card = card();
    for name in ["tiny_pose26", "tiny_pose11"] {
        fp16_is_the_host_fp16(&card, name, 2);
    }
}

#[test]
#[ignore = "needs a card: scripts/test/gpu_device_tests.sh runs it"]
fn the_fp16_oriented_rows_on_the_card_are_the_host_fp16_rows_and_batch_invariant() {
    let card = card();
    for name in ["tiny_obb26", "tiny_obb11"] {
        fp16_is_the_host_fp16(&card, name, 2);
    }
}

#[test]
#[ignore = "needs a card: scripts/test/gpu_device_tests.sh runs it"]
fn the_fp16_class_probabilities_on_the_card_are_the_host_fp16_ones_and_batch_invariant() {
    let card = card();
    for name in ["tiny_cls26", "tiny_cls11"] {
        fp16_is_the_host_fp16(&card, name, 2);
    }
}

#[test]
#[ignore = "needs a card: scripts/test/gpu_device_tests.sh runs it"]
fn the_fp16_segmentations_on_the_card_are_the_host_fp16_ones_and_batch_invariant() {
    let card = card();
    for name in ["tiny_seg26", "tiny_seg11"] {
        fp16_is_the_host_fp16(&card, name, 4);
    }
}

fn assert_same_box(what: &str, got: &Detection, want: &Detection) {
    assert_eq!(got.class, want.class, "{what}");
    let values = |d: &Detection| [d.bbox[0], d.bbox[1], d.bbox[2], d.bbox[3], d.score];
    assert_close(what, &values(got), &values(want), 1e-3);
}

/// The FP32 device answer against the host one: the keep set, boxes and scores, the coefficients and keypoints
/// within the product's summation order, the masks but for the pixels a fused multiply-add may flip.
fn assert_same_fp32(what: &str, got: &Answer, want: &Answer) {
    match (got, want) {
        (Answer::Segmented(g), Answer::Segmented(w)) => {
            assert!(!w.rows.is_empty(), "{what}: nothing to compare");
            assert_eq!(g.rows.len(), w.rows.len(), "{what}");
            for (a, b) in g.rows.iter().zip(&w.rows) {
                assert_same_box(what, &a.detection, &b.detection);
                assert_close(what, &a.coefficients, &b.coefficients, 1e-3);
                assert_eq!(a.mask.len(), b.mask.len(), "{what}");
                let off = a.mask.iter().zip(&b.mask).filter(|(x, y)| x != y).count();
                assert!(
                    off * 1000 <= a.mask.len(),
                    "{what}: {off} mask pixels differ"
                );
            }
        }
        (Answer::Posed(g), Answer::Posed(w)) => {
            assert!(!w.rows.is_empty(), "{what}: nothing to compare");
            assert_eq!(g.rows.len(), w.rows.len(), "{what}");
            for (a, b) in g.rows.iter().zip(&w.rows) {
                assert_same_box(what, &a.detection, &b.detection);
                assert_eq!(a.keypoints.len(), b.keypoints.len(), "{what}");
                for (x, y) in a.keypoints.iter().zip(&b.keypoints) {
                    assert!(
                        (x.x - y.x).abs() < 1e-2 && (x.y - y.y).abs() < 1e-2,
                        "{what}: {x:?} against {y:?}"
                    );
                }
            }
        }
        other => panic!("{what}: {other:?}"),
    }
}

#[test]
#[ignore = "needs a card: scripts/test/gpu_device_tests.sh runs it"]
fn the_device_answers_are_the_host_answers_for_the_yolo11_segmentation_and_pose_models() {
    let card = card();
    for name in ["tiny_seg11", "tiny_pose11"] {
        let (manifest, spec) = task_model(name);
        let image = bytes(task_golden(name).get("small/input"));
        let lowered = lower(&spec, (64, 64)).expect("lowers");
        let plan = weights::load(&task_dir(name), &manifest, &lowered.weights).expect("weights");
        let (host, _) = HostSession::new(&spec, (64, 64), plan).expect("a host session");
        let want = host.run(2, &image).expect("host run");
        let mut device = DeviceSession::new(
            &card.runtime,
            (&card.store, &ModelId::new(name)),
            ModelFiles {
                folder: &task_dir(name),
                manifest: &manifest,
                spec: &spec,
            },
            ((64, 64), 2),
        )
        .expect("a device session");
        let got = device.run(2, &image).expect("device run");
        assert_eq!(got.len(), want.len(), "{name}: images");
        for (i, (g, w)) in got.iter().zip(&want).enumerate() {
            assert_same_fp32(&format!("{name} image {i}"), g, w);
        }
        let alone = device.run(1, &image[..image.len() / 2]).expect("one image");
        assert_eq!(alone[0], got[0], "{name}: alone or in a batch");
    }
}
