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

use common::{assert_close, bytes, task_dir, task_golden, task_model, widened};
use device_support::{Card, card};
use gpu_nn::net::cuda::{Model, PrecisionSessions};
use gpu_nn::net::fp16::{Fp16Program, Precision};
use gpu_nn::net::host::run_walked;
use gpu_nn::net::tune::{Tiles, TuneTable};
use gpu_nn::net::{BufferId, Step};
use gpu_nn::reference::segpose::mask_value;
use gpu_runtime::ModelId;
use yolors::arch::{Lowered, lower};
use yolors::exec::{DeviceSession, HostSession, ModelFiles};
use yolors::{Answer, Detection, SegmentedDetection, weights};

/// One FP16 step of a score or a probability.
const STEP: f32 = 1.0 / 1024.0;
/// One FP16 step of a box coordinate of the 64 pixel input.
const PIXELS: f32 = 64.0 * STEP;
/// One FP16 step of a raw keypoint offset below 8 cells (1/256) at stride 32, doubled by YOLO11's decode.
const KEYPOINT: f32 = 2.0 * 32.0 / 256.0;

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

/// The most pixels of a row's 4096 that may differ between the card's mask and the host's: twice the most measured
/// on a card (15, `tiny_seg11`, the same in three runs), so a band of logits near zero cannot hide a fault.
const MOST_DIFFERING: usize = 30;

/// The most `n` FP32 operations in a row move a sum, as a share of the sum of its terms' magnitudes
/// (Higham, *Accuracy and Stability of Numerical Algorithms*, 3.1).
fn gamma(n: usize) -> f64 {
    let lost = n as f64 * f64::from(f32::EPSILON) / 2.0;
    lost / (1.0 - lost)
}

/// The buffers the mask check reads of a segmentation program: the logits `[batch][k][texels]` of both sides and
/// the card's prototypes `[batch][texels][nm]`.
struct MaskRun {
    host_logits: Vec<f32>,
    card_logits: Vec<f32>,
    card_protos: Vec<f32>,
    k: usize,
    nm: usize,
    proto_hw: (usize, usize),
    mask_hw: (usize, usize),
}

/// The [`MaskRun`] of a segmentation program (`None` for one with no mask step), its card prototypes held to one
/// FP16 step of the host's at each value's own size, as [`assert_same_cells`] holds the coefficients.
fn mask_run(
    card: &Card,
    name: &str,
    files: ModelFiles<'_>,
    lowered: &Lowered,
    (batch, image): (usize, &[u8]),
) -> Option<MaskRun> {
    let program = &lowered.program;
    let m = program.steps.iter().find_map(|s| match s {
        Step::Masks(m) => Some(*m),
        _ => None,
    })?;
    let load = || weights::load(files.folder, files.manifest, &lowered.weights).expect("weights");
    let fp = Fp16Program::new(program).expect("an FP16 form");
    let mut walked = run_walked(
        (&fp.program, &fp.casts, &fp.fp16_steps[..]),
        &load(),
        (batch, image),
        &[m.protos.buf, m.logits],
    )
    .expect("the host's buffers");
    let (host_logits, host_protos) = (
        walked.pop().expect("logits"),
        walked.pop().expect("prototypes"),
    );
    // the card's own buffer: the same program answering it in place of its rows
    let read = |buffer: BufferId| {
        let mut changed = program.clone();
        changed.output = buffer;
        PrecisionSessions::load(
            &card.runtime,
            (
                &card.store,
                &ModelId::new(&format!("{name}_buffer{}", buffer.0)),
            ),
            Model {
                program: &changed,
                labels: lowered.weights.iter().map(|w| w.name.as_str()).collect(),
                weights: load(),
            },
            (batch, true, &Tiles(&TuneTable::new())),
        )
        .expect("a session that answers a buffer")
        .run_at(Precision::Fp16, batch, image)
        .expect("the card's buffer")
        .rows
    };
    let card_protos = read(m.protos.buf);
    assert_eq!(
        card_protos.len(),
        batch * m.proto_hw.0 * m.proto_hw.1 * m.nm,
        "{name}: dense prototypes"
    );
    assert_eq!(card_protos.len(), host_protos.len(), "{name}: prototypes");
    for (at, (c, h)) in card_protos.iter().zip(&host_protos).enumerate() {
        assert!(
            (c - h).abs() <= STEP * h.abs().max(1.0),
            "{name} prototype {at}: {c} against {h}"
        );
    }
    Some(MaskRun {
        host_logits,
        card_logits: read(m.logits),
        card_protos,
        k: m.k,
        nm: m.nm,
        proto_hw: m.proto_hw,
        mask_hw: m.out_hw,
    })
}

/// Whether pixel `(y, x)` lies in the box of `d`, as the mask kernel reads it.
fn in_box(d: &Detection, (y, x): (usize, usize)) -> bool {
    let [x1, y1, x2, y2] = d.bbox;
    let (x, y) = (x as f32, y as f32);
    x >= x1 && x < x2 && y >= y1 && y < y2
}

/// The mask of one row, the card's `got` (rank `card_rank`) against the host's `want` (rank `host_rank`) in image
/// `image`. Three things hold, FP32 rounding aside: the card's logits are its own coefficients times its own
/// prototypes; each card pixel is the threshold of those logits, interpolated, in the card's box; and each pixel
/// that differs from the host's lies in both boxes. A differing pixel therefore has a host value no farther from
/// zero than the two sides' values are from each other, which one FP16 step per operand bounds ([`mask_run`]).
/// At most [`MOST_DIFFERING`] pixels differ.
fn assert_same_mask(
    what: &str,
    (got, want): (&SegmentedDetection, &SegmentedDetection),
    run: &MaskRun,
    (image, card_rank, host_rank): (usize, usize, usize),
) {
    let texels = run.proto_hw.0 * run.proto_hw.1;
    let of =
        |logits: &[f32], rank: usize| logits[(image * run.k + rank) * texels..][..texels].to_vec();
    let (card, host) = (
        of(&run.card_logits, card_rank),
        of(&run.host_logits, host_rank),
    );
    for (t, logit) in card.iter().enumerate() {
        let protos = &run.card_protos[(image * texels + t) * run.nm..][..run.nm];
        let terms: Vec<f64> = protos
            .iter()
            .zip(&got.coefficients)
            .map(|(&p, &c)| f64::from(p) * f64::from(c))
            .collect();
        let (sum, size): (f64, f64) = (terms.iter().sum(), terms.iter().map(|v| v.abs()).sum());
        assert!(
            (f64::from(*logit) - sum).abs() <= gamma(run.nm) * size,
            "{what} texel {t}: the card's logit {logit} is not its own {sum}"
        );
    }
    let sizes: Vec<f32> = card.iter().map(|v| v.abs()).collect();
    assert_eq!(got.mask.len(), want.mask.len(), "{what}");
    let mut differing = 0;
    for p in 0..want.mask.len() {
        let pixel = (p / run.mask_hw.1, p % run.mask_hw.1);
        let value = mask_value(&card, run.proto_hw, run.mask_hw, pixel);
        // three interpolations of two products and a sum each
        let rounding = gamma(8) * f64::from(mask_value(&sizes, run.proto_hw, run.mask_hw, pixel));
        let set = got.mask[p] == 1;
        assert!(
            set == (in_box(&got.detection, pixel) && value > 0.0)
                || (in_box(&got.detection, pixel) && f64::from(value.abs()) <= rounding),
            "{what} pixel {pixel:?}: the card set {set} where its own logit is {value}"
        );
        let on_host = mask_value(&host, run.proto_hw, run.mask_hw, pixel);
        if got.mask[p] != want.mask[p] {
            differing += 1;
            assert!(
                in_box(&got.detection, pixel) && in_box(&want.detection, pixel),
                "{what} pixel {pixel:?}: the masks differ where one box alone holds it"
            );
        }
        // the host's logits are this row's: they give the host's own mask
        assert_eq!(
            want.mask[p] == 1,
            in_box(&want.detection, pixel) && on_host > 0.0,
            "{what} pixel {pixel:?}: the host's mask"
        );
    }
    assert!(
        differing <= MOST_DIFFERING,
        "{what}: {differing} mask pixels differ"
    );
}

/// [`assert_same_cells`], then for segmentations each matched pair of masks ([`assert_same_mask`]).
fn assert_same_answer(what: &str, got: &Answer, want: &Answer, masks: Option<(&MaskRun, usize)>) {
    let matched = assert_same_cells(what, got, want);
    let (Answer::Segmented(got), Answer::Segmented(want)) = (got, want) else {
        return;
    };
    let (run, image) = masks.expect("a segmentation has its mask buffers");
    for (host_rank, (card_rank, w)) in matched.into_iter().zip(&want.rows).enumerate() {
        assert_same_mask(
            what,
            (&got.rows[card_rank], w),
            run,
            (image, card_rank, host_rank),
        );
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
    let masks = mask_run(card, name, files, &lowered, (batch, &image));
    for (i, (g, w)) in got.answers.iter().zip(&want.answers).enumerate() {
        let masks = masks.as_ref().map(|m| (m, i));
        assert_same_answer(&format!("{name} image {i}"), g, w, masks);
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
