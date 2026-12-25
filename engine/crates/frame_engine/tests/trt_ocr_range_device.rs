//! The OCR networks' range engines against the `rust` executor, on the card (plan 29 sections 3.5
//! and 4). Every test is `#[ignore]`d: it needs a card, TensorRT, a repository whose OCR models have
//! their FP32 range engines built (`scripts/test/build_test_engines.sh`) and a folder of photos.
//!
//! Under `auto` each network is placed on its one FP32 range engine and run at shapes far from the
//! warm set, each made on its first call; the same planar `uint8` input runs through the `rust`
//! executor at FP32 and the answers are held to the bars of `engine/kernels/precision_bars.toml`:
//!
//! * detector: the binarised probability map (the DB threshold) has an intersection over union of
//!   at least the `ocr_det` bar with the `rust` executor's map, at every shape;
//! * recogniser: the best class of every time step, collapsed as the CTC reading collapses it, is
//!   identical on at least the `ocr_rec` share of the strips, at every width, at a batch of 1 and
//!   of 16, and also when another width runs between two calls of a width;
//! * a shape outside the range, or a detector side that is not a multiple of 32, is refused naming
//!   the shape and the range;
//! * a `(shape, batch)` never seen, of either network, costs its first call less than a runner's
//!   share of the call deadline (`call_timeout_seconds / workers`: a runner's queue of new shapes
//!   still answers in time), and the card memory the new keys take stays inside the contexts the
//!   placement's lease declares for them (`CONTEXT_BYTES` each, the lazy cap and one) plus what
//!   TensorRT's allocator leases as it goes; more recogniser keys than its cap are asked, so the
//!   oldest give their contexts back. The second call, which captures the key's graph, is held to
//!   the count of shape loads (it makes no session again) and its time is printed.
//!
//! ```text
//! CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=2 \
//! OP_TRT_TEST_MODELS=<repository> OP_TRT_TEST_PHOTOS=<folder of jpgs> \
//!   cargo test --release -p frame_engine --features gpu-tests --test trt_ocr_range_device -- \
//!   --ignored --nocapture
//! ```
//!
//! The models default to `paddleocr_det_trt_uint8` and `paddleocr_rec_trt_uint8`;
//! `OP_TRT_TEST_OCR_DET` and `OP_TRT_TEST_OCR_REC` name others.
#![cfg(feature = "gpu-tests")]

mod device_rig;

use std::sync::Arc;
use std::time::{Duration, Instant};

use device_rig::{Placed, Rig, model_name, photos, place, planes, rig};
use frame_engine::models::config::{PrecisionChoice, RowsPrecisions};
use frame_engine::models::device::CudaSessions;
use frame_engine::models::families::{Family, Folder, Sessions};
use frame_engine::models::metrics::ByModel;
use frame_engine::models::rows::RowsRun;
use frame_engine::models::trt::embed::Rows;
use frame_engine::models::trt::range::CONTEXT_BYTES;
use frame_engine::settings::Settings;
use gpu_frame::DeviceRange;
use gpu_nn::net::cuda::DeviceSource;
use gpu_nn::net::fp16::Precision;
use gpu_parity::bars::precision_bars;
use gpu_runtime::{DeviceBackend, LoadContext, ModelId};
use ppocr_rs::decode::{best_classes, unshuffle_map};

/// The probability the DB post-processing binarises the detector's map at.
const DB_THRESHOLD: f32 = 0.3;
/// Photos each shape is checked on: every shape is a first-use load on both executors.
const PHOTOS_PER_SHAPE: usize = 4;
/// Detector shapes of the range: region cuts, the tuned shape, wide and tall photos, the edges.
const DET_SHAPES: [(usize, usize); 8] = [
    (64, 128),
    (96, 192),
    (736, 992),
    (736, 1792),
    (1152, 1568),
    (1856, 1920),
    (640, 1920),
    (1920, 480),
];
/// Recogniser widths of the range: its narrowest, the tuned one, an odd one, a wide one, its widest.
const REC_WIDTHS: [usize; 5] = [16, 320, 437, 1024, 2048];
const REC_BATCHES: [usize; 2] = [1, 16];
/// Two recogniser widths outside the warm set, called in turn.
const TURN_WIDTHS: [usize; 2] = [437, 1024];

/// The network `name` on its range engine, as `auto` places it: FP32, with no guard.
fn on_tensorrt(rig: &Rig, name: &str, kind: Rows) -> Placed {
    let placed = place(rig, Family::Ocr, name, kind, PrecisionChoice::Auto);
    assert_eq!(
        (placed.precision.as_str(), placed.guarded),
        ("fp32", false),
        "{name}: auto serves the FP32 range engine"
    );
    placed
}

/// The network `name` on the `rust` executor at FP32, serving batches up to `max_batch`; every
/// shape is lowered on its first call.
fn on_rust(rig: &Rig, name: &str, max_batch: usize) -> Box<dyn RowsRun> {
    let dir = rig.root.join(name).join("1");
    let sessions = CudaSessions::new(
        Arc::clone(&rig.runtime),
        Precision::Fp32,
        rig.metrics.models.clone(),
    )
    .with_rows_precisions(RowsPrecisions {
        encoder: PrecisionChoice::Auto,
        ocr: PrecisionChoice::Fp32,
    });
    let manifest = ppocr_rs::manifest::Manifest::read(&dir).expect("model.json");
    let id = ModelId::new(&format!("{name}@rust-fp32"));
    let ctx = LoadContext {
        id: &id,
        weights: &rig.weights,
        device: &rig.dev,
    };
    let at = Folder { dir, max_batch };
    sessions
        .ocr(&ctx, &at, &manifest, &[])
        .unwrap_or_else(|e| panic!("{name}: {e}"))
}

/// `data` (planar `uint8`, `batch` images of `hw`) on the card, as one part.
fn uploaded(rig: &Rig, data: &[u8]) -> (impl DeviceRange + use<>, DeviceSource) {
    let buf = rig.pool.upload(data, &rig.stream).expect("on the card");
    let part = DeviceSource::new(buf.device_addr(), buf.len());
    (buf, part)
}

fn mask(map: &[f32]) -> Vec<bool> {
    map.iter().map(|p| *p > DB_THRESHOLD).collect()
}

#[test]
#[ignore = "needs a card, TensorRT and the built engines"]
fn any_detector_shape_in_the_range_runs_on_tensorrt_and_matches_rust() {
    let rig = rig();
    let name = model_name("OP_TRT_TEST_OCR_DET", "paddleocr_det_trt_uint8");
    let mut trt = on_tensorrt(&rig, &name, Rows::Map);
    let mut rust = on_rust(&rig, &name, 1);
    let bar = precision_bars().ocr_det.mask_iou_min;
    let photos = photos();
    for hw in DET_SHAPES {
        let trailing = [3, hw.0 as i64, hw.1 as i64];
        let mut worst = 1.0f64;
        for photo in photos.iter().take(PHOTOS_PER_SHAPE) {
            let data = planes(photo, hw, (0, 1));
            let (_held, part) = uploaded(&rig, &data);
            let engine = trt
                .run
                .rows(&trailing, 1, &[part])
                .unwrap_or_else(|e| panic!("{name} on tensorrt at {hw:?}: {e}"));
            let (_held, part) = uploaded(&rig, &data);
            let cells = rust
                .rows(&trailing, 1, &[part])
                .unwrap_or_else(|e| panic!("{name} on rust at {hw:?}: {e}"));
            let native = unshuffle_map(&cells, hw);
            assert_eq!(engine.len(), hw.0 * hw.1, "one probability per pixel");
            let (a, b) = (mask(&engine), mask(&native));
            let both = a.iter().zip(&b).filter(|(p, q)| **p && **q).count();
            let either = a.iter().zip(&b).filter(|(p, q)| **p || **q).count();
            if either > 0 {
                worst = worst.min(both as f64 / either as f64);
            }
        }
        println!(
            "{name}: {}x{}: lowest mask IoU tensorrt against rust {worst:.4}",
            hw.0, hw.1
        );
        assert!(
            worst >= bar,
            "{name} at {hw:?}: mask IoU {worst} is under the bar {bar}"
        );
    }
}

/// The class indices a CTC reading keeps: repeats collapsed, the blank (class 0) dropped.
fn collapsed(best: &[u32]) -> Vec<u32> {
    let mut out = Vec::new();
    let mut last = u32::MAX;
    for &class in best {
        if class != last && class != 0 && class != u32::MAX {
            out.push(class);
        }
        last = class;
    }
    out
}

/// The best class of every time step of `batch` strips, read as the product reads it (the arg-max
/// taken by the session) or, from a session with no such read, on the host from rows of `padded`
/// values holding `classes` classes.
fn best(
    run: &mut dyn RowsRun,
    (trailing, batch): (&[i64], usize),
    part: &DeviceSource,
    (classes, padded): (usize, usize),
) -> Vec<u32> {
    if let Some((index, _)) = run
        .best_rows(trailing, batch, std::slice::from_ref(part))
        .expect("the best-class read")
    {
        return index;
    }
    let rows = run
        .rows(trailing, batch, std::slice::from_ref(part))
        .expect("the probabilities");
    best_classes(&rows, (classes, padded)).0
}

/// The recogniser on both executors.
struct Readers {
    trt: Placed,
    rust: Box<dyn RowsRun>,
}

impl Readers {
    fn new(rig: &Rig, name: &str) -> Self {
        Self {
            trt: on_tensorrt(rig, name, Rows::Probabilities),
            rust: on_rust(rig, name, 16),
        }
    }

    /// Reads `batch` strips of `width`, horizontal bands of `photo` one after another, on both
    /// executors: how many read identically, of how many.
    fn alike(
        &mut self,
        rig: &Rig,
        photo: &turbojpeg::Image<Vec<u8>>,
        (width, batch): (usize, usize),
    ) -> (usize, usize) {
        let trailing = [3, 48, width as i64];
        let classes = self.trt.channels;
        // the `rust` executor's class head is padded to a multiple of four
        let padded = classes.next_multiple_of(4);
        let data: Vec<u8> = (0..batch)
            .flat_map(|band| planes(photo, (48, width), (band % 16, 16)))
            .collect();
        let (_held, part) = uploaded(rig, &data);
        let engine = best(
            self.trt.run.as_mut(),
            (&trailing, batch),
            &part,
            (classes, classes),
        );
        let (_held, part) = uploaded(rig, &data);
        let native = best(
            self.rust.as_mut(),
            (&trailing, batch),
            &part,
            (classes, padded),
        );
        assert_eq!(engine.len(), native.len(), "width {width} batch {batch}");
        let steps = engine.len() / batch;
        let same = engine
            .chunks(steps)
            .zip(native.chunks(steps))
            .filter(|(a, b)| collapsed(a) == collapsed(b))
            .count();
        (same, batch)
    }
}

/// Holds the strips read identically to the recogniser's bar.
fn hold_to_the_reading_bar(what: &str, (same, total): (usize, usize)) {
    let bar = precision_bars().ocr_rec.text_identical_share_min;
    let share = same as f64 / total as f64;
    println!("{what}: strips read identically {same} of {total} ({share:.4})");
    assert!(share >= bar, "{what}: {share} is under the bar {bar}");
}

#[test]
#[ignore = "needs a card, TensorRT and the built engines"]
fn recogniser_widths_in_the_range_run_on_tensorrt_and_match_rust() {
    let rig = rig();
    let name = model_name("OP_TRT_TEST_OCR_REC", "paddleocr_rec_trt_uint8");
    let mut readers = Readers::new(&rig, &name);
    let photos = photos();
    for width in REC_WIDTHS {
        for batch in REC_BATCHES {
            let (mut same, mut total) = (0, 0);
            for photo in photos.iter().take(PHOTOS_PER_SHAPE) {
                let (alike, of) = readers.alike(&rig, photo, (width, batch));
                same += alike;
                total += of;
            }
            let what = format!("{name}: width {width} batch {batch}");
            hold_to_the_reading_bar(&what, (same, total));
        }
    }
}

/// Both widths' sessions run in the engine's one arena, input and scratch: each width's first pass,
/// the call that captures it and its replays have the other width's call between them.
#[test]
#[ignore = "needs a card, TensorRT and the built engines"]
fn a_width_called_between_another_widths_calls_changes_neither_answer() {
    let rig = rig();
    let name = model_name("OP_TRT_TEST_OCR_REC", "paddleocr_rec_trt_uint8");
    let mut readers = Readers::new(&rig, &name);
    let photos = photos();
    for batch in REC_BATCHES {
        let mut read = TURN_WIDTHS.map(|width| (width, (0, 0)));
        for photo in photos.iter().take(PHOTOS_PER_SHAPE) {
            for (width, (same, total)) in &mut read {
                let (alike, of) = readers.alike(&rig, photo, (*width, batch));
                *same += alike;
                *total += of;
            }
        }
        for (width, counted) in read {
            let what = format!("{name}: width {width} batch {batch}, in turn");
            hold_to_the_reading_bar(&what, counted);
        }
    }
}

#[test]
#[ignore = "needs a card, TensorRT and the built engines"]
fn a_shape_outside_the_range_is_refused_by_name() {
    let rig = rig();
    let refused = |placed: &mut Placed, (h, w): (usize, usize)| {
        let data = vec![0u8; 3 * h * w];
        let (_held, part) = uploaded(&rig, &data);
        placed
            .run
            .rows(&[3, h as i64, w as i64], 1, &[part])
            .expect_err("a shape the range does not serve")
            .to_string()
    };
    let det_name = model_name("OP_TRT_TEST_OCR_DET", "paddleocr_det_trt_uint8");
    let mut det = on_tensorrt(&rig, &det_name, Rows::Map);
    let why = refused(&mut det, (1952, 64));
    assert!(
        why.contains("1952x64") && why.contains("32x32..1920x1920"),
        "{why}"
    );
    let why = refused(&mut det, (100, 200));
    assert!(
        why.contains("100x200") && why.contains("multiple of 32"),
        "{why}"
    );
    let rec_name = model_name("OP_TRT_TEST_OCR_REC", "paddleocr_rec_trt_uint8");
    let mut rec = on_tensorrt(&rig, &rec_name, Rows::Probabilities);
    let why = refused(&mut rec, (48, 2049));
    assert!(
        why.contains("48x2049") && why.contains("48x16..48x2048"),
        "{why}"
    );
    // the session still serves a shape of the range after a refusal
    let data = vec![0u8; 3 * 64 * 128];
    let (_held, part) = uploaded(&rig, &data);
    let map = det
        .run
        .rows(&[3, 64, 128], 1, &[part])
        .unwrap_or_else(|e| panic!("{det_name} at 64x128 after a refusal: {e}"));
    assert_eq!(map.len(), 64 * 128);
}

/// New shapes of each network after the warm one: more keys than the recogniser's lazy cap.
const NEW_SHAPES: usize = 40;
/// The batch of a new width's first calls: a few lines of one photo; then a batch of 1 at the same
/// width, another key of the width.
const NEW_WIDTH_BATCH: usize = 4;

const MIB: f64 = 1024.0 * 1024.0;

/// What the new shapes of one network cost: the slowest first call of a key, the slowest second
/// one, and how far the card's free memory fell below its level after the warm calls, and
/// TensorRT's allocator's share of it.
struct NewShapes {
    slowest: Duration,
    /// Printed, not judged.
    slowest_again: Duration,
    grown: u64,
    allocator: u64,
}

/// Runs `keys` (each `(hw, batch)` called twice: the pass, then the capture) on `placed`, after the
/// warm shape's calls `warm`, printing the calls' times and the card memory the first took. The
/// first call of a key makes its session and the second runs in it, by the engine's own count.
fn new_shapes(
    rig: &Rig,
    name: &str,
    placed: &mut Placed,
    warm: &[((usize, usize), usize)],
    keys: &[((usize, usize), usize)],
) -> NewShapes {
    let classes = placed.channels;
    let free = || rig.dev.mem_info().expect("the card's memory").0;
    let leased = || rig.governor.snapshot().leased_bytes();
    // the id `device_rig::place_at` loads a model under
    let by = ByModel {
        model: format!("{name}@{:?}", PrecisionChoice::Auto),
    };
    let loads = || rig.metrics.models.shape_loads.get_or_create(&by).get();
    let mut call = |(h, w): (usize, usize), batch: usize| {
        let data = vec![128u8; batch * 3 * h * w];
        let (_held, part) = uploaded(rig, &data);
        let trailing = [3, h as i64, w as i64];
        let started = Instant::now();
        if placed.channels == 1 {
            let map = placed.run.rows(&trailing, batch, &[part]).expect("the map");
            assert_eq!(map.len(), batch * h * w, "{name} at {h}x{w}");
        } else {
            let steps = best(
                placed.run.as_mut(),
                (&trailing, batch),
                &part,
                (classes, classes),
            );
            assert_eq!(steps.len() % batch, 0, "{name} at {h}x{w}");
        }
        started.elapsed()
    };
    for &(hw, batch) in warm {
        call(hw, batch);
    }
    let (free_at_start, leased_at_start) = (free(), leased());
    let mut lowest = free_at_start;
    let (mut slowest, mut slowest_again) = (Duration::ZERO, Duration::ZERO);
    for &((h, w), batch) in keys {
        let (before, made) = (free(), loads());
        let first = call((h, w), batch);
        let after = free();
        assert_eq!(loads(), made + 1, "{name}: {h}x{w} batch {batch} is new");
        let again = call((h, w), batch);
        assert_eq!(
            loads(),
            made + 1,
            "{name}: {h}x{w} batch {batch}: the second call captures the session of the first"
        );
        lowest = lowest.min(free());
        slowest = slowest.max(first);
        slowest_again = slowest_again.max(again);
        println!(
            "{name}: {h}x{w} batch {batch}: first call {:.1} ms (+{:.1} MiB), again {:.2} ms",
            first.as_secs_f64() * 1e3,
            before.saturating_sub(after) as f64 / MIB,
            again.as_secs_f64() * 1e3,
        );
    }
    NewShapes {
        slowest,
        slowest_again,
        grown: free_at_start.saturating_sub(lowest),
        allocator: leased().saturating_sub(leased_at_start),
    }
}

/// Holds `cost` to the bars of the module docs: a first call under a runner's share of the call
/// deadline, and the card's growth inside the contexts the lazy cap lets the engine hold with their
/// graphs ([`CONTEXT_BYTES`] each, which the placement leases) plus what TensorRT's allocator leased
/// as it went.
fn hold_to_the_bars(
    name: &str,
    placed: &Placed,
    cost: &NewShapes,
    (keys, max_lazy): (usize, usize),
) {
    let settings = Settings::default();
    let share =
        Duration::from_secs_f64(settings.call_timeout_seconds / f64::from(settings.workers));
    let contexts = (keys.min(max_lazy) + 1) as u64;
    let declared = contexts * CONTEXT_BYTES;
    println!(
        "{name}: the card grew {:.1} MiB at most (TensorRT's allocator leased {:.1} MiB more); {contexts} lazy contexts are declared as {:.1} MiB of the placement's lease of {:.1} MiB; slowest first call {:.1} ms against a share of {:.0} ms; slowest second call {:.1} ms",
        cost.grown as f64 / MIB,
        cost.allocator as f64 / MIB,
        declared as f64 / MIB,
        placed.lease as f64 / MIB,
        cost.slowest.as_secs_f64() * 1e3,
        share.as_secs_f64() * 1e3,
        cost.slowest_again.as_secs_f64() * 1e3,
    );
    assert!(
        cost.slowest < share,
        "{name}: a new key's first call took {:?}, a runner's share of the deadline is {share:?}",
        cost.slowest
    );
    assert!(
        cost.grown <= declared + cost.allocator,
        "{name}: the card grew {} bytes over the new keys; the lease declares {declared} for the lazy contexts and TensorRT's allocator leased {}",
        cost.grown,
        cost.allocator
    );
}

#[test]
#[ignore = "needs a card, TensorRT and the built engines"]
fn new_recogniser_widths_are_cheap_in_time_and_inside_the_lease() {
    let rig = rig();
    let name = model_name("OP_TRT_TEST_OCR_REC", "paddleocr_rec_trt_uint8");
    let mut rec = on_tensorrt(&rig, &name, Rows::Probabilities);
    let warm = rec.shapes[0];
    assert_eq!(warm.0, 48);
    // the warm width at the batches the test uses: no session is made by these
    let warm_calls = [(warm, NEW_WIDTH_BATCH), (warm, 1)];
    // two keys per width: more than the lazy cap, so the least recently used give their contexts back
    let keys: Vec<_> = (0..NEW_SHAPES)
        .map(|i| (48, 333 + 41 * i))
        .inspect(|hw| assert_ne!(*hw, warm))
        .flat_map(|hw| [(hw, NEW_WIDTH_BATCH), (hw, 1)])
        .collect();
    let cost = new_shapes(&rig, &name, &mut rec, &warm_calls, &keys);
    hold_to_the_bars(
        &name,
        &rec,
        &cost,
        (keys.len(), ppocr_rs::buckets::MAX_LAZY),
    );
}

#[test]
#[ignore = "needs a card, TensorRT and the built engines"]
fn new_detector_shapes_are_cheap_in_time_and_inside_the_lease() {
    let rig = rig();
    let name = model_name("OP_TRT_TEST_OCR_DET", "paddleocr_det_trt_uint8");
    let mut det = on_tensorrt(&rig, &name, Rows::Map);
    let warm = det.shapes[0];
    let keys: Vec<_> = (0..NEW_SHAPES)
        .map(|i| ((64 + 32 * (i % 10), 128 + 64 * (i / 10)), 1))
        .inspect(|(hw, _)| assert_ne!(*hw, warm))
        .collect();
    let cost = new_shapes(&rig, &name, &mut det, &[(warm, 1)], &keys);
    hold_to_the_bars(
        &name,
        &det,
        &cost,
        (keys.len(), ppocr_rs::buckets::MAX_LAZY_DET),
    );
}
