//! Each model the frame engine serves, run by the native kernels and by its TensorRT engine on one
//! card, same weights, same precision, same input: the time of a batch on each and how far the
//! answers differ. Every test is `#[ignore]`d: it needs a card, TensorRT, a repository whose
//! models have their engines built (the installer's step) and a folder of photos.
//!
//! Both executors are loaded through the engine's own model path ([`ExecutorSessions`] for the
//! TensorRT engine with its tails, [`CudaSessions`] for the native session), and called as the
//! pipeline calls them (`detect`, `best_rows` or `rows`, whichever the family's
//! forward pass reads), with the input batch already in device memory. A time is the median of the
//! wall clock around one call that returns its answer to the host, so it holds the model, the tail
//! and the read-back the pipeline pays; the answers of `ROW` lines are `model|executor|precision|
//! batch|median ms per batch|ms per image|fastest ms|samples`. A `CMP` line is the native answer
//! against the TensorRT answer of the same precision on the same photos.
//!
//! ```text
//! CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 \
//! OP_TRT_TEST_MODELS=<repository> OP_TRT_TEST_PHOTOS=<folder of jpgs> OP_TRT_LIB_DIR=<libnvinfer dir> \
//!   cargo test --release -p frame_engine --features gpu-tests --test permodel_timing_device -- \
//!   --ignored --nocapture --test-threads=1 <test name>
//! ```
//!
//! `OP_PERMODEL_BUDGET_MS` bounds the time spent on the samples of one row (default 20000).
//! `OP_PERMODEL_BATCHES` (for example `1,2,4,8,16`) replaces every table's own batch sizes; a size
//! above the model's `max_batch_size` is left out with a `NOTE` line. `OP_PERMODEL_EXECUTORS` is
//! `both` (the default of a test) or `rust`, the native kernels alone; the engines are still read
//! for their shapes. A `*_native_only` test has no TensorRT leg whatever is named.
#![cfg(feature = "gpu-tests")]

mod device_rig;
mod permodel_choices;

use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use device_rig::{Rig, on_tensorrt, photos, place_at, planes, rig, tensorrt_settings};
use frame_engine::models::config::{MatmulChoice, PrecisionChoice, RowsPrecisions};
use frame_engine::models::device::CudaSessions;
use frame_engine::models::executor::ExecutorSessions;
use frame_engine::models::families::{Family, Folder, Sessions};
use frame_engine::models::rows::RowsRun;
use frame_engine::models::trt::TrtSide;
use frame_engine::models::trt::embed::Rows;
use frame_engine::models::trt::engine_dir::RECIPE_VERSION;
use frame_engine::models::trt::engine_json::SCHEMA_VERSION;
use frame_engine::models::trt::needed::needed_for;
use frame_engine::models::yolo::DetectRun;
use gpu_frame::DeviceRange;
use gpu_nn::net::cuda::DeviceSource;
use gpu_nn::net::fp16::Precision;
use gpu_runtime::{CudaDevice, Fault, LoadContext, ModelId};
use permodel_choices::{Executors, batches, executors, fitting};
use yolors::Answer;

/// The score a detection counts at in a comparison of two detectors' answers.
const DETECTION_FLOOR: f32 = 0.25;
/// The probability the OCR detector's map is binarised at.
const DB_THRESHOLD: f32 = 0.3;
/// Images of a comparison: the answers of this many photos are held side by side.
const COMPARE_IMAGES: usize = 8;

/// How the pipeline reads a model's answer, so the timing includes the same read-back.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Call {
    /// `DetectRun::detect`: the model, its decode and its suppression.
    Detect,
    /// `RowsRun::rows`: every output value to the host.
    Rows,
    /// `RowsRun::best_rows`: the best class of every row, taken on the card (the OCR recogniser).
    Best,
}

/// A model to put on both executors.
struct Model {
    name: &'static str,
    family: Family,
    /// The rows of a one-network family; `None` for a detector.
    kind: Option<Rows>,
    call: Call,
    /// How a photo is cut into this model's input.
    cut: Cut,
}

#[derive(Clone, Copy)]
enum Cut {
    /// The whole photo scaled to the shape.
    Whole,
    /// A horizontal strip of the photo, eight to a photo (text line strips for the recogniser).
    Strip,
}

/// One precision of both executors of a model: the native session's settings.
#[derive(Clone, Copy)]
struct Setting {
    label: &'static str,
    precision: Precision,
    /// The PE encoder's linear layers (the other families have no TF32 path).
    pe: MatmulChoice,
}

const FP16: Setting = Setting {
    label: "fp16",
    precision: Precision::Fp16,
    pe: MatmulChoice::Auto,
};
/// FP32 with the matmul choice `auto`: TF32 tensor cores on this card, as the TensorRT FP32
/// engines are built (`engine.json` records `tf32: true`).
const FP32: Setting = Setting {
    label: "fp32",
    precision: Precision::Fp32,
    pe: MatmulChoice::Auto,
};
/// The PE encoder's exact FP32 multiplies (no TF32): a row of the native executor only.
const FP32_EXACT: Setting = Setting {
    label: "fp32-exact",
    precision: Precision::Fp32,
    pe: MatmulChoice::Fp32,
};

fn choice(setting: Setting) -> PrecisionChoice {
    match setting.precision {
        Precision::Fp16 => PrecisionChoice::Fp16,
        Precision::Fp32 => PrecisionChoice::Fp32,
    }
}

/// The native executor's sessions at `setting`.
fn native_sessions(rig: &Rig, setting: Setting) -> Arc<CudaSessions> {
    let rows = RowsPrecisions {
        encoder: choice(setting),
        ocr: choice(setting),
    };
    Arc::new(
        CudaSessions::new(
            Arc::clone(&rig.runtime),
            setting.precision,
            rig.metrics.models.clone(),
        )
        .with_faces_precision(choice(setting))
        .with_rows_precisions(rows)
        .with_pe_precision(setting.pe),
    )
}

/// What runs a model: a detector or a one-output network.
enum Runner {
    Detect(Box<dyn DetectRun>),
    Rows(Box<dyn RowsRun>),
}

/// Where a model lives and what its engines were built for.
struct Home {
    at: Folder,
    text: String,
    /// The input shapes of the engine of `precision`'s record.
    shapes: Vec<(usize, usize)>,
}

/// The input shapes of `dir`'s current engine of `precision` built for the card named `card` (the
/// shape each profile is tuned for: the one shape of a fixed profile, the `shape_opt` of a range): a
/// repository holds one engine per card it was built on, each with the same shapes. Engines of an
/// older recipe stay in the folder beside the current one (the builder keeps what it did not
/// rebuild) and the product never serves them, so they are skipped here too; so are records of an
/// older record schema (the product reads them as stale), and the failure names them.
fn engine_shapes(dir: &Path, precision: &str, card: &str) -> Vec<(usize, usize)> {
    let mut found = Vec::new();
    let mut stale = Vec::new();
    for entry in std::fs::read_dir(dir.join("trt"))
        .expect("the engines' folder")
        .flatten()
    {
        let Ok(text) = std::fs::read_to_string(entry.path().join("engine.json")) else {
            continue;
        };
        let record: serde_json::Value = serde_json::from_str(&text).expect("engine.json");
        if record["build"]["precision"] != precision
            || record["card"]["name"] != card
            || record["build"]["recipe"] != RECIPE_VERSION
        {
            continue;
        }
        if record["schema_version"] != SCHEMA_VERSION {
            stale.push(format!(
                "{} (schema_version {})",
                entry.path().join("engine.json").display(),
                record["schema_version"]
            ));
            continue;
        }
        for profile in record["profiles"].as_array().expect("profiles") {
            let shape = &profile["shape_opt"];
            found.push((
                usize::try_from(shape[0].as_u64().expect("a height")).expect("a height"),
                usize::try_from(shape[1].as_u64().expect("a width")).expect("a width"),
            ));
        }
    }
    assert!(
        !found.is_empty(),
        "{}: no current {precision} engine for the {card}; records of an older schema (expected {SCHEMA_VERSION}, rebuild them with scripts/test/build_test_engines.sh): {stale:?}",
        dir.display()
    );
    found
}

/// `name`'s folder and the shapes of its FP32 engine, or `native_shapes` when the model has no
/// engine at them (a row of the native executor only).
fn home(rig: &Rig, name: &str, native_shapes: Option<Vec<(usize, usize)>>) -> Home {
    let wanted =
        needed_for(&rig.root, name, &tensorrt_settings()).unwrap_or_else(|e| panic!("{name}: {e}"));
    let first = wanted
        .first()
        .unwrap_or_else(|| panic!("{name}: no engines are needed"));
    Home {
        at: Folder {
            dir: first.dir.clone(),
            max_batch: first.max_batch,
        },
        text: std::fs::read_to_string(first.dir.join("model.json")).expect("model.json"),
        shapes: native_shapes.unwrap_or_else(|| {
            let host =
                TrtSide::<CudaDevice>::host(&rig.trt).unwrap_or_else(|e| panic!("{name}: {e}"));
            engine_shapes(&first.dir, "fp32", &host.card_name)
        }),
    }
}

/// The OCR networks' native shapes: the engine's detector shapes and recogniser widths.
fn ocr_shapes(shapes: &[(usize, usize)]) -> Vec<ppocr_rs::buckets::Shape> {
    shapes
        .iter()
        .map(|&(h, w)| {
            if h == 48 {
                ppocr_rs::buckets::Shape::rec(w).expect("a width")
            } else {
                ppocr_rs::buckets::Shape::det(h, w).expect("a detector shape")
            }
        })
        .collect()
}

fn ctx_of<'a>(rig: &'a Rig, id: &'a ModelId) -> LoadContext<'a, CudaDevice> {
    LoadContext {
        id,
        weights: &rig.weights,
        device: &rig.dev,
    }
}

/// The native executor's session of `model` at `setting`.
fn load_native(rig: &Rig, model: &Model, home: &Home, setting: Setting) -> Runner {
    let sessions = native_sessions(rig, setting);
    let id = ModelId::new(&format!("{}@rust-{}", model.name, setting.label));
    let ctx = ctx_of(rig, &id);
    let (at, text) = (&home.at, &home.text);
    let refused = |e: &dyn std::fmt::Display| -> ! {
        panic!("{}: native {}: {e}", model.name, setting.label)
    };
    match (model.family, model.kind) {
        (Family::Yolo, _) => {
            let manifest = yolors::manifest::Manifest::parse(text).unwrap_or_else(|e| refused(&e));
            let run = sessions
                .yolo(&ctx, at, &manifest, &home.shapes)
                .unwrap_or_else(|e| refused(&e));
            Runner::Detect(run)
        }
        (Family::Faces, _) => {
            let manifest =
                faces_rs::manifest::Manifest::parse(text).unwrap_or_else(|e| refused(&e));
            Runner::Rows(
                sessions
                    .faces(&ctx, at, &manifest, &home.shapes)
                    .unwrap_or_else(|e| refused(&e)),
            )
        }
        (Family::Pe, _) => {
            let manifest = vit_rs::manifest::Manifest::parse(text).unwrap_or_else(|e| refused(&e));
            Runner::Rows(
                sessions
                    .pe(&ctx, at, &manifest)
                    .unwrap_or_else(|e| refused(&e)),
            )
        }
        (Family::Plate, _) => {
            let manifest = vit_rs::manifest::Manifest::parse(text).unwrap_or_else(|e| refused(&e));
            Runner::Rows(
                sessions
                    .plate(&ctx, at, &manifest)
                    .unwrap_or_else(|e| refused(&e)),
            )
        }
        (Family::Ocr, _) => {
            let manifest =
                ppocr_rs::manifest::Manifest::parse(text).unwrap_or_else(|e| refused(&e));
            Runner::Rows(
                sessions
                    .ocr(&ctx, at, &manifest, &ocr_shapes(&home.shapes))
                    .unwrap_or_else(|e| refused(&e)),
            )
        }
        (Family::Clip, _) => refused(&"MobileCLIP is not in the repository"),
        (Family::Reid, _) => refused(&"a reid model has no rust executor"),
    }
}

/// The TensorRT executor's session of `model` at `setting`, with the engine's tails.
fn load_trt(rig: &Rig, model: &Model, home: &Home, setting: Setting) -> Runner {
    let id_text = format!("{}@trt-{}", model.name, setting.label);
    let id = ModelId::new(&id_text);
    let ctx = ctx_of(rig, &id);
    let rows = RowsPrecisions {
        encoder: choice(setting),
        ocr: choice(setting),
    };
    let executor = ExecutorSessions::new(
        native_sessions(rig, setting) as Arc<dyn Sessions<CudaDevice>>,
        Arc::new(Arc::clone(&rig.trt)),
        on_tensorrt(),
        rig.metrics.models.clone(),
    )
    .with_rows_precisions(rows);
    let (at, text, name) = (&home.at, &home.text, model.name);
    let refused =
        |e: &dyn std::fmt::Display| -> ! { panic!("{name}: tensorrt {}: {e}", setting.label) };
    match (model.family, model.kind) {
        (Family::Yolo, _) => {
            let manifest = yolors::manifest::Manifest::parse(text).unwrap_or_else(|e| refused(&e));
            let spec = yolors::arch::Spec::from_manifest(&manifest).unwrap_or_else(|e| refused(&e));
            let placement = executor
                .place_yolo(name, at, &spec, &home.shapes, &rig.governor)
                .unwrap_or_else(|e| refused(&e));
            assert!(
                placement.trt.is_some(),
                "{name}: not on TensorRT: {}",
                placement.resolution
            );
            Runner::Detect(
                executor
                    .yolo_on(&ctx, at, &manifest, &home.shapes, &placement)
                    .unwrap_or_else(|e| refused(&e)),
            )
        }
        (Family::Faces, _) => {
            let manifest =
                faces_rs::manifest::Manifest::parse(text).unwrap_or_else(|e| refused(&e));
            let placement = executor
                .place_faces(name, at, &manifest, &home.shapes, &rig.governor)
                .unwrap_or_else(|e| refused(&e));
            assert!(
                placement.trt.is_some(),
                "{name}: not on TensorRT: {}",
                placement.resolution
            );
            Runner::Rows(
                executor
                    .faces_on(&ctx, at, &manifest, &home.shapes, &placement)
                    .unwrap_or_else(|e| refused(&e)),
            )
        }
        (family, Some(kind)) => {
            let shapes = (family == Family::Ocr).then_some(home.shapes.as_slice());
            let placed = place_at(rig, family, name, kind, choice(setting), shapes);
            Runner::Rows(placed.run)
        }
        _ => refused(&"a one-network family without rows"),
    }
}

/// One batch of `count` photos cut to `hw`, planar `uint8`, uploaded.
fn batch(rig: &Rig, model: &Model, hw: (usize, usize), count: usize) -> device_rig::Batch {
    let pictures = photos();
    let mut bytes = Vec::with_capacity(count * 3 * hw.0 * hw.1);
    for i in 0..count {
        let photo = &pictures[i % pictures.len()];
        let band = match model.cut {
            Cut::Whole => (0, 1),
            Cut::Strip => (i % 8, 8),
        };
        bytes.extend(planes(photo, hw, band));
    }
    let buf = rig.pool.upload(&bytes, &rig.stream).expect("on the card");
    device_rig::Batch { buf, count }
}

impl Runner {
    /// The answer of `count` images read as the pipeline reads it, dropped.
    fn call(
        &mut self,
        call: Call,
        hw: (usize, usize),
        on: &device_rig::Batch,
    ) -> Result<(), Fault> {
        let part = [DeviceSource::new(on.buf.device_addr(), on.buf.len())];
        let trailing = [3, hw.0 as i64, hw.1 as i64];
        match (self, call) {
            (Self::Detect(run), _) => run.detect(hw, on.count, &part, None).map(drop),
            (Self::Rows(run), Call::Best) => match run.best_rows(&trailing, on.count, &part)? {
                Some(_) => Ok(()),
                None => run.rows(&trailing, on.count, &part).map(drop),
            },
            (Self::Rows(run), _) => run.rows(&trailing, on.count, &part).map(drop),
        }
    }

    /// The best class of every step of every image, taken on the card as the pipeline takes it.
    fn best(&mut self, hw: (usize, usize), on: &device_rig::Batch) -> Vec<u32> {
        let part = [DeviceSource::new(on.buf.device_addr(), on.buf.len())];
        let trailing = [3, hw.0 as i64, hw.1 as i64];
        match self {
            Self::Rows(run) => {
                run.best_rows(&trailing, on.count, &part)
                    .expect("a best read")
                    .expect("a session with a best read")
                    .0
            }
            Self::Detect(_) => panic!("a detector has no best read"),
        }
    }

    /// Every output value of the batch, or the detections of each image as rows of six.
    fn answer(&mut self, hw: (usize, usize), on: &device_rig::Batch) -> Vec<Vec<f32>> {
        let part = [DeviceSource::new(on.buf.device_addr(), on.buf.len())];
        let trailing = [3, hw.0 as i64, hw.1 as i64];
        match self {
            Self::Detect(run) => run
                .detect(hw, on.count, &part, None)
                .expect("detections")
                .into_iter()
                .map(|answer| match answer {
                    Answer::Detections(d) => d
                        .rows
                        .iter()
                        .flat_map(|r| {
                            [
                                r.bbox[0],
                                r.bbox[1],
                                r.bbox[2],
                                r.bbox[3],
                                r.score,
                                r.class as f32,
                            ]
                        })
                        .collect(),
                    _ => panic!("not a detector's answer"),
                })
                .collect(),
            Self::Rows(run) => {
                let all = run.rows(&trailing, on.count, &part).expect("rows");
                all.chunks(all.len() / on.count)
                    .map(<[f32]>::to_vec)
                    .collect()
            }
        }
    }
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    let n = v.len();
    if n % 2 == 1 {
        v[n / 2]
    } else {
        (v[n / 2 - 1] + v[n / 2]) / 2.0
    }
}

/// Times `model` on one executor at one batch: three warm-up calls, then as many samples as the
/// budget allows (at least five, at most 31), and prints a `ROW` line.
fn time_row(
    rig: &Rig,
    (model, hw): (&Model, (usize, usize)),
    (runner, executor, setting): (&mut Runner, &str, Setting),
    count: usize,
) {
    let on = batch(rig, model, hw, count);
    for _ in 0..3 {
        runner.call(model.call, hw, &on).expect("a warm-up call");
    }
    let budget_ms: f64 = gpu_parity::inputs::optional("OP_PERMODEL_BUDGET_MS")
        .and_then(|v| v.parse().ok())
        .unwrap_or(20_000.0);
    let mut samples = Vec::new();
    let started = Instant::now();
    while samples.len() < 5
        || (samples.len() < 31 && started.elapsed().as_secs_f64() * 1e3 < budget_ms)
    {
        let t = Instant::now();
        runner.call(model.call, hw, &on).expect("a timed call");
        samples.push(t.elapsed().as_secs_f64() * 1e3);
    }
    let fastest = samples.iter().copied().fold(f64::INFINITY, f64::min);
    let mid = median(samples.clone());
    println!(
        "ROW|{}|{}|{}|{}|{:.3}|{:.3}|{:.3}|{}",
        model.name,
        executor,
        setting.label,
        count,
        mid,
        mid / count as f64,
        fastest,
        samples.len()
    );
}

fn cosine(a: &[f32], b: &[f32]) -> f64 {
    let dot: f64 = a
        .iter()
        .zip(b)
        .map(|(x, y)| f64::from(*x) * f64::from(*y))
        .sum();
    let norm = |v: &[f32]| v.iter().map(|x| f64::from(*x).powi(2)).sum::<f64>().sqrt();
    dot / (norm(a) * norm(b))
}

/// The best class of every row of an answer of rows of `classes` values.
fn best_of(rows: &[f32], classes: usize) -> Vec<usize> {
    rows.chunks(classes)
        .map(|row| {
            row.iter()
                .enumerate()
                .fold(
                    (0, f32::NEG_INFINITY),
                    |b, (i, v)| if *v > b.1 { (i, *v) } else { b },
                )
                .0
        })
        .collect()
}

/// The intersection over union of two boxes `[x1, y1, x2, y2]`.
fn iou(a: &[f32], b: &[f32]) -> f32 {
    let w = (a[2].min(b[2]) - a[0].max(b[0])).max(0.0);
    let h = (a[3].min(b[3]) - a[1].max(b[1])).max(0.0);
    let inter = w * h;
    let union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter;
    if union > 0.0 { inter / union } else { 0.0 }
}

/// The box of `others` of the same class with the best `IoU` with `row` (a row of six), and the gap of
/// the two scores; `None` when no box of that class is there.
fn best_match(row: &[f32], others: &[Vec<f32>]) -> Option<(f32, f32)> {
    others
        .iter()
        .filter(|o| o[5].to_bits() == row[5].to_bits())
        .map(|o| (iou(&row[..4], &o[..4]), (row[4] - o[4]).abs()))
        .max_by(|a, b| a.0.total_cmp(&b.0))
}

/// A `CMP` line for the recogniser: the readings (best class of every step, repeats and blanks
/// dropped) of the two executors on the same strips.
fn compare_readings(
    model: &Model,
    (native, trt): (&mut Runner, &mut Runner),
    (hw, on): ((usize, usize), &device_rig::Batch),
    setting: Setting,
) {
    let (a, b) = (native.best(hw, on), trt.best(hw, on));
    assert_eq!(
        a.len(),
        b.len(),
        "{}: readings of different sizes",
        model.name
    );
    let steps = a.len() / on.count;
    let read = |all: &[u32], i: usize| -> Vec<u32> {
        let mut out = Vec::new();
        let mut last = u32::MAX;
        for &class in &all[i * steps..(i + 1) * steps] {
            if class != last && class != 0 && class != u32::MAX {
                out.push(class);
            }
            last = class;
        }
        out
    };
    let same = (0..on.count)
        .filter(|&i| read(&a, i) == read(&b, i))
        .count();
    let steps_equal = a.iter().zip(&b).filter(|(x, y)| x == y).count();
    println!(
        "CMP|{}|{}|strips read identically {same}/{}|steps with the same best class {steps_equal}/{}",
        model.name,
        setting.label,
        on.count,
        a.len()
    );
}

/// A `CMP` line: the native answers against the TensorRT answers of the same photos.
fn compare(
    model: &Model,
    (native, trt): (&mut Runner, &mut Runner),
    (hw, on): ((usize, usize), &device_rig::Batch),
    setting: Setting,
    classes: usize,
) {
    if model.call == Call::Best {
        return compare_readings(model, (native, trt), (hw, on), setting);
    }
    let (mut a, b) = (native.answer(hw, on), trt.answer(hw, on));
    if model.kind == Some(Rows::Map) {
        a = a
            .iter()
            .map(|map| ppocr_rs::decode::unshuffle_map(map, hw))
            .collect();
    }
    let (mut cos_min, mut cos_sum, mut max_abs) = (1.0f64, 0.0f64, 0.0f32);
    let (mut agree_rows, mut total_rows) = (0usize, 0usize);
    let (mut both, mut either) = (0usize, 0usize);
    let mut detections = (0usize, 0usize);
    let mut matched: Vec<f32> = Vec::new();
    let mut score_gap = 0.0f32;
    for (x, y) in a.iter().zip(&b) {
        if model.family == Family::Yolo {
            let keep = |v: &[f32]| {
                v.chunks(6)
                    .filter(|r| r[4] >= DETECTION_FLOOR)
                    .map(<[f32]>::to_vec)
                    .collect::<Vec<_>>()
            };
            let (p, q) = (keep(x), keep(y));
            detections.0 += p.len();
            detections.1 += q.len();
            for r in &p {
                match best_match(r, &q) {
                    Some((iou, gap)) => {
                        matched.push(iou);
                        score_gap = score_gap.max(gap);
                    }
                    None => matched.push(0.0),
                }
            }
            continue;
        }
        assert_eq!(
            x.len(),
            y.len(),
            "{}: answers of different sizes",
            model.name
        );
        cos_min = cos_min.min(cosine(x, y));
        cos_sum += cosine(x, y);
        max_abs = max_abs.max(
            x.iter()
                .zip(y)
                .map(|(p, q)| (p - q).abs())
                .fold(0.0, f32::max),
        );
        if classes > 1 {
            let (p, q) = (best_of(x, classes), best_of(y, classes));
            agree_rows += p.iter().zip(&q).filter(|(i, j)| i == j).count();
            total_rows += p.len();
        }
        if model.kind == Some(Rows::Map) {
            for (p, q) in x.iter().zip(y) {
                let (m, n) = (*p > DB_THRESHOLD, *q > DB_THRESHOLD);
                both += usize::from(m && n);
                either += usize::from(m || n);
            }
        }
    }
    let images = a.len() as f64;
    if model.family == Family::Yolo {
        println!(
            "CMP|{}|{}|images {}|detections>={DETECTION_FLOOR}: native {} trt {}|box IoU with the same-class TensorRT box: min {:.4} mean {:.4}|max score gap {:.5}",
            model.name,
            setting.label,
            a.len(),
            detections.0,
            detections.1,
            matched.iter().copied().fold(1.0, f32::min),
            matched.iter().sum::<f32>() / matched.len().max(1) as f32,
            score_gap
        );
        return;
    }
    let mut extra: Vec<String> = Vec::new();
    if total_rows > 0 {
        extra.push(format!("best class agrees {agree_rows}/{total_rows}"));
    }
    if either > 0 {
        extra.push(format!("mask IoU {:.4}", both as f64 / either as f64));
    }
    let extra: String = extra.iter().map(|part| format!("|{part}")).collect();
    println!(
        "CMP|{}|{}|images {}|cosine min {:.6} mean {:.6}|max abs diff {:.5}{extra}",
        model.name,
        setting.label,
        a.len(),
        cos_min,
        cos_sum / images,
        max_abs
    );
}

/// What a table row set covers.
struct Plan<'a> {
    hw: (usize, usize),
    batches: &'a [usize],
    settings: &'a [Setting],
    /// The width of one row of a classifier's answer (`1` for rows that are not classes).
    classes: usize,
}

/// The whole table of one model: both executors at each precision, each batch, and the comparison;
/// with `OP_PERMODEL_EXECUTORS=rust` the native executor's rows alone.
fn table(model: &Model, plan: &Plan<'_>) {
    // both read before the card is opened, so a bad value fails at once
    let (only_rust, chosen) = (executors() == Some(Executors::Rust), batches());
    let rig = rig();
    let home = home(&rig, model.name, None);
    let wanted = chosen.as_deref().unwrap_or(plan.batches);
    let counts = fitting(wanted, home.at.max_batch, model.name);
    for &setting in plan.settings {
        let mut native = load_native(&rig, model, &home, setting);
        for &count in &counts {
            time_row(
                &rig,
                (model, plan.hw),
                (&mut native, "rust", setting),
                count,
            );
        }
        if only_rust || setting.label == "fp32-exact" {
            continue;
        }
        let mut trt = load_trt(&rig, model, &home, setting);
        for &count in &counts {
            time_row(
                &rig,
                (model, plan.hw),
                (&mut trt, "tensorrt", setting),
                count,
            );
        }
        let count = COMPARE_IMAGES.min(home.at.max_batch);
        let on = batch(&rig, model, plan.hw, count);
        compare(
            model,
            (&mut native, &mut trt),
            (plan.hw, &on),
            setting,
            plan.classes,
        );
    }
}

/// The native executor's rows alone, at `served` shapes that no engine was built for.
fn table_native(model: &Model, served: &[(usize, usize)], plan: &Plan<'_>) {
    let (asked, chosen) = (executors(), batches());
    if asked == Some(Executors::Both) {
        println!(
            "NOTE|{}|no TensorRT leg at these shapes: the native executor alone",
            model.name
        );
    }
    let rig = rig();
    let home = home(&rig, model.name, Some(served.to_vec()));
    let wanted = chosen.as_deref().unwrap_or(plan.batches);
    let counts = fitting(wanted, home.at.max_batch, model.name);
    for &setting in plan.settings {
        let mut native = load_native(&rig, model, &home, setting);
        for &count in &counts {
            time_row(
                &rig,
                (model, plan.hw),
                (&mut native, "rust", setting),
                count,
            );
        }
    }
}

fn yolo(name: &'static str) -> Model {
    Model {
        name,
        family: Family::Yolo,
        kind: None,
        call: Call::Detect,
        cut: Cut::Whole,
    }
}

fn rows(name: &'static str, family: Family, kind: Rows, call: Call, cut: Cut) -> Model {
    Model {
        name,
        family,
        kind: Some(kind),
        call,
        cut,
    }
}

fn faces(name: &'static str, call: Call) -> Model {
    Model {
        name,
        family: Family::Faces,
        kind: None,
        call,
        cut: Cut::Whole,
    }
}

const BOTH: [Setting; 2] = [FP16, FP32];
const PE: [Setting; 3] = [FP16, FP32, FP32_EXACT];
const BATCHES: [usize; 3] = [1, 8, 32];
const ONE: Plan<'static> = Plan {
    hw: (640, 640),
    batches: &BATCHES,
    settings: &BOTH,
    classes: 1,
};
/// The three input shapes a detector is served at: the square and the two rectangles of video.
/// Two of the detector shapes the product serves (`default_ocr_shapes`; the engines are built for those).
const OCR_DET_SHAPES: [(usize, usize); 2] = [(736, 992), (736, 736)];
const DETECTOR_SHAPES: [(usize, usize); 3] = [(640, 640), (384, 640), (640, 384)];

#[test]
#[ignore = "needs a card, TensorRT and the built engines"]
fn yolo_detector() {
    table(&yolo("yolov11_small_trt_end2end"), &ONE);
}

/// The shipped YOLO26 detector on both executors.
#[test]
#[ignore = "needs a card, TensorRT and the built engines"]
fn yolo26_detector_both_executors() {
    table(&yolo("yolo26_small_trt"), &ONE);
}

/// The same detector on the native executor alone: it needs no built engine.
#[test]
#[ignore = "needs a card and the converted weights"]
fn yolo26_detector_native_only() {
    table_native(&yolo("yolo26_small_trt"), &DETECTOR_SHAPES, &ONE);
}

#[test]
#[ignore = "needs a card, TensorRT and the built engines"]
fn plate_detector() {
    let plan = Plan {
        batches: &[1, 8],
        ..ONE
    };
    table(&yolo("plate_detector"), &plan);
}

/// SCRFD is read whole (`rows`) on both executors: the native session of this test is built
/// without the compact read the pipeline's loader gives it.
#[test]
#[ignore = "needs a card, TensorRT and the built engines"]
fn scrfd() {
    table(&faces("scrfd_10g_bnkps_uint8", Call::Rows), &ONE);
}

#[test]
#[ignore = "needs a card, TensorRT and the built engines"]
fn arcface() {
    let plan = Plan {
        hw: (112, 112),
        ..ONE
    };
    table(&faces("arcface_w600k_r50_uint8", Call::Rows), &plan);
}

fn pe(name: &'static str) -> Model {
    rows(name, Family::Pe, Rows::Embedding, Call::Rows, Cut::Whole)
}

#[test]
#[ignore = "needs a card, TensorRT and the built engines"]
fn pe_image_336() {
    let plan = Plan {
        hw: (336, 336),
        settings: &PE,
        ..ONE
    };
    table(&pe("pe_image_encoder"), &plan);
}

#[test]
#[ignore = "needs a card, TensorRT and the built engines"]
fn pe_crop_224() {
    let plan = Plan {
        hw: (224, 224),
        settings: &PE,
        ..ONE
    };
    table(&pe("pe_crop_encoder"), &plan);
}

#[test]
#[ignore = "needs a card, TensorRT and the built engines"]
fn plate_reader() {
    let model = rows(
        "plate_reader",
        Family::Plate,
        Rows::Slots,
        Call::Rows,
        Cut::Whole,
    );
    let plan = Plan {
        hw: (64, 128),
        classes: 37,
        ..ONE
    };
    table(&model, &plan);
}

fn ocr_det() -> Model {
    rows(
        "paddleocr_det_trt_uint8",
        Family::Ocr,
        Rows::Map,
        Call::Rows,
        Cut::Whole,
    )
}

/// The detector at the largest shapes its engines serve (their profiles stop at 960 x 960).
#[test]
#[ignore = "needs a card, TensorRT and the built engines"]
fn ocr_detector() {
    for hw in OCR_DET_SHAPES {
        let plan = Plan {
            hw,
            batches: &[1],
            ..ONE
        };
        table(&ocr_det(), &plan);
    }
    // the native executor's map arrives in sixteen phases per cell that the pipeline puts in place
    // on the host, a step the TensorRT executor skips
    for (h, w) in OCR_DET_SHAPES {
        let raw = vec![0.5f32; h * w];
        let started = Instant::now();
        for _ in 0..9 {
            std::hint::black_box(ppocr_rs::decode::unshuffle_map(&raw, (h, w)));
        }
        println!(
            "NOTE|host unshuffle of the native map at {h}x{w}|{:.3} ms",
            started.elapsed().as_secs_f64() * 1e3 / 9.0
        );
    }
}

/// The detector at the shapes of the plan's warm set that no engine was built for.
#[test]
#[ignore = "needs a card and the converted weights"]
fn ocr_detector_large_native_only() {
    for hw in [(736, 992), (1280, 1920)] {
        let plan = Plan {
            hw,
            batches: &[1],
            ..ONE
        };
        table_native(&ocr_det(), &[hw], &plan);
    }
}

#[test]
#[ignore = "needs a card, TensorRT and the built engines"]
fn ocr_recogniser() {
    let model = rows(
        "paddleocr_rec_trt_uint8",
        Family::Ocr,
        Rows::Probabilities,
        Call::Best,
        Cut::Strip,
    );
    let plan = Plan {
        hw: (48, 320),
        batches: &[1, 8, 16],
        settings: &[FP32],
        classes: 18710,
    };
    table(&model, &plan);
}
