//! The PP-OCR networks of one executor and one precision, run over a prepared set, on the card: the
//! model half of the OCR accuracy measurement (`scripts/bench/ocr_precision_accuracy.py` prepares the
//! inputs and judges the answers against public ground truth). Not a pass/fail test of its own: it
//! returns at once without `OP_OCRACC_IN`, and it is `#[ignore]`d. It needs a card.
//!
//! The set is a folder with `manifest.json`: `{"kind": "det" | "rec", "items": [...]}`, each item
//! `{"file", "h", "w", "n", "dest"?}` naming `<file>`, `n` planar `uint8` BGR images of `h x w`
//! (a recogniser item is 48 rows high). For each item the harness writes, into `OP_OCRACC_OUT`:
//!
//! * detector: `<file>.map.f32` (`n x h x w` probabilities, the sixteen phases of a cell put in place
//!   on the `rust` executor) and `<file>.boxes.json`, the engine's own DB post-process of each map
//!   (`branches::ocr::db::boxes_from_map`, the live plan's thresholds, readable lines only, at most
//!   128 by score, reading order) in the pixels of `dest` (the photo's `[w, h]`, else the map's);
//! * recogniser: `<file>.idx.i32` and `<file>.sc.f32` (`n x steps` best class and probability of each
//!   step, as the session's own arg-max read answers it).
//!
//! Settings (environment):
//!
//! * `OP_OCRACC_EXECUTOR`: `rust` (the `ppocr_rs` kernels) or `trt` (a TensorRT engine of
//!   `OP_TRT_TEST_MODELS`, built for exactly the shapes of the set);
//! * `OP_OCRACC_PRECISION`: `fp32` or `fp16` (a named `fp16`, as `OP_FRAME_ENGINE_OCR_PRECISION=fp16`);
//! * `OP_OCRACC_KIND`: `det` or `rec`; `OP_OCRACC_IN`, `OP_OCRACC_OUT`;
//! * `OP_TRT_TEST_MODELS`: the repository, `<name>/config.pbtxt` and `<name>/1/{model.json,
//!   model.safetensors,trt/..}`; `OP_TRT_LIB_DIR`: where `libnvinfer.so.11` is opened;
//! * `OP_OCRACC_DET` / `OP_OCRACC_REC`: the models' repository names (default
//!   `paddleocr_det_trt_uint8`, `paddleocr_rec_trt_uint8`).
//!
//! ```text
//! CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 OP_OCRACC_EXECUTOR=rust \
//! OP_OCRACC_PRECISION=fp16 OP_OCRACC_KIND=det OP_OCRACC_IN=<set> OP_OCRACC_OUT=<out> \
//! OP_TRT_TEST_MODELS=<repository> OP_TRT_LIB_DIR=<libs> \
//!   cargo test --release -p frame_engine --features gpu-tests --test ocr_accuracy_device -- \
//!   --ignored --nocapture
//! ```
#![cfg(feature = "gpu-tests")]

mod device_rig;

use std::path::{Path, PathBuf};
use std::sync::Arc;

use device_rig::{Rig, model_name, place_at, rig};
use frame_engine::branches::ocr::db::{DbParams, boxes_from_map, sort_reading_order};
use frame_engine::branches::ocr::lines::is_readable;
use frame_engine::models::config::{PrecisionChoice, RowsPrecisions};
use frame_engine::models::device::CudaSessions;
use frame_engine::models::families::{Family, Folder, Sessions};
use frame_engine::models::metrics::ByModel;
use frame_engine::models::rows::RowsRun;
use frame_engine::models::trt::embed::Rows;
use gpu_frame::DeviceRange;
use gpu_nn::net::cuda::DeviceSource;
use gpu_nn::net::fp16::Precision;
use gpu_runtime::{LoadContext, ModelId};
use ppocr_rs::buckets::Shape;
use ppocr_rs::decode::{best_classes, unshuffle_map};
use serde::Deserialize;

/// The live plan's detector thresholds (`tests/ocr_served_shapes.rs::live_plan`).
const DB: DbParams = DbParams {
    thresh: 0.2,
    box_thresh: 0.45,
    unclip_ratio: 1.4,
};
const MAX_LINES: usize = 128;
const CLASSES: usize = 18_710;
/// The recogniser's class head is padded to a multiple of four.
const CLASSES_PADDED: usize = 18_712;

#[derive(Deserialize)]
struct Set {
    kind: String,
    items: Vec<Item>,
}

#[derive(Deserialize)]
struct Item {
    file: String,
    h: usize,
    w: usize,
    n: usize,
    #[serde(default)]
    dest: Vec<[u32; 2]>,
}

fn var(name: &str) -> String {
    std::env::var(name).unwrap_or_else(|_| panic!("{name} is not set"))
}

fn choice(text: &str) -> PrecisionChoice {
    match text {
        "fp32" => PrecisionChoice::Fp32,
        "fp16" => PrecisionChoice::Fp16,
        other => panic!("OP_OCRACC_PRECISION is fp32 or fp16, not {other}"),
    }
}

/// The recogniser's answer read as the product reads it, the arg-max taken by the session, else on
/// the host from the probabilities.
fn best(
    run: &mut dyn RowsRun,
    trailing: &[i64],
    n: usize,
    part: &DeviceSource,
) -> (Vec<u32>, Vec<f32>) {
    if let Some(read) = run
        .best_rows(trailing, n, std::slice::from_ref(part))
        .expect("the best-class read")
    {
        return read;
    }
    let rows = run
        .rows(trailing, n, std::slice::from_ref(part))
        .expect("the probabilities");
    let width = rows.len() / (n * steps_of(&rows, n));
    best_classes(&rows, (CLASSES, width))
}

fn steps_of(rows: &[f32], n: usize) -> usize {
    let per = rows.len() / n;
    assert_eq!(per % CLASSES_PADDED, 0, "rows of {per} values per image");
    per / CLASSES_PADDED
}

fn write_bytes(path: &Path, bytes: &[u8]) {
    std::fs::write(path, bytes).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
}

fn floats(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn engine_boxes(map: &[f32], (h, w): (usize, usize), dest: (u32, u32)) -> serde_json::Value {
    let mut found: Vec<_> = boxes_from_map(map, w, h, dest, DB)
        .into_iter()
        .filter(|b| is_readable(&b.quad))
        .collect();
    if found.len() > MAX_LINES {
        found.sort_by(|a, b| b.score.total_cmp(&a.score));
        found.truncate(MAX_LINES);
    }
    let quads: Vec<_> = found.iter().map(|b| b.quad).collect();
    let order = sort_reading_order(&quads);
    serde_json::Value::Array(
        order
            .into_iter()
            .map(|i| serde_json::json!({"quad": found[i].quad, "score": found[i].score}))
            .collect(),
    )
}

/// One session of the executor and precision, as a `RowsRun`, and what it was placed as.
fn session(rig: &Rig, kind: &str, shapes: &[Shape], precision: &str) -> (Box<dyn RowsRun>, String) {
    let det = kind == "det";
    let name = if det {
        model_name("OP_OCRACC_DET", "paddleocr_det_trt_uint8")
    } else {
        model_name("OP_OCRACC_REC", "paddleocr_rec_trt_uint8")
    };
    let pick = choice(precision);
    match var("OP_OCRACC_EXECUTOR").as_str() {
        "rust" => {
            let dir = rig.root.join(&name).join("1");
            let sessions = CudaSessions::new(
                Arc::clone(&rig.runtime),
                Precision::Fp32,
                rig.metrics.models.clone(),
            )
            .with_rows_precisions(RowsPrecisions {
                encoder: PrecisionChoice::Auto,
                ocr: pick,
            });
            let manifest = ppocr_rs::manifest::Manifest::read(&dir).expect("model.json");
            let id = ModelId::new(&format!("{name}@rust-{precision}"));
            let ctx = LoadContext {
                id: &id,
                weights: &rig.weights,
                device: &rig.dev,
            };
            // the detector runs one photo a call (its config's max_batch_size), the recogniser sixteen lines
            let at = Folder {
                dir,
                max_batch: if det { 1 } else { 16 },
            };
            let run = sessions
                .ocr(&ctx, &at, &manifest, shapes)
                .unwrap_or_else(|e| panic!("{name}: {e}"));
            (run, format!("rust {precision}"))
        }
        "trt" => {
            let hw: Vec<(usize, usize)> = shapes
                .iter()
                .map(|s| match *s {
                    Shape::Det { h, w } => (h, w),
                    Shape::Rec { w } => (48, w),
                })
                .collect();
            let rows = if det { Rows::Map } else { Rows::Probabilities };
            let placed = place_at(rig, Family::Ocr, &name, rows, pick, Some(&hw));
            let what = format!("trt {} guarded={}", placed.precision, placed.guarded);
            (placed.run, what)
        }
        other => panic!("OP_OCRACC_EXECUTOR is rust or trt, not {other}"),
    }
}

fn run_set() {
    let set_dir = PathBuf::from(var("OP_OCRACC_IN"));
    let out = PathBuf::from(var("OP_OCRACC_OUT"));
    std::fs::create_dir_all(&out).expect("the output folder");
    let set: Set = serde_json::from_slice(
        &std::fs::read(set_dir.join("manifest.json")).expect("the set's manifest file"),
    )
    .expect("manifest.json");
    let kind = var("OP_OCRACC_KIND");
    assert_eq!(set.kind, kind, "the set is a {} set", set.kind);
    let precision = var("OP_OCRACC_PRECISION");
    let rig = rig();
    let shapes: Vec<Shape> = {
        let mut seen: Vec<Shape> = Vec::new();
        for it in &set.items {
            let s = if kind == "det" {
                Shape::det(it.h, it.w).expect("a detector bucket")
            } else {
                Shape::rec(it.w).expect("a recogniser width")
            };
            if !seen.contains(&s) {
                seen.push(s);
            }
        }
        seen
    };
    let (mut run, placed) = session(&rig, &kind, &shapes, &precision);
    eprintln!(
        "ocracc: {kind} on {placed}, {} shapes, {} items",
        shapes.len(),
        set.items.len()
    );
    let executor = var("OP_OCRACC_EXECUTOR");
    let started = std::time::Instant::now();
    for it in &set.items {
        let data = std::fs::read(set_dir.join(&it.file)).expect("an input file");
        let per = 3 * it.h * it.w;
        assert_eq!(data.len(), it.n * per, "{}: size", it.file);
        if kind == "det" {
            let mut boxes = Vec::new();
            let mut maps: Vec<f32> = Vec::with_capacity(it.n * it.h * it.w);
            for i in 0..it.n {
                let buf = rig
                    .pool
                    .upload(&data[i * per..(i + 1) * per], &rig.stream)
                    .expect("on the card");
                let part = DeviceSource::new(buf.device_addr(), buf.len());
                let trailing = [3, it.h as i64, it.w as i64];
                let rows = run.rows(&trailing, 1, &[part]).expect("a detector answer");
                let map = if executor == "rust" {
                    unshuffle_map(&rows, (it.h, it.w))
                } else {
                    rows
                };
                assert_eq!(map.len(), it.h * it.w, "{}: map size", it.file);
                let dest = it
                    .dest
                    .get(i)
                    .map_or((it.w as u32, it.h as u32), |d| (*d).into());
                boxes.push(engine_boxes(&map, (it.h, it.w), dest));
                maps.extend_from_slice(&map);
            }
            write_bytes(&out.join(format!("{}.map.f32", it.file)), &floats(&maps));
            write_bytes(
                &out.join(format!("{}.boxes.json", it.file)),
                serde_json::to_string(&boxes)
                    .expect("boxes are plain numbers, which serialise")
                    .as_bytes(),
            );
        } else {
            let buf = rig.pool.upload(&data, &rig.stream).expect("on the card");
            let part = DeviceSource::new(buf.device_addr(), buf.len());
            let trailing = [3, 48, it.w as i64];
            let (classes, scores) = best(run.as_mut(), &trailing, it.n, &part);
            let idx: Vec<u8> = classes.iter().flat_map(|c| c.to_le_bytes()).collect();
            write_bytes(&out.join(format!("{}.idx.i32", it.file)), &idx);
            write_bytes(&out.join(format!("{}.sc.f32", it.file)), &floats(&scores));
        }
    }
    eprintln!("ocracc: done in {:.1}s", started.elapsed().as_secs_f64());
    report_reruns(&rig, &precision);
}

/// The FP16 reruns the session counted, for every model name this run could have used.
fn report_reruns(rig: &Rig, precision: &str) {
    let mut total = 0u64;
    for name in [
        model_name("OP_OCRACC_DET", "paddleocr_det_trt_uint8"),
        model_name("OP_OCRACC_REC", "paddleocr_rec_trt_uint8"),
    ] {
        for id in [
            format!("{name}@rust-{precision}"),
            format!("{name}@{:?}", choice(precision)),
        ] {
            let by = ByModel { model: id };
            total += rig.metrics.models.fp16_reruns.get_or_create(&by).get();
            total += rig.metrics.models.fp16_fallbacks.get_or_create(&by).get();
        }
    }
    eprintln!("ocracc: fp16 reruns or fallbacks counted: {total}");
}

#[test]
#[ignore = "needs a card, OP_OCRACC_* and the converted models"]
fn the_ocr_network_runs_a_prepared_set() {
    if std::env::var_os("OP_OCRACC_IN").is_none() {
        eprintln!("skipping: set OP_OCRACC_IN, OP_OCRACC_OUT, OP_OCRACC_KIND, ...");
        return;
    }
    run_set();
}
