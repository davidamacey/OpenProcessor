//! The FP16 engines of the one-network families against their FP32 engines, on the card (plan 09
//! section 3.4, lane `v8-enc-fp16`). Every test is `#[ignore]`d: it needs a card, TensorRT and a
//! repository whose models have both engines built (`export/trt/build_engines.py --needed`, the
//! installer's step) and a folder of photos.
//!
//! Each test places the same model twice through [`ExecutorSessions`], once with the precision
//! `auto` (the FP16 engine, guarded, with the FP32 engine to rerun on: the test refuses to compare
//! two engines of one precision) and once with `fp32`, runs the same planar `uint8` input through
//! both and holds the answers to the bars of section 3.4:
//!
//! * encoders (PE, MobileCLIP): cosine of the embeddings at least 0.999 per image, and the nearest
//!   neighbour of every image among the others unchanged (search recall);
//! * OCR detector: the binarised probability map (the DB threshold) of each image has an
//!   intersection over union of at least 0.95 with the FP32 map's, a stricter test than the boxes
//!   drawn around it;
//! * OCR recogniser: the best class of every time step, collapsed as the CTC reading collapses it,
//!   is identical on at least 99 % of the strips;
//! * plate reader: the best class of every slot is identical on every image.
//!
//! The recogniser reads strips cut from the photos, not detected text lines: the end-to-end text bar
//! (the product's `/ocr` on the check photos, both settings) is the wave's own run.
//!
//! ```text
//! CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=2 \
//! OP_TRT_TEST_MODELS=<repository> OP_TRT_TEST_PHOTOS=<folder of jpgs> \
//!   cargo test --release -p frame_engine --features gpu-tests --test trt_rows_fp16_device -- \
//!   --ignored --nocapture
//! ```
//!
//! The models default to the repository's names (`pe_crop_encoder`,
//! `mobileclip2_s2_image_encoder`, `paddleocr_det_trt_uint8`, `paddleocr_rec_trt_uint8`,
//! `identity_text_reader`); `OP_TRT_TEST_PE`, `..._CLIP`, `..._OCR_DET`, `..._OCR_REC` and
//! `..._PLATE` name others. `OP_TRT_LIB_DIR` is where `libnvinfer.so.11` is opened (default
//! `/opt/nvidia/lib`).
#![cfg(feature = "gpu-tests")]

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use frame_engine::metrics::Metrics;
use frame_engine::models::config::{NativeSettings, PrecisionChoice, RowsPrecisions};
use frame_engine::models::device::CudaSessions;
use frame_engine::models::executor::{ExecutorChoices, ExecutorSessions};
use frame_engine::models::families::{Family, Folder, Sessions};
use frame_engine::models::rows::RowsRun;
use frame_engine::models::trt::device::TrtSessions;
use frame_engine::models::trt::embed::Rows;
use frame_engine::models::trt::needed::needed_for;
use gpu_frame::{Context, DeviceCap, DeviceRange, FramePool, Stream};
use gpu_nn::kernels::{NnRuntime, Options};
use gpu_nn::net::cuda::DeviceSource;
use gpu_nn::net::fp16::Precision;
use gpu_runtime::{
    CudaDevice, DeviceBackend, DeviceSelection, EvictingGovernor, LoadContext, ModelId, NoSink,
    PinnedPool, VramBudget, WeightStore,
};

const COSINE_MIN: f32 = 0.999;
const MASK_IOU_MIN: f32 = 0.95;
const TEXT_SHARE_MIN: f64 = 0.99;
/// The probability the DB post-processing binarises the detector's map at.
const DB_THRESHOLD: f32 = 0.3;
const MAX_PHOTOS: usize = 64;

fn env_path(name: &str) -> PathBuf {
    PathBuf::from(std::env::var(name).unwrap_or_else(|_| panic!("{name} is not set")))
}

fn model_name(variable: &str, default: &str) -> String {
    std::env::var(variable).unwrap_or_else(|_| default.to_owned())
}

/// A planar `uint8` image of `h` x `w` cut from `photo` (RGB, `width` x `height`): the whole photo
/// resized by nearest neighbour, or with `band` a horizontal band of it (`index` of `of`).
fn planes(
    photo: &turbojpeg::Image<Vec<u8>>,
    (h, w): (usize, usize),
    band: (usize, usize),
) -> Vec<u8> {
    let (index, of) = band;
    let band_h = (photo.height / of).max(1);
    let top = (index * band_h).min(photo.height - band_h);
    let mut out = vec![0u8; 3 * h * w];
    for y in 0..h {
        let sy = top + y * band_h / h;
        for x in 0..w {
            let sx = x * photo.width / w;
            let at = sy * photo.pitch + sx * 3;
            for c in 0..3 {
                out[c * h * w + y * w + x] = photo.pixels[at + c];
            }
        }
    }
    out
}

fn photos() -> Vec<turbojpeg::Image<Vec<u8>>> {
    let dir = env_path("OP_TRT_TEST_PHOTOS");
    let mut files: Vec<PathBuf> = std::fs::read_dir(&dir)
        .unwrap_or_else(|e| panic!("{}: {e}", dir.display()))
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            p.extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("jpg") || e.eq_ignore_ascii_case("jpeg"))
        })
        .collect();
    files.sort();
    files.truncate(MAX_PHOTOS);
    assert!(!files.is_empty(), "{}: no .jpg photos", dir.display());
    files
        .iter()
        .map(|p| {
            let bytes = std::fs::read(p).expect("a photo");
            turbojpeg::decompress(&bytes, turbojpeg::PixelFormat::RGB).expect("a JPEG")
        })
        .collect()
}

/// The card, the two executors' sessions and what a placed model needs to load.
struct Rig {
    dev: Arc<CudaDevice>,
    governor: Arc<EvictingGovernor>,
    weights: Arc<WeightStore<CudaDevice>>,
    rust: Arc<CudaSessions>,
    trt: Arc<TrtSessions>,
    metrics: Arc<Metrics>,
    stream: Arc<Stream>,
    pool: FramePool,
    root: PathBuf,
}

fn rig() -> Rig {
    let metrics = Metrics::new();
    let selected = DeviceSelection::new(0).resolve_system().expect("card 0");
    let runtime = Arc::new(NnRuntime::open(0, Options::default()).expect("kernel runtime"));
    let dev = Arc::new(
        CudaDevice::open_on(&selected, runtime.gpu().context().clone()).expect("the card"),
    );
    let (_, total) = dev.mem_info().expect("the card's memory");
    let governor = Arc::new(
        EvictingGovernor::new(
            VramBudget {
                budget_bytes: total,
                headroom_bytes: 1 << 30,
                reserved_external_bytes: 0,
            },
            dev.clone(),
        )
        .expect("a budget"),
    );
    let staging = Arc::new(PinnedPool::new(Arc::clone(&dev), 1 << 20, 2).expect("staging"));
    let weights = Arc::new(WeightStore::new(
        Arc::clone(&dev),
        Arc::clone(&governor),
        staging,
        Arc::new(NoSink),
        Duration::from_secs(5),
    ));
    let capability = runtime.gpu().compute_capability();
    let rust = Arc::new(CudaSessions::new(
        Arc::clone(&runtime),
        Precision::Fp32,
        metrics.models.clone(),
    ));
    let lib_dir = std::env::var("OP_TRT_LIB_DIR").unwrap_or_else(|_| "/opt/nvidia/lib".to_owned());
    let trt = Arc::new(TrtSessions::open(
        (Path::new(&lib_dir), true),
        (
            (capability.major, capability.minor),
            &selected.card().name.clone(),
        ),
        Arc::clone(&rust),
        metrics.models.clone(),
    ));
    let ctx = Context::new(0).expect("a context");
    let stream = Stream::new(&ctx).expect("a stream");
    let pool = FramePool::new(&ctx, DeviceCap::new(1 << 30)).expect("a pool");
    Rig {
        dev,
        governor,
        weights,
        rust,
        trt,
        metrics,
        stream,
        pool,
        root: env_path("OP_TRT_TEST_MODELS"),
    }
}

/// One model placed on TensorRT at the choice `choice`, loaded under the id `id`.
struct Placed {
    run: Box<dyn RowsRun>,
    shapes: Vec<(usize, usize)>,
    precision: String,
    guarded: bool,
    /// The values of one row of the answer: the class count of a classifier.
    channels: usize,
}

fn place(rig: &Rig, family: Family, name: &str, kind: Rows, choice: PrecisionChoice) -> Placed {
    let settings = NativeSettings::default();
    let wanted = needed_for(&rig.root, name, &settings).expect("the models' engines are listed");
    let first = wanted.first().expect("the model needs engines");
    let at = Folder {
        dir: first.dir.clone(),
        max_batch: first.max_batch,
    };
    let rows = RowsPrecisions {
        encoder: choice,
        ocr: choice,
    };
    let sessions = ExecutorSessions::new(
        Arc::clone(&rig.rust) as Arc<dyn Sessions<CudaDevice>>,
        Arc::new(Arc::clone(&rig.trt)),
        ExecutorChoices::default(),
        rig.metrics.models.clone(),
    )
    .with_rows_precisions(rows);
    let placement = sessions
        .place_rows(family, name, &at, (kind, &first.shapes), &rig.governor)
        .unwrap_or_else(|e| panic!("{name}: {e}"));
    let on = placement
        .trt
        .as_ref()
        .unwrap_or_else(|| panic!("{name} did not land on TensorRT: {}", placement.resolution));
    let id_text = format!("{name}@{choice:?}");
    let id = ModelId::new(&id_text);
    let ctx = LoadContext {
        id: &id,
        weights: &rig.weights,
        device: &rig.dev,
    };
    let run = sessions
        .trt_rows(&ctx, &at, on)
        .unwrap_or_else(|e| panic!("{name}: {e}"));
    Placed {
        run,
        shapes: first.shapes.clone(),
        precision: on.engine.record.build.precision.clone(),
        guarded: on.rerun.is_some(),
        channels: on.tails.channels(),
    }
}

/// The pair of the same model at the choice that lands on its FP16 engine and at `fp32`; the pair
/// is refused if both are one precision, which would compare an engine with itself. `auto` lands on
/// the FP16 engine of every network but the OCR recogniser, which `auto` keeps FP32 on both
/// executors (`RowsNet::auto_stays_fp32`): `fp16` names its FP16 engine.
fn pair(rig: &Rig, family: Family, name: &str, kind: Rows) -> (Placed, Placed) {
    let choice = if kind.auto_stays_fp32() {
        PrecisionChoice::Fp16
    } else {
        PrecisionChoice::Auto
    };
    let fp16 = place(rig, family, name, kind, choice);
    let fp32 = place(rig, family, name, kind, PrecisionChoice::Fp32);
    assert_eq!(
        (fp16.precision.as_str(), fp16.guarded),
        ("fp16", true),
        "{name}: {choice:?} must land on the guarded FP16 engine"
    );
    assert_eq!(
        (fp32.precision.as_str(), fp32.guarded),
        ("fp32", false),
        "{name}: fp32 must land on the FP32 engine"
    );
    (fp16, fp32)
}

#[test]
#[ignore = "needs a card, TensorRT and the built engines"]
fn the_ocr_recogniser_is_served_from_its_fp32_engine_under_auto() {
    let rig = rig();
    let name = model_name("OP_TRT_TEST_OCR_REC", "paddleocr_rec_trt_uint8");
    let served = place(
        &rig,
        Family::Ocr,
        &name,
        Rows::Probabilities,
        PrecisionChoice::Auto,
    );
    assert_eq!(
        (served.precision.as_str(), served.guarded),
        ("fp32", false),
        "{name}: auto keeps the recogniser FP32, with no FP16 engine to guard"
    );
}

/// Runs one image, `data` planar `uint8` of `(h, w)`, through `placed`.
fn rows_of(rig: &Rig, placed: &mut Placed, (h, w): (usize, usize), data: &[u8]) -> Vec<f32> {
    let buf = rig.pool.upload(data, &rig.stream).expect("on the card");
    let part = DeviceSource::new(buf.device_addr(), buf.len());
    placed
        .run
        .rows(&[3, h as i64, w as i64], 1, &[part])
        .expect("an answer")
}

fn cosine(a: &[f32], b: &[f32]) -> f32 {
    let dot: f32 = a.iter().zip(b).map(|(x, y)| x * y).sum();
    let na: f32 = a.iter().map(|x| x * x).sum::<f32>().sqrt();
    let nb: f32 = b.iter().map(|x| x * x).sum::<f32>().sqrt();
    dot / (na * nb)
}

fn nearest(of: usize, vectors: &[Vec<f32>]) -> usize {
    (0..vectors.len())
        .filter(|&i| i != of)
        .max_by(|&a, &b| {
            cosine(&vectors[of], &vectors[a]).total_cmp(&cosine(&vectors[of], &vectors[b]))
        })
        .expect("at least two images")
}

fn encoder_bars(family: Family, variable: &str, default: &str) {
    let rig = rig();
    let name = model_name(variable, default);
    let (mut fp16, mut fp32) = pair(&rig, family, &name, Rows::Embedding);
    let hw = fp16.shapes[0];
    let photos = photos();
    assert!(photos.len() >= 2, "recall needs two photos at least");
    let (mut a, mut b) = (Vec::new(), Vec::new());
    for photo in &photos {
        let data = planes(photo, hw, (0, 1));
        a.push(rows_of(&rig, &mut fp16, hw, &data));
        b.push(rows_of(&rig, &mut fp32, hw, &data));
    }
    let mut worst = 1.0f32;
    for (x, y) in a.iter().zip(&b) {
        worst = worst.min(cosine(x, y));
    }
    println!(
        "{name}: lowest cosine FP16 against FP32 over {} photos: {worst}",
        photos.len()
    );
    assert!(worst >= COSINE_MIN, "{name}: cosine {worst} < {COSINE_MIN}");
    // search recall: each image's nearest neighbour among the others, or one as close as FP32's
    for i in 0..photos.len() {
        let (n16, n32) = (nearest(i, &a), nearest(i, &b));
        let gap = cosine(&b[i], &b[n32]) - cosine(&b[i], &b[n16]);
        assert!(
            n16 == n32 || gap <= 1e-3,
            "{name}: image {i}: {n16} against {n32}, gap {gap}"
        );
    }
}

#[test]
#[ignore = "needs a card, TensorRT and the built engines"]
fn the_pe_encoders_fp16_engine_keeps_cosine_and_recall() {
    encoder_bars(Family::Pe, "OP_TRT_TEST_PE", "pe_crop_encoder");
}

#[test]
#[ignore = "needs a card, TensorRT and the built engines"]
fn the_mobileclip_towers_fp16_engine_keeps_cosine_and_recall() {
    encoder_bars(
        Family::Clip,
        "OP_TRT_TEST_CLIP",
        "mobileclip2_s2_image_encoder",
    );
}

#[test]
#[ignore = "needs a card, TensorRT and the built engines"]
fn the_ocr_detectors_fp16_map_binarises_to_the_fp32_mask() {
    let rig = rig();
    let name = model_name("OP_TRT_TEST_OCR_DET", "paddleocr_det_trt_uint8");
    let (mut fp16, mut fp32) = pair(&rig, Family::Ocr, &name, Rows::Map);
    let hw = (640, 640);
    assert!(fp16.shapes.contains(&hw), "{name} is not built at {hw:?}");
    let mut worst = 1.0f32;
    // Where the bar is missed and by how many pixels: a mask of a few dozen pixels moves a quarter
    // of its IoU with one flipped pixel at the threshold, which two FP32 engines (one with TF32,
    // one without) do as well.
    let (mut pooled_both, mut pooled_either) = (0usize, 0usize);
    for (index, photo) in photos().iter().enumerate() {
        let data = planes(photo, hw, (0, 1));
        let (a, b) = (
            rows_of(&rig, &mut fp16, hw, &data),
            rows_of(&rig, &mut fp32, hw, &data),
        );
        assert_eq!(a.len(), b.len());
        let (mut both, mut either, mut only16, mut only32) = (0usize, 0usize, 0usize, 0usize);
        for (x, y) in a.iter().zip(&b) {
            let (p, q) = (*x > DB_THRESHOLD, *y > DB_THRESHOLD);
            both += usize::from(p && q);
            either += usize::from(p || q);
            only16 += usize::from(p && !q);
            only32 += usize::from(!p && q);
        }
        pooled_both += both;
        pooled_either += either;
        if either > 0 {
            let iou = both as f32 / either as f32;
            if iou < MASK_IOU_MIN {
                println!(
                    "{name}: photo {index}: mask IoU {iou}: {both} pixels in both, \
                     {only16} only in FP16, {only32} only in FP32"
                );
            }
            worst = worst.min(iou);
        }
    }
    println!(
        "{name}: pooled mask IoU over every photo: {}",
        pooled_both as f32 / pooled_either.max(1) as f32
    );
    println!("{name}: lowest mask IoU FP16 against FP32: {worst}");
    assert!(
        worst >= MASK_IOU_MIN,
        "{name}: mask IoU {worst} < {MASK_IOU_MIN}"
    );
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

/// The best class of every row of an answer of `rows` of `classes` values.
fn best_of(rows: &[f32], classes: usize) -> Vec<u32> {
    rows.chunks(classes)
        .map(|row| {
            let mut best = (0u32, f32::NEG_INFINITY);
            for (i, v) in row.iter().enumerate() {
                if *v > best.1 {
                    best = (i as u32, *v);
                }
            }
            best.0
        })
        .collect()
}

#[test]
#[ignore = "needs a card, TensorRT and the built engines"]
fn the_ocr_recognisers_fp16_engine_reads_the_same_text() {
    let rig = rig();
    let name = model_name("OP_TRT_TEST_OCR_REC", "paddleocr_rec_trt_uint8");
    let (mut fp16, mut fp32) = pair(&rig, Family::Ocr, &name, Rows::Probabilities);
    let hw = *fp16.shapes.get(3).unwrap_or(&fp16.shapes[0]);
    let channels = fp16.channels;
    let (mut same, mut total) = (0usize, 0usize);
    for photo in photos() {
        for band in 0..8 {
            let data = planes(&photo, hw, (band, 8));
            let (a, b) = (
                rows_of(&rig, &mut fp16, hw, &data),
                rows_of(&rig, &mut fp32, hw, &data),
            );
            assert_eq!(a.len(), b.len());
            let (x, y) = (
                collapsed(&best_of(&a, channels)),
                collapsed(&best_of(&b, channels)),
            );
            same += usize::from(x == y);
            total += 1;
        }
    }
    let share = same as f64 / total as f64;
    println!("{name}: strips read identically: {same} of {total} ({share:.4})");
    assert!(
        share >= TEXT_SHARE_MIN,
        "{name}: {share} < {TEXT_SHARE_MIN}"
    );
}

#[test]
#[ignore = "needs a card, TensorRT and the built engines"]
fn the_plate_readers_fp16_engine_reads_the_same_text() {
    let rig = rig();
    let name = model_name("OP_TRT_TEST_PLATE", "identity_text_reader");
    let (mut fp16, mut fp32) = pair(&rig, Family::Plate, &name, Rows::Slots);
    let hw = fp16.shapes[0];
    for (i, photo) in photos().iter().enumerate() {
        let data = planes(photo, hw, (0, 1));
        let (a, b) = (
            rows_of(&rig, &mut fp16, hw, &data),
            rows_of(&rig, &mut fp32, hw, &data),
        );
        assert_eq!(a.len(), b.len());
        // the rows are `[slots][classes]`
        assert_eq!(
            best_of(&a, fp16.channels),
            best_of(&b, fp16.channels),
            "{name}: photo {i} reads differently"
        );
    }
}
