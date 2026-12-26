//! The FP16 engines of the one-network families against their FP32 engines, on the card (plan 09
//! section 3.4, lane `v8-enc-fp16`). Every test is `#[ignore]`d: it needs a card, TensorRT and a
//! repository whose models have both engines built (`export/trt/build_engines.py --needed`, the
//! installer's step) and a folder of photos.
//!
//! Each test places the same model twice through [`ExecutorSessions`], once with the precision
//! `auto` (the FP16 engine, guarded: an image whose outputs are not finite fails; the test refuses
//! to compare two engines of one precision) and once with `fp32`, runs the same planar `uint8`
//! input through both and holds the answers to the bars of section 3.4:
//!
//! * encoders (PE, MobileCLIP): cosine of the embeddings at least the `embedding` bar of
//!   `engine/kernels/precision_bars.toml` (0.999) per image, and the nearest neighbour of an image among
//!   the others unchanged (search recall at one) on at least the `neighbour_kept_share_min` share (0.98) of them;
//! * OCR detector: the binarised probability map (the DB threshold) of each image has an
//!   intersection over union of at least the `ocr_det` bar (0.95) with the FP32 map's, a stricter test than
//!   the boxes drawn around it;
//! * OCR recogniser: the best class of every time step, collapsed as the CTC reading collapses it,
//!   is identical on at least the `ocr_rec` share (99 %) of the strips;
//! * plate reader: the best class of every slot is identical on every image.
//!
//! The encoders are held to their decision both ways (`assert_the_gate_follows_the_measurement`): a network that
//! misses is FP32 under `auto`, a network that meets its bar is not. A bar is never lowered.
//!
//! The two OCR networks have a value of `[auto]` per executor, and their FP16 engines here are named `fp16`
//! (`assert_the_text_switch_holds`). While the TensorRT value is `fp32`, the reason `auto` logs is the missed bar,
//! so the measured figure must miss it (printed as a MISS line). Once it is `evidence`, the accuracy rows decide:
//! the figure is printed, and the committed evidence must hold a passing row set.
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
//! `plate_reader`); `OP_TRT_TEST_PE`, `..._CLIP`, `..._OCR_DET`, `..._OCR_REC` and
//! `..._PLATE` name others. `OP_TRT_LIB_DIR` is where `libnvinfer.so.11` is opened (default
//! `/opt/nvidia/lib`).
#![cfg(feature = "gpu-tests")]

mod device_rig;

use device_rig::{Placed, Rig, model_name, photos, place, planes, rig};
use frame_engine::models::accuracy::{Evidence, Network, RowSet};
use frame_engine::models::config::PrecisionChoice;
use frame_engine::models::families::Family;
use frame_engine::models::trt::embed::Rows;
use gpu_frame::DeviceRange;
use gpu_nn::net::cuda::DeviceSource;
use gpu_parity::bars::{AutoPrecision, TextAuto, precision_bars};

/// The probability the DB post-processing binarises the detector's map at.
const DB_THRESHOLD: f32 = 0.3;

/// The pair of the same model at the choice that lands on its FP16 engine and at `fp32`; the pair
/// is refused if both are one precision, which would compare an engine with itself. `auto` lands on
/// the FP16 engine of every network but the two OCR networks, whose value of `[auto]` decides what
/// `auto` does: `fp16` names their FP16 engine whatever it says.
fn pair(rig: &Rig, family: Family, name: &str, kind: Rows) -> (Placed, Placed) {
    let choice = if matches!(kind, Rows::Map | Rows::Probabilities) {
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

/// The decision the measurement forces on an encoder: `auto` serves it FP32 exactly when its FP16 form missed its
/// bar, which the `[auto]` table of `engine/kernels/precision_bars.toml` says, and the figure is reported as a MISS
/// line, never passed over in silence. The product keeps no encoder FP32 (a test of `rows_precision` holds the table
/// to that), so a miss fails here until both say otherwise.
fn assert_the_gate_follows_the_measurement(
    name: &str,
    (measured, bar): (f64, f64),
    table: AutoPrecision,
) {
    let met = measured >= bar;
    println!(
        "{name}: FP16 {}: measured {measured:.6} against the bar {bar}; auto: {table:?}",
        if met { "meets the bar" } else { "MISS" },
    );
    assert_eq!(
        table == AutoPrecision::Fp32,
        !met,
        "{name}: the [auto] table of engine/kernels/precision_bars.toml disagrees with the measurement"
    );
}

/// What a text network's TensorRT value of `[auto]` asks of the raw measurement and of the evidence.
fn assert_the_text_switch_holds(
    name: &str,
    network: Network,
    (measured, bar): (f64, f64),
    table: TextAuto,
) {
    let met = measured >= bar;
    println!(
        "{name}: FP16 {}: measured {measured:.6} against the bar {bar}; auto: {table:?}",
        if met { "meets the bar" } else { "MISS" },
    );
    match table {
        TextAuto::Fp32 => assert!(
            !met,
            "{name}: measured {measured} meets the bar {bar}, while the reason auto keeps the network FP32 is \
             that it misses (RowsNet::auto_fp32_reason)"
        ),
        TextAuto::Evidence => {
            let evidence = Evidence::builtin().expect("the committed evidence");
            assert!(
                evidence.entries().iter().any(|e| {
                    evidence.row_set(network, &e.weights_sha256, "tensorrt", &e.card_class)
                        == RowSet::Passing
                }),
                "{name}: auto goes by the evidence, which holds no passing row set of this network"
            );
        }
    }
}

/// `auto` places `kind` on its FP32 engine, with no FP16 engine to guard.
fn assert_auto_serves_fp32(variable: &str, default: &str, kind: Rows) {
    let rig = rig();
    let name = model_name(variable, default);
    let served = place(&rig, Family::Ocr, &name, kind, PrecisionChoice::Auto);
    assert_eq!(
        (served.precision.as_str(), served.guarded),
        ("fp32", false),
        "{name}: auto keeps the network FP32, with no FP16 engine to guard"
    );
}

#[test]
#[ignore = "needs a card, TensorRT and the built engines"]
fn the_ocr_recogniser_is_served_from_its_fp32_engine_under_auto() {
    assert_auto_serves_fp32(
        "OP_TRT_TEST_OCR_REC",
        "paddleocr_rec_trt_uint8",
        Rows::Probabilities,
    );
}

#[test]
#[ignore = "needs a card, TensorRT and the built engines"]
fn the_ocr_detector_is_served_from_its_fp32_engine_under_auto() {
    assert_auto_serves_fp32("OP_TRT_TEST_OCR_DET", "paddleocr_det_trt_uint8", Rows::Map);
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

fn encoder_bars(family: Family, (variable, default): (&str, &str), table: AutoPrecision) {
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
    assert_the_gate_follows_the_measurement(
        &name,
        (f64::from(worst), precision_bars().embedding.cosine_min),
        table,
    );
    // search recall at one: each image's nearest neighbour among the others, or one as close as FP32's
    let mut kept = 0usize;
    for i in 0..photos.len() {
        let (n16, n32) = (nearest(i, &a), nearest(i, &b));
        let gap = cosine(&b[i], &b[n32]) - cosine(&b[i], &b[n16]);
        if n16 == n32 || gap <= 1e-3 {
            kept += 1;
        } else {
            println!("{name}: image {i}: nearest {n16} against {n32}, gap {gap}");
        }
    }
    let share = kept as f64 / photos.len() as f64;
    let bar = precision_bars().embedding.neighbour_kept_share_min;
    println!(
        "{name}: nearest neighbour kept on {kept} of {} photos",
        photos.len()
    );
    assert!(
        share >= bar,
        "{name}: neighbour kept share {share} under {bar}"
    );
}

#[test]
#[ignore = "needs a card, TensorRT and the built engines"]
fn the_pe_encoders_fp16_engine_keeps_cosine_and_recall() {
    encoder_bars(
        Family::Pe,
        ("OP_TRT_TEST_PE", "pe_crop_encoder"),
        precision_bars().auto.pe,
    );
}

#[test]
#[ignore = "needs a card, TensorRT and the built engines"]
fn the_mobileclip_towers_fp16_engine_keeps_cosine_and_recall() {
    encoder_bars(
        Family::Clip,
        ("OP_TRT_TEST_CLIP", "mobileclip2_s2_image_encoder"),
        precision_bars().auto.mobileclip,
    );
}

#[test]
#[ignore = "needs a card, TensorRT and the built engines"]
fn the_ocr_detectors_fp16_map_binarises_to_the_fp32_mask() {
    let rig = rig();
    let name = model_name("OP_TRT_TEST_OCR_DET", "paddleocr_det_trt_uint8");
    let (mut fp16, mut fp32) = pair(&rig, Family::Ocr, &name, Rows::Map);
    let bar = precision_bars().ocr_det.mask_iou_min;
    // The engines are built for the shapes the product serves (`default_ocr_shapes`), not a fixed square:
    // the smallest built shape keeps the photos' work short.
    let hw = *fp16
        .shapes
        .iter()
        .min_by_key(|(h, w)| h * w)
        .unwrap_or_else(|| panic!("{name} is built at no shape"));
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
            if f64::from(iou) < bar {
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
    assert_the_text_switch_holds(
        &name,
        Network::OcrDet,
        (f64::from(worst), bar),
        precision_bars().auto.ocr_det.tensorrt,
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
    assert_the_text_switch_holds(
        &name,
        Network::OcrRec,
        (share, precision_bars().ocr_rec.text_identical_share_min),
        precision_bars().auto.ocr_rec.tensorrt,
    );
}

#[test]
#[ignore = "needs a card, TensorRT and the built engines"]
fn the_plate_readers_fp16_engine_reads_the_same_text() {
    let rig = rig();
    let name = model_name("OP_TRT_TEST_PLATE", "plate_reader");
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
