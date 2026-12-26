//! The precision bars: what a reduced-precision form of a network must keep against its FP32 form.
//!
//! The numbers live in one file, `engine/kernels/precision_bars.toml`, read here (compiled in) by every device
//! test that judges an FP16 form and by `scripts/native_parity/` (with `tomllib`), so a test, a judge and a runbook
//! can never name different figures. What `auto` serves each network at is the file's `[auto]` table ([`Auto`]).

use serde::Deserialize;

/// The file, compiled in so a test needs no path.
const FILE: &str = include_str!("../../../kernels/precision_bars.toml");

/// The bars of every network that has one.
#[derive(Debug, Clone, Copy, Deserialize)]
pub struct PrecisionBars {
    /// The PE image encoder and the MobileCLIP image tower.
    pub embedding: EmbeddingBar,
    /// The PP-OCR detector.
    pub ocr_det: OcrDetBar,
    /// The PP-OCR recogniser.
    pub ocr_rec: OcrRecBar,
    /// The plate reader.
    pub plate_reader: PlateReaderBar,
    /// What `auto` serves each network at.
    pub auto: Auto,
}

/// The precision `auto` serves a network at.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum AutoPrecision {
    /// The FP16 form meets its bar.
    Fp16,
    /// The FP16 form misses its bar: only a named `fp16` runs it.
    Fp32,
}

/// What `auto` serves a text network by, on one executor.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum TextAuto {
    /// FP32.
    Fp32,
    /// FP16 where the committed accuracy evidence holds a full passing row set, FP32 otherwise.
    Evidence,
}

/// A text network's value on each executor.
#[derive(Debug, Clone, Copy, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TextExecutors {
    /// On the TensorRT executor.
    pub tensorrt: TextAuto,
    /// On the `rust` executor.
    pub rust: TextAuto,
}

/// What `auto` serves every network with a precision bar at.
#[derive(Debug, Clone, Copy, Deserialize)]
pub struct Auto {
    /// The PE image encoder.
    pub pe: AutoPrecision,
    /// The MobileCLIP image tower.
    pub mobileclip: AutoPrecision,
    /// The plate reader.
    pub plate_reader: AutoPrecision,
    /// The PP-OCR detector.
    pub ocr_det: TextExecutors,
    /// The PP-OCR recogniser.
    pub ocr_rec: TextExecutors,
}

/// The bar of the plate reader.
#[derive(Debug, Clone, Copy, Deserialize)]
pub struct PlateReaderBar {
    /// The least share of crops read identically (every slot) at FP16 and FP32.
    pub slots_identical_share_min: f64,
}

/// The bar of an image encoder.
#[derive(Debug, Clone, Copy, Deserialize)]
pub struct EmbeddingBar {
    /// The lowest cosine of an FP16 embedding with its FP32 embedding over every image.
    pub cosine_min: f64,
    /// The least share of images whose nearest neighbour among the others is kept at FP16 (search recall at one).
    pub neighbour_kept_share_min: f64,
}

/// The bar of the OCR detector.
#[derive(Debug, Clone, Copy, Deserialize)]
pub struct OcrDetBar {
    /// The lowest intersection over union of the binarised FP16 and FP32 maps of a photo.
    pub mask_iou_min: f64,
}

/// The bar of the OCR recogniser.
#[derive(Debug, Clone, Copy, Deserialize)]
pub struct OcrRecBar {
    /// The least share of strips read identically at FP16 and FP32.
    pub text_identical_share_min: f64,
}

/// The bars of `engine/kernels/precision_bars.toml`.
///
/// # Panics
///
/// When the committed file does not parse: a test of the file fails first.
#[must_use]
pub fn precision_bars() -> PrecisionBars {
    toml::from_str(FILE).expect("engine/kernels/precision_bars.toml parses")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_committed_file_parses_and_every_bar_is_a_share_below_one() {
        let bars = precision_bars();
        for bar in [
            bars.embedding.cosine_min,
            bars.embedding.neighbour_kept_share_min,
            bars.ocr_det.mask_iou_min,
            bars.ocr_rec.text_identical_share_min,
            bars.plate_reader.slots_identical_share_min,
        ] {
            assert!(bar > 0.9 && bar < 1.0, "{bar}");
        }
    }

    #[test]
    fn the_embedding_bar_is_the_stored_vector_bar_of_the_plan() {
        // 00_plan section 9.3 and bar B10: min cosine 0.999 per vector.
        assert!((precision_bars().embedding.cosine_min - 0.999).abs() < f64::EPSILON);
    }
}
