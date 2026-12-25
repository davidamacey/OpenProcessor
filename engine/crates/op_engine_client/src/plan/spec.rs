//! The settings objects of a plan, field for field and default for default what
//! `src/domain/frame_engine_wire.py` writes (`DetectorSpec`, `EmbedSpec`, `CropEmbedSpec`,
//! `FaceSpec`, `OcrSpec`, `RenditionSpec`). The engine checks the ranges and answers
//! `INVALID_ARGUMENT` for a plan it refuses; this crate writes what it is given.

use serde::{Deserialize, Serialize};

/// The pad value of a crop's square when the caller names none (`CROP_FILL`).
pub const CROP_FILL: u8 = 128;
/// The longest side of the OCR detector's resized frame when none is named (`OCR_MAX_DET_SIDE`).
pub const OCR_MAX_DET_SIDE: u32 = 1920;
/// The quality of a rendition when the caller names none (`DEFAULT_RENDITION_QUALITY`).
pub const DEFAULT_RENDITION_QUALITY: u8 = 85;

/// How the whole frame becomes the encoder's square (`FRAME_RECIPES`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FrameRecipe {
    /// Shorter side to `size`, centre crop, antialiased bilinear.
    #[default]
    WholeFrame,
    /// Shorter side to `size`, centre crop, OpenCV's plain bilinear (MobileCLIP).
    WholeFrameBilinear,
}

/// How a box becomes the crop encoder's square (`CROP_RECIPES`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CropRecipe {
    /// The whole box scaled to fit the square, the rest filled.
    #[default]
    Letterbox,
    /// The box cut to its shorter side, the centred square scaled to `size` with OpenCV's plain
    /// bilinear, no fill (MobileCLIP).
    CenterCropBilinear,
    /// The same cut with the antialiased bilinear filter, placed as torchvision places it: the
    /// input of a classifier ([`CropClassifySpec`]).
    CenterCropAntialias,
}

/// How the OCR detector resizes the frame (`DET_LIMITS`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DetLimit {
    /// Raise the shorter side to `det_side`, never shrink.
    Min,
    /// Cap the longer side at `det_side`, never enlarge.
    #[default]
    Max,
}

/// The format of a rendition (`RENDITION_FORMATS`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RenditionFormat {
    /// JPEG.
    #[default]
    Jpeg,
}

/// What a call asks a detector's suppression to use in place of the model's own
/// (`SuppressionSettings`); a field left out is the model's own value.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SuppressionSpec {
    /// Rows score strictly above this, 0 to 1.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub conf: Option<f64>,
    /// A box is dropped when a better one overlaps it above this, 0 to 1.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub iou: Option<f64>,
    /// `true`: classes share one set of boxes; `false`: each class suppresses alone.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub agnostic: Option<bool>,
    /// Rows kept at most, 1 to 300.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_det: Option<u32>,
}

impl SuppressionSpec {
    /// Whether the call asks for nothing (every field the model's own).
    pub fn is_empty(&self) -> bool {
        *self == Self::default()
    }
}

/// Whether a `suppression` is left out of the written plan: none given, or an object that asks
/// for nothing (the Python writer omits both).
#[expect(
    clippy::ref_option,
    reason = "serde's `skip_serializing_if` hands the field by reference"
)]
pub(super) fn suppression_absent(spec: &Option<SuppressionSpec>) -> bool {
    spec.as_ref().is_none_or(SuppressionSpec::is_empty)
}

/// A fused end-to-end detector.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DetectorSpec {
    /// The model server's name of the detector.
    pub model: String,
    /// The square the frame is letterboxed into.
    pub input_size: u32,
    /// The grey of the letterbox's pad.
    pub letterbox_fill: u8,
    /// What the call asks the detector's suppression to use; `None` is the model's own.
    #[serde(default, skip_serializing_if = "suppression_absent")]
    pub suppression: Option<SuppressionSpec>,
}

/// The whole-frame encoder.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EmbedSpec {
    /// The model server's name of the encoder.
    pub model: String,
    /// The square's side.
    pub size: u32,
    /// How the frame becomes the square.
    #[serde(default)]
    pub frame_recipe: FrameRecipe,
}

fn crop_fill() -> u8 {
    CROP_FILL
}

/// The crop encoder: one `size` square per box, called in chunks of `batch`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CropEmbedSpec {
    /// The model server's name of the crop encoder.
    pub model: String,
    /// The square's side.
    pub size: u32,
    /// Squares per encoder call.
    pub batch: u32,
    /// How a box becomes the square.
    #[serde(default)]
    pub crop_recipe: CropRecipe,
    /// The pad of the letterbox.
    #[serde(default = "crop_fill")]
    pub fill: u8,
}

impl CropEmbedSpec {
    /// A crop encoder with the default recipe and pad.
    #[must_use]
    pub fn new(model: impl Into<String>, size: u32, batch: u32) -> Self {
        Self {
            model: model.into(),
            size,
            batch,
            crop_recipe: CropRecipe::default(),
            fill: CROP_FILL,
        }
    }
}

/// The `classify_crops` branch: a classification model over one `size` square per box, called in
/// chunks of `batch`, answering each box's `top_k` classes. Every field is written; the engine has
/// no default for any of them.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CropClassifySpec {
    /// The model server's name of the classification model.
    pub model: String,
    /// The square's side: the model's input size.
    pub size: u32,
    /// Squares per model call; at most the model's maximum batch.
    pub batch: u32,
    /// How a box becomes the square.
    pub crop_recipe: CropRecipe,
    /// Classes answered per box, 1 to 5.
    pub top_k: u32,
}

/// The `faces` and `face_embed` branches.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FaceSpec {
    /// The model server's name of the face detector.
    pub detector: String,
    /// The detector's square.
    pub input_size: u32,
    /// The model server's name of the recogniser.
    pub recogniser: String,
    /// Aligned faces per recogniser call.
    pub batch: u32,
    /// The lowest detector score kept.
    pub score_min: f64,
    /// The non-maximum suppression threshold.
    pub nms: f64,
    /// Faces kept per photo; the rest are counted in `face_overflow`.
    pub max_faces: u32,
    /// A pass of the whole frame in this square (0: none).
    #[serde(default)]
    pub coarse: u32,
    /// Tiles of the frame scaled to this longer side (0: none).
    #[serde(default)]
    pub tile_side: u32,
    /// Input pixels the tiles share.
    #[serde(default)]
    pub overlap: u32,
    /// Boxes a person drew, `x1, y1, x2, y2` as fractions of the oriented frame (none: absent).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub regions: Vec<[f64; 4]>,
}

/// A stored face the `expressions` branch judges with no detector run (`GivenFace`): its box and,
/// when the detector found it, its five points, in the photo's pixels.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GivenFace {
    /// `x1, y1, x2, y2`.
    #[serde(rename = "box")]
    pub bbox: [f64; 4],
    /// The detector's five points, `x, y` each; `None` for a face a person drew (not judged).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub landmarks: Option<[f64; 10]>,
}

/// The `expressions` branch (`ExpressionSpec`): the face landmarker and the blendshape model.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ExpressionSpec {
    /// The model server's name of the landmarker.
    pub landmarker: String,
    /// The model server's name of the blendshape model.
    pub blendshapes: String,
    /// Face crops per landmarker call.
    #[serde(default = "expression_batch")]
    pub batch: u32,
    /// A face narrower or lower than this, photo pixels, is not judged.
    #[serde(default = "min_side_px")]
    pub min_side_px: u32,
    /// Stored faces judged in place of the `faces` branch's (backfill); `None` in ingest mode.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub given: Option<Vec<GivenFace>>,
}

fn expression_batch() -> u32 {
    16
}

fn min_side_px() -> u32 {
    64
}

/// A one-line reader of the `ocr` branch (`OcrSpec::line_reader`): the whole picture is one line,
/// stretched to `width x height` and read in one call of `model`; slot `i` of its answer is
/// `alphabet[indices[i]]` and `pad_char` marks an empty slot.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LineReaderSpec {
    /// The model server's name of the reader.
    pub model: String,
    /// The input's height in pixels.
    pub height: u32,
    /// The input's width in pixels.
    pub width: u32,
    /// The characters the slots' classes index, each once.
    pub alphabet: String,
    /// The alphabet character that marks an empty slot.
    pub pad_char: char,
}

/// The `ocr` branch. A plan read from text takes the parser's defaults for the fields after
/// `det_side` (`_ocr` of the wire module); the Python dataclass has none, so a plan built here
/// names every field.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OcrSpec {
    /// The model server's name of the text detector.
    pub detector: String,
    /// The model server's name of the recogniser.
    pub recogniser: String,
    /// Lines per recogniser call.
    pub batch: u32,
    /// Lines kept per photo.
    pub max_lines: u32,
    /// The side `det_limit` applies to.
    pub det_side: u32,
    /// How the frame is resized.
    #[serde(default)]
    pub det_limit: DetLimit,
    /// The longest side of the resized frame.
    #[serde(default = "det_max_side")]
    pub det_max_side: u32,
    /// Whether the shrink is filtered.
    #[serde(default)]
    pub det_antialias: bool,
    /// The post-process's threshold on the probability map.
    #[serde(default = "det_thresh")]
    pub thresh: f64,
    /// The post-process's threshold on a box's score.
    #[serde(default = "det_box_thresh")]
    pub box_thresh: f64,
    /// How far a box is grown.
    #[serde(default = "det_unclip_ratio")]
    pub unclip_ratio: f64,
    /// Samples per recogniser pixel, each way.
    #[serde(default = "one")]
    pub taps: u32,
    /// The one-line reader that replaces the detector and the recogniser, when present.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub line_reader: Option<LineReaderSpec>,
}

fn det_max_side() -> u32 {
    OCR_MAX_DET_SIDE
}

fn det_thresh() -> f64 {
    0.2
}

fn det_box_thresh() -> f64 {
    0.45
}

fn det_unclip_ratio() -> f64 {
    1.4
}

fn one() -> u32 {
    1
}

fn rendition_quality() -> u8 {
    DEFAULT_RENDITION_QUALITY
}

/// One stored rendition: the long side fits `side`, never enlarged.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RenditionSpec {
    /// The name the answer's `branch_status` and the caller know it by.
    pub name: String,
    /// The long side.
    pub side: u32,
    /// The JPEG quality.
    #[serde(default = "rendition_quality")]
    pub quality: u8,
    /// The format.
    #[serde(default)]
    pub format: RenditionFormat,
}

#[cfg(test)]
mod tests {
    use super::{CropRecipe, FrameRecipe};

    const CONTRACT: &str = include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../../contracts/json/frame_engine_v1.json"
    ));

    fn words(list: &str) -> Vec<String> {
        let doc: serde_json::Value = serde_json::from_str(CONTRACT).expect("contract");
        doc["plan"][list]
            .as_array()
            .expect("a list")
            .iter()
            .map(|w| w.as_str().expect("a word").to_owned())
            .collect()
    }

    fn spelled<T: serde::Serialize>(all: &[T]) -> Vec<String> {
        all.iter()
            .map(|v| match serde_json::to_value(v) {
                Ok(serde_json::Value::String(s)) => s,
                other => panic!("not a word: {other:?}"),
            })
            .collect()
    }

    #[test]
    fn the_recipe_words_are_the_contracts() {
        let frames = [FrameRecipe::WholeFrame, FrameRecipe::WholeFrameBilinear];
        let crops = [
            CropRecipe::Letterbox,
            CropRecipe::CenterCropBilinear,
            CropRecipe::CenterCropAntialias,
        ];
        assert_eq!(spelled(&frames), words("frame_recipes"));
        assert_eq!(spelled(&crops), words("crop_recipes"));
    }
}
