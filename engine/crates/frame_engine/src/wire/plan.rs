//! The request plan of protocol version 1 and its parser: a port of `parse_plan` in
//! `src/domain/frame_engine_wire.py`, answering the same fault with the same message for every
//! text (`contracts/json/frame_engine_plan_cases.json` holds the two to it, case by case). The
//! order of the checks is the Python order, because the first fault wins:
//! the document, the top-level fields, the version, the branches, then each settings object in
//! the order the Python constructor evaluates them, then the dependencies between them.
//!
//! The vocabularies (branch names, recipes, formats, the rendition side range, the OCR limits)
//! come from the generated contract; the numeric ranges of the other fields are written here as
//! in the Python module and held to it by the boundary cases of the generated plan cases.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use serde::Serialize;

use super::contract::contract;
use super::json::{Json, parse};

mod line_reader;
mod suppression;

pub use self::line_reader::LineReaderSpec;
pub use self::suppression::SuppressionSpec;

/// The fault names of the contract (`plan.faults`).
pub mod fault {
    /// The plan text is not JSON.
    pub const BAD_JSON: &str = "bad_json";
    /// `version` is missing or is not the protocol version.
    pub const BAD_VERSION: &str = "bad_version";
    /// A field the plan does not define.
    pub const UNKNOWN_FIELD: &str = "unknown_field";
    /// A field the plan requires is absent.
    pub const MISSING_FIELD: &str = "missing_field";
    /// A field has the wrong type or a value out of range.
    pub const BAD_FIELD: &str = "bad_field";
    /// `branches` is empty.
    pub const EMPTY_PLAN: &str = "empty_plan";
    /// `branches` names a branch outside the vocabulary.
    pub const UNKNOWN_BRANCH: &str = "unknown_branch";
    /// `branches` names a branch twice.
    pub const DUPLICATE_BRANCH: &str = "duplicate_branch";
    /// A branch needs another that the plan does not run (`embed_crops` and `crops: inline` need `detect` or `boxes`; `face_embed` needs `faces`).
    pub const MISSING_DEPENDENCY: &str = "missing_dependency";
    /// `if_detected` names a branch that is not conditional or not in the plan.
    pub const CONDITION_ON_UNCONDITIONAL: &str = "condition_on_unconditional";
    /// The request carries `boxes` and the plan also runs `detect`.
    pub const BOXES_WITH_DETECT: &str = "boxes_with_detect";
    /// The request carries `boxes` and the plan has no crop work to use them.
    pub const UNUSED_BOXES: &str = "unused_boxes";
    /// The plan names more than the engine's cap of detectors, the main one included.
    pub const TOO_MANY_DETECTORS: &str = "too_many_detectors";
    /// The plan runs `region` and the request carries no `boxes` to run it in.
    pub const REGION_DETECTOR_NEEDS_BOXES: &str = "region_detector_needs_boxes";
}

/// A plan the engine refuses as a whole (gRPC `INVALID_ARGUMENT`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlanError {
    /// Which fault, one of the `fault` names.
    pub fault: &'static str,
    /// The field or value at fault; empty when the fault name says it all.
    pub detail: String,
}

impl PlanError {
    fn new(fault: &'static str, detail: impl Into<String>) -> Self {
        Self {
            fault,
            detail: detail.into(),
        }
    }
}

/// `fault: detail`, or the fault alone: the status details the Python front sends.
impl fmt::Display for PlanError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.detail.is_empty() {
            f.write_str(self.fault)
        } else {
            write!(f, "{}: {}", self.fault, self.detail)
        }
    }
}

impl std::error::Error for PlanError {}

type Parsed<T> = Result<T, PlanError>;

/// The detector model and its network input.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct DetectorSpec {
    /// Detector model name on the model server.
    pub model: String,
    /// Side of the square network input, pixels.
    pub input_size: u32,
    /// Letterbox padding value, 0 to 255.
    pub letterbox_fill: u32,
    /// What the call asks the detector's suppression to use; absent is the model's own.
    #[serde(skip_serializing_if = "suppression::absent")]
    pub suppression: Option<SuppressionSpec>,
}

/// A detector after the main one: its own letterbox. Its rows are boxes ready to use, decoded as the
/// main detector's.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ExtraDetectorSpec {
    /// Detector model name on the model server; served once in a plan.
    pub model: String,
    /// Side of the square network input, pixels.
    pub input_size: u32,
    /// Letterbox padding value, 0 to 255.
    pub letterbox_fill: u32,
    /// What the call asks the detector's suppression to use; absent is the model's own.
    #[serde(skip_serializing_if = "suppression::absent")]
    pub suppression: Option<SuppressionSpec>,
    /// That detector's class ids that get a crop vector; `None` means every box it keeps.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub embed_classes: Option<BTreeSet<u32>>,
}

/// The detector the branch `region` runs inside each of the request's `boxes`.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct RegionDetectorSpec {
    /// Detector model name on the model server.
    pub model: String,
    /// Side of the square network input, pixels.
    pub input_size: u32,
    /// Letterbox padding value, 0 to 255.
    pub letterbox_fill: u32,
    /// A box is kept when its score is at least this, 0 to 1.
    pub confidence_floor: f64,
    /// What the call asks the detector's suppression to use; absent is the model's own.
    #[serde(skip_serializing_if = "suppression::absent")]
    pub suppression: Option<SuppressionSpec>,
}

/// The whole-frame embedding model.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct EmbedSpec {
    /// Encoder model name on the model server.
    pub model: String,
    /// Side of the square input, pixels.
    pub size: u32,
    /// How the frame is fitted to the square, one of the contract's `frame_recipes`.
    pub frame_recipe: String,
}

/// The crop embedding model, with its own size, preprocessing and vector space.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct CropEmbedSpec {
    /// Encoder model name on the model server.
    pub model: String,
    /// Side of each square crop input, pixels.
    pub size: u32,
    /// Crops sent per model call.
    pub batch: u32,
    /// How a crop is fitted to the square, one of the contract's `crop_recipes`.
    pub crop_recipe: String,
    /// Letterbox padding value, 0 to 255.
    pub fill: u32,
}

/// The `faces` and `face_embed` branches: a face detector and a recogniser.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct FaceSpec {
    /// Face detector model name.
    pub detector: String,
    /// Side of the detector's square input, pixels.
    pub input_size: u32,
    /// Face recogniser model name.
    pub recogniser: String,
    /// Aligned faces sent per recogniser call.
    pub batch: u32,
    /// Detector score below which a face is dropped.
    pub score_min: f64,
    /// `IoU` above which overlapping faces are merged.
    pub nms: f64,
    /// Faces kept per photo; the rest are counted as overflow.
    pub max_faces: u32,
    /// Side in pixels of an extra pass over the whole frame; 0 for none.
    pub coarse: u32,
    /// Longer side in pixels of the scaled frame cut into tiles; 0 for no tiles.
    pub tile_side: u32,
    /// Input pixels shared by neighbouring tiles; 0 for none.
    pub overlap: u32,
    /// Boxes a person drew (`x1, y1, x2, y2`, fractions of the oriented frame), at most
    /// [`MAX_FACE_REGIONS`]: each adds a detector pass over itself and ends the faces with its
    /// template face (`branches/faces/region.rs`). Not written when empty.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub regions: Vec<[f64; 4]>,
}

/// The most `faces.regions` a plan names.
pub const MAX_FACE_REGIONS: usize = 8;

/// The `ocr` branch: a text detector and a recogniser, or with `line_reader` one reader of the
/// whole picture (the detector and the recogniser are then not called).
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct OcrSpec {
    /// Text detector model name.
    pub detector: String,
    /// Text recogniser model name.
    pub recogniser: String,
    /// Lines sent per recogniser call.
    pub batch: u32,
    /// Most lines kept per photo; the lowest-scoring are dropped and counted.
    pub max_lines: u32,
    /// Side in pixels the detector's resize aims at, by `det_limit`.
    pub det_side: u32,
    /// `min` raises the shorter side to `det_side`, `max` caps the longer side at it.
    pub det_limit: String,
    /// Largest side in pixels of the detector input.
    pub det_max_side: u32,
    /// Whether the shrink to the detector input is antialiased.
    pub det_antialias: bool,
    /// Probability threshold of the detector's binarised map.
    pub thresh: f64,
    /// Minimum mean score for a detected box to be kept.
    pub box_thresh: f64,
    /// Expansion ratio applied to each detected box.
    pub unclip_ratio: f64,
    /// Samples per axis per recogniser pixel at most; 1 reads the pixel centre.
    pub taps: u32,
    /// The one-line reader that replaces the detector and the recogniser, when present.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub line_reader: Option<LineReaderSpec>,
}

/// One stored rendition of the photo.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct RenditionSpec {
    /// Name the rendition is answered under.
    pub name: String,
    /// Pixels the long side is fitted to; never enlarged.
    pub side: u32,
    /// Encoder quality, 1 to 100.
    pub quality: u32,
    /// Encoded format, one of the contract's `derivatives.formats`.
    pub format: String,
}

/// `crops`: `inline` returns each detection's JPEG, `none` does not.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Crops {
    /// Each detection's JPEG is answered as `crop_jpegs`.
    Inline,
    /// No crop JPEGs.
    None,
}

/// A parsed plan; serialised, it is the `parsed` object of the plan cases (Python's
/// `EnginePlan.to_json`).
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct EnginePlan {
    /// Plan protocol version, always the contract's.
    pub version: u32,
    /// In the vocabulary's order, whatever order the text had.
    pub branches: Vec<String>,
    /// Whether crop JPEGs are answered.
    pub crops: Crops,
    /// Detector settings; present when `detect` runs.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub detector: Option<DetectorSpec>,
    /// Whole-frame encoder settings; present when `embed_frame` runs.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub embed: Option<EmbedSpec>,
    /// Crop encoder settings; present when `embed_crops` runs.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub crop_embed: Option<CropEmbedSpec>,
    /// Detector class ids that get a crop vector; `None` means every detection.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub embed_classes: Option<BTreeSet<u32>>,
    /// For each conditional branch, the detector class ids that make it run on the photo.
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    pub if_detected: BTreeMap<String, Vec<u32>>,
    /// Face settings; present when `faces` runs.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub faces: Option<FaceSpec>,
    /// OCR settings; present when `ocr` runs.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ocr: Option<OcrSpec>,
    /// The renditions asked for, in request order.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub derivatives: Vec<RenditionSpec>,
    /// The detectors after the main one, in answer order; empty for a one-detector plan.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub more_detectors: Vec<ExtraDetectorSpec>,
    /// Region detector settings; present when `region` runs.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub region_detector: Option<RegionDetectorSpec>,
}

impl EnginePlan {
    /// Whether the plan lists `branch`.
    pub fn runs(&self, branch: &str) -> bool {
        self.branches.iter().any(|b| b == branch)
    }

    /// The names `branch_status` carries: the branches, then `derivatives` when there are
    /// renditions.
    pub fn reported(&self) -> Vec<String> {
        let mut names = self.branches.clone();
        if !self.derivatives.is_empty() {
            names.push(contract().derivatives.field.clone());
        }
        names
    }

    /// The branch tensors an `ok` answer carries besides the four always present, in the
    /// vocabulary's order (`expected_outputs`).
    pub fn expected_outputs(&self) -> Vec<&'static str> {
        let c = contract();
        let mut names: Vec<&'static str> = Vec::new();
        for branch in &self.branches {
            if let Some(outputs) = c.branch_outputs.get(branch) {
                names.extend(outputs.iter().map(String::as_str));
            }
        }
        if !self.runs("detect") && (self.runs("embed_crops") || self.crops == Crops::Inline) {
            names.extend(c.boxes_crops_outputs.iter().map(String::as_str));
        }
        if self.crops == Crops::Inline {
            names.extend(c.crops_inline_outputs.iter().map(String::as_str));
        }
        if !self.derivatives.is_empty() {
            names.push(c.derivatives.output.as_str());
        }
        names
    }
}

type Object<'a> = &'a [(String, Json)];

fn get<'a>(object: Object<'a>, key: &str) -> Option<&'a Json> {
    object.iter().find(|(k, _)| k == key).map(|(_, v)| v)
}

fn as_object<'a>(raw: &'a Json, name: &str, keys: &[&str]) -> Parsed<Object<'a>> {
    let Json::Object(pairs) = raw else {
        return Err(PlanError::new(fault::BAD_FIELD, name));
    };
    let mut extra: Vec<&str> = pairs
        .iter()
        .map(|(k, _)| k.as_str())
        .filter(|k| !keys.contains(k))
        .collect();
    extra.sort_unstable();
    match extra.first() {
        Some(first) => Err(PlanError::new(
            fault::UNKNOWN_FIELD,
            format!("{name}.{first}"),
        )),
        None => Ok(pairs),
    }
}

fn need<'a>(object: Object<'a>, key: &str, name: &str) -> Parsed<&'a Json> {
    get(object, key).ok_or_else(|| PlanError::new(fault::MISSING_FIELD, name))
}

fn bad(name: &str) -> PlanError {
    PlanError::new(fault::BAD_FIELD, name)
}

fn int(raw: &Json, name: &str, lo: i64, hi: i64) -> Parsed<u32> {
    raw.int_in(lo, hi)
        .and_then(|v| u32::try_from(v).ok())
        .ok_or_else(|| bad(name))
}

fn float(raw: &Json, name: &str, lo: f64, hi: f64) -> Parsed<f64> {
    raw.number_in(lo, hi).ok_or_else(|| bad(name))
}

fn string(raw: &Json, name: &str, choices: Option<&[String]>) -> Parsed<String> {
    match raw {
        Json::Str(s) if !s.is_empty() && choices.is_none_or(|c| c.contains(s)) => Ok(s.clone()),
        _ => Err(bad(name)),
    }
}

/// `object.get(key, default)`: the value, or `default` when the key is absent (a present `null`
/// is a value, and fails its check).
fn or<'a>(object: Object<'a>, key: &str, default: &'a Json) -> &'a Json {
    get(object, key).unwrap_or(default)
}

fn detector(raw: &Json) -> Parsed<DetectorSpec> {
    let d = as_object(
        raw,
        "detector",
        &["model", "input_size", "letterbox_fill", "suppression"],
    )?;
    Ok(DetectorSpec {
        model: string(need(d, "model", "detector.model")?, "detector.model", None)?,
        input_size: int(
            need(d, "input_size", "detector.input_size")?,
            "detector.input_size",
            32,
            4096,
        )?,
        letterbox_fill: int(
            need(d, "letterbox_fill", "detector.letterbox_fill")?,
            "detector.letterbox_fill",
            0,
            255,
        )?,
        suppression: suppression::parse(d, "detector")?,
    })
}

const EXTRA_FIELDS: [&str; 5] = [
    "model",
    "input_size",
    "letterbox_fill",
    "embed_classes",
    "suppression",
];
const REGION_FIELDS: [&str; 5] = [
    "model",
    "input_size",
    "letterbox_fill",
    "confidence_floor",
    "suppression",
];

/// The three fields a later detector and the region detector share, checked in the order written.
fn detector_fields(d: Object<'_>, at: &str) -> Parsed<(String, u32, u32)> {
    let name = |field: &str| format!("{at}.{field}");
    Ok((
        string(need(d, "model", &name("model"))?, &name("model"), None)?,
        int(
            need(d, "input_size", &name("input_size"))?,
            &name("input_size"),
            32,
            4096,
        )?,
        int(
            need(d, "letterbox_fill", &name("letterbox_fill"))?,
            &name("letterbox_fill"),
            0,
            255,
        )?,
    ))
}

fn more_detectors(raw: &Json) -> Parsed<Vec<ExtraDetectorSpec>> {
    let Json::List(items) = raw else {
        return Err(bad("more_detectors"));
    };
    if items.is_empty() {
        return Err(bad("more_detectors"));
    }
    let cap = usize::try_from(contract().plan.max_detectors).unwrap_or(usize::MAX);
    if items.len() >= cap {
        return Err(PlanError::new(fault::TOO_MANY_DETECTORS, "more_detectors"));
    }
    items
        .iter()
        .enumerate()
        .map(|(i, entry)| {
            let at = format!("more_detectors[{i}]");
            let e = as_object(entry, &at, &EXTRA_FIELDS)?;
            let (model, input_size, letterbox_fill) = detector_fields(e, &at)?;
            let classes = get(e, "embed_classes").filter(|v| **v != Json::Null);
            Ok(ExtraDetectorSpec {
                model,
                input_size,
                letterbox_fill,
                suppression: suppression::parse(e, &at)?,
                embed_classes: classes
                    .map(|raw| {
                        class_ids(raw, &format!("{at}.embed_classes"))
                            .map(|ids| ids.into_iter().collect())
                    })
                    .transpose()?,
            })
        })
        .collect()
}

fn region_detector(raw: &Json) -> Parsed<RegionDetectorSpec> {
    let r = as_object(raw, "region_detector", &REGION_FIELDS)?;
    let (model, input_size, letterbox_fill) = detector_fields(r, "region_detector")?;
    let floor = "region_detector.confidence_floor";
    Ok(RegionDetectorSpec {
        model,
        input_size,
        letterbox_fill,
        confidence_floor: float(need(r, "confidence_floor", floor)?, floor, 0.0, 1.0)?,
        suppression: suppression::parse(r, "region_detector")?,
    })
}

fn embed(raw: &Json) -> Parsed<EmbedSpec> {
    let c = contract();
    let e = as_object(raw, "embed", &["model", "size", "frame_recipe"])?;
    let default = Json::Str(c.plan.frame_recipes[0].clone());
    Ok(EmbedSpec {
        model: string(need(e, "model", "embed.model")?, "embed.model", None)?,
        size: int(need(e, "size", "embed.size")?, "embed.size", 16, 4096)?,
        frame_recipe: string(
            or(e, "frame_recipe", &default),
            "embed.frame_recipe",
            Some(&c.plan.frame_recipes),
        )?,
    })
}

fn crop_embed(raw: &Json) -> Parsed<CropEmbedSpec> {
    let c = contract();
    let o = as_object(
        raw,
        "crop_embed",
        &["model", "size", "batch", "crop_recipe", "fill"],
    )?;
    let default_recipe = Json::Str(c.plan.crop_recipes[0].clone());
    let default_fill = Json::Int(c.plan.crop_fill_default.to_string());
    Ok(CropEmbedSpec {
        model: string(
            need(o, "model", "crop_embed.model")?,
            "crop_embed.model",
            None,
        )?,
        size: int(
            need(o, "size", "crop_embed.size")?,
            "crop_embed.size",
            16,
            4096,
        )?,
        batch: int(
            need(o, "batch", "crop_embed.batch")?,
            "crop_embed.batch",
            1,
            1024,
        )?,
        crop_recipe: string(
            or(o, "crop_recipe", &default_recipe),
            "crop_embed.crop_recipe",
            Some(&c.plan.crop_recipes),
        )?,
        fill: int(or(o, "fill", &default_fill), "crop_embed.fill", 0, 255)?,
    })
}

const FACE_FIELDS: [&str; 11] = [
    "detector",
    "input_size",
    "recogniser",
    "batch",
    "score_min",
    "nms",
    "max_faces",
    "coarse",
    "tile_side",
    "overlap",
    "regions",
];

/// `faces.regions`: a list of at most [`MAX_FACE_REGIONS`] boxes, each four fractions with
/// `x1 < x2` and `y1 < y2`.
fn face_regions(raw: &Json) -> Parsed<Vec<[f64; 4]>> {
    let name = "faces.regions";
    let Json::List(items) = raw else {
        return Err(bad(name));
    };
    if items.len() > MAX_FACE_REGIONS {
        return Err(bad(name));
    }
    items
        .iter()
        .map(|item| {
            let Json::List(values) = item else {
                return Err(bad(name));
            };
            let [a, b, c, d] = values.as_slice() else {
                return Err(bad(name));
            };
            let r = [
                float(a, name, 0.0, 1.0)?,
                float(b, name, 0.0, 1.0)?,
                float(c, name, 0.0, 1.0)?,
                float(d, name, 0.0, 1.0)?,
            ];
            if r[2] <= r[0] || r[3] <= r[1] {
                return Err(bad(name));
            }
            Ok(r)
        })
        .collect()
}

fn faces(raw: &Json) -> Parsed<FaceSpec> {
    let f = as_object(raw, "faces", &FACE_FIELDS)?;
    let zero = Json::Int("0".into());
    let net = int(
        need(f, "input_size", "faces.input_size")?,
        "faces.input_size",
        32,
        4096,
    )?;
    if net % 32 != 0 {
        return Err(bad("faces.input_size"));
    }
    let coarse = int(or(f, "coarse", &zero), "faces.coarse", 0, i64::from(net))?;
    if coarse != 0 && coarse < 32 {
        return Err(bad("faces.coarse"));
    }
    Ok(FaceSpec {
        detector: string(
            need(f, "detector", "faces.detector")?,
            "faces.detector",
            None,
        )?,
        input_size: net,
        recogniser: string(
            need(f, "recogniser", "faces.recogniser")?,
            "faces.recogniser",
            None,
        )?,
        batch: int(need(f, "batch", "faces.batch")?, "faces.batch", 1, 1024)?,
        score_min: float(
            need(f, "score_min", "faces.score_min")?,
            "faces.score_min",
            0.0,
            1.0,
        )?,
        nms: float(need(f, "nms", "faces.nms")?, "faces.nms", 0.0, 1.0)?,
        max_faces: int(
            need(f, "max_faces", "faces.max_faces")?,
            "faces.max_faces",
            1,
            100_000,
        )?,
        coarse,
        tile_side: int(or(f, "tile_side", &zero), "faces.tile_side", 0, 65_535)?,
        overlap: int(
            or(f, "overlap", &zero),
            "faces.overlap",
            0,
            i64::from(net) - 1,
        )?,
        regions: get(f, "regions")
            .map(face_regions)
            .transpose()?
            .unwrap_or_default(),
    })
}

const OCR_FIELDS: [&str; 13] = [
    "detector",
    "recogniser",
    "batch",
    "max_lines",
    "det_side",
    "det_limit",
    "det_max_side",
    "det_antialias",
    "thresh",
    "box_thresh",
    "unclip_ratio",
    "taps",
    "line_reader",
];

fn ocr(raw: &Json) -> Parsed<OcrSpec> {
    let c = contract();
    let o = as_object(raw, "ocr", &OCR_FIELDS)?;
    let det_antialias = match get(o, "det_antialias") {
        None => false,
        Some(Json::Bool(b)) => *b,
        Some(_) => return Err(bad("ocr.det_antialias")),
    };
    let default_limit = Json::Str("max".into());
    let default_max_side = Json::Int(c.plan.ocr_max_det_side.to_string());
    let one = Json::Int("1".into());
    let thresh = Json::Float(0.2);
    let box_thresh = Json::Float(0.45);
    let unclip = Json::Float(1.4);
    Ok(OcrSpec {
        detector: string(need(o, "detector", "ocr.detector")?, "ocr.detector", None)?,
        recogniser: string(
            need(o, "recogniser", "ocr.recogniser")?,
            "ocr.recogniser",
            None,
        )?,
        batch: int(
            need(o, "batch", "ocr.batch")?,
            "ocr.batch",
            1,
            c.plan.ocr_max_batch,
        )?,
        max_lines: int(
            need(o, "max_lines", "ocr.max_lines")?,
            "ocr.max_lines",
            1,
            10_000,
        )?,
        det_side: int(
            need(o, "det_side", "ocr.det_side")?,
            "ocr.det_side",
            32,
            4096,
        )?,
        det_limit: string(
            or(o, "det_limit", &default_limit),
            "ocr.det_limit",
            Some(&c.plan.ocr_det_limits),
        )?,
        det_max_side: int(
            or(o, "det_max_side", &default_max_side),
            "ocr.det_max_side",
            32,
            c.plan.ocr_max_det_side,
        )?,
        det_antialias,
        thresh: float(or(o, "thresh", &thresh), "ocr.thresh", 0.0, 1.0)?,
        box_thresh: float(or(o, "box_thresh", &box_thresh), "ocr.box_thresh", 0.0, 1.0)?,
        unclip_ratio: float(
            or(o, "unclip_ratio", &unclip),
            "ocr.unclip_ratio",
            0.0,
            10.0,
        )?,
        taps: int(or(o, "taps", &one), "ocr.taps", 1, 8)?,
        line_reader: get(o, "line_reader").map(line_reader::parse).transpose()?,
    })
}

fn class_ids(raw: &Json, name: &str) -> Parsed<Vec<u32>> {
    let Json::List(items) = raw else {
        return Err(bad(name));
    };
    items.iter().map(|v| int(v, name, 0, 1_000_000)).collect()
}

fn renditions(items: &[Json]) -> Parsed<Vec<RenditionSpec>> {
    let c = contract();
    let field = &c.derivatives.field;
    let [side_lo, side_hi] = c.derivatives.side_range;
    let default_quality = Json::Int(c.derivatives.default_quality.to_string());
    let default_format = Json::Str(c.derivatives.formats[0].clone());
    let mut specs: Vec<RenditionSpec> = Vec::new();
    for (i, entry) in items.iter().enumerate() {
        let at = format!("{field}[{i}]");
        let r = as_object(entry, &at, &["name", "side", "quality", "format"])?;
        let name = string(
            need(r, "name", &format!("{at}.name"))?,
            &format!("{at}.name"),
            None,
        )?;
        if specs.iter().any(|s| s.name == name) {
            return Err(bad(&format!("{at}.name")));
        }
        specs.push(RenditionSpec {
            name,
            side: int(
                need(r, "side", &format!("{at}.side"))?,
                &format!("{at}.side"),
                side_lo,
                side_hi,
            )?,
            quality: int(
                or(r, "quality", &default_quality),
                &format!("{at}.quality"),
                1,
                100,
            )?,
            format: string(
                or(r, "format", &default_format),
                &format!("{at}.format"),
                Some(&c.derivatives.formats),
            )?,
        });
    }
    Ok(specs)
}

/// `work` is true when there is something to make without a model: `derived` cuts or thumbnails,
/// or renditions in the plan itself.
fn branches(raw: &Json, work: bool) -> Parsed<Vec<String>> {
    let vocabulary = &contract().branches;
    let Json::List(items) = raw else {
        return Err(bad("branches"));
    };
    if items.is_empty() && !work {
        return Err(PlanError::new(fault::EMPTY_PLAN, ""));
    }
    let mut names: Vec<&str> = Vec::with_capacity(items.len());
    for item in items {
        match item {
            Json::Str(s) if vocabulary.contains(s) => names.push(s),
            other => return Err(PlanError::new(fault::UNKNOWN_BRANCH, other.text())),
        }
    }
    for name in &names {
        if names.iter().filter(|n| *n == name).count() > 1 {
            return Err(PlanError::new(fault::DUPLICATE_BRANCH, *name));
        }
    }
    Ok(vocabulary
        .iter()
        .filter(|b| names.contains(&b.as_str()))
        .cloned()
        .collect())
}

/// A branch's settings object comes with the branch and only with it.
fn check_settings(plan: &EnginePlan, branch: &str, present: bool, name: &str) -> Parsed<()> {
    match (plan.runs(branch), present) {
        (true, false) => Err(PlanError::new(fault::MISSING_FIELD, name)),
        (false, true) => Err(bad(name)),
        _ => Ok(()),
    }
}

/// The later detectors come with `detect`, each model is served once, and a plan with no branch
/// (valid with `derived` work or plan renditions only) holds no detector settings.
fn check_detectors(plan: &EnginePlan) -> Parsed<()> {
    if !plan.more_detectors.is_empty() && !plan.runs("detect") {
        return Err(bad("more_detectors"));
    }
    let mut seen: Vec<&str> = plan.detector.iter().map(|d| d.model.as_str()).collect();
    for (i, extra) in plan.more_detectors.iter().enumerate() {
        if seen.contains(&extra.model.as_str()) {
            return Err(bad(&format!("more_detectors[{i}].model")));
        }
        seen.push(&extra.model);
        if extra.embed_classes.is_some() && !plan.runs("embed_crops") {
            return Err(bad(&format!("more_detectors[{i}].embed_classes")));
        }
    }
    if plan.branches.is_empty() && plan.detector.is_some() {
        return Err(bad("detector"));
    }
    Ok(())
}

fn check_dependencies(plan: &EnginePlan, has_boxes: bool) -> Parsed<()> {
    let runs = |b: &str| plan.runs(b);
    let inline = plan.crops == Crops::Inline;
    if has_boxes && runs("detect") {
        return Err(PlanError::new(fault::BOXES_WITH_DETECT, ""));
    }
    if runs("region") && !has_boxes {
        return Err(PlanError::new(fault::REGION_DETECTOR_NEEDS_BOXES, ""));
    }
    if has_boxes && !(runs("embed_crops") || runs("region") || inline) {
        return Err(PlanError::new(fault::UNUSED_BOXES, ""));
    }
    let rects = runs("detect") || has_boxes;
    if (runs("embed_crops") || inline) && !rects {
        return Err(PlanError::new(fault::MISSING_DEPENDENCY, "detect"));
    }
    if runs("face_embed") && !runs("faces") {
        return Err(PlanError::new(fault::MISSING_DEPENDENCY, "faces"));
    }
    check_settings(plan, "faces", plan.faces.is_some(), "faces")?;
    check_settings(plan, "ocr", plan.ocr.is_some(), "ocr")?;
    if runs("detect") && plan.detector.is_none() {
        return Err(PlanError::new(fault::MISSING_FIELD, "detector"));
    }
    check_settings(plan, "embed_frame", plan.embed.is_some(), "embed")?;
    check_settings(plan, "embed_crops", plan.crop_embed.is_some(), "crop_embed")?;
    check_settings(
        plan,
        "region",
        plan.region_detector.is_some(),
        "region_detector",
    )?;
    check_detectors(plan)?;
    if plan.embed_classes.is_some() && (!runs("embed_crops") || has_boxes) {
        return Err(bad("embed_classes"));
    }
    for name in plan.if_detected.keys() {
        if !contract().plan.conditional_branches.contains(name) || !runs(name) {
            return Err(PlanError::new(fault::CONDITION_ON_UNCONDITIONAL, name));
        }
        if !runs("detect") {
            return Err(PlanError::new(fault::MISSING_DEPENDENCY, "detect"));
        }
    }
    Ok(())
}

const TOP_FIELDS: [&str; 13] = [
    "version",
    "branches",
    "detector",
    "embed",
    "crop_embed",
    "embed_classes",
    "if_detected",
    "faces",
    "ocr",
    "crops",
    "derivatives",
    "more_detectors",
    "region_detector",
];

/// The plan in `text` exactly as written, or the fault. `has_boxes` says whether the request
/// carries the `boxes` input: stored boxes stand in for the detector and so exclude `detect`.
/// `derived_work` says whether the request's `derived` input asks for cuts or thumbnails: only then,
/// or when the plan itself names `derivatives`, is a plan with no branch valid (the engine decodes
/// the photo and writes or renders, with no model call).
///
/// # Errors
///
/// The text is not valid JSON, or breaks a plan rule: version, fields, branch vocabulary, per-branch settings, dependencies, or boxes use. The error names the fault and the field.
pub fn parse_plan(text: &[u8], has_boxes: bool, derived_work: bool) -> Parsed<EnginePlan> {
    let c = contract();
    let document = parse(text).map_err(|e| PlanError::new(fault::BAD_JSON, e.to_string()))?;
    let body = as_object(&document, "plan", &TOP_FIELDS)?;
    let version = get(body, "version");
    if version
        .and_then(|v| v.int_in(c.model.protocol_version, c.model.protocol_version))
        .is_none()
    {
        let shown = version.map_or_else(|| Json::Null.repr(), Json::repr);
        return Err(PlanError::new(fault::BAD_VERSION, shown));
    }
    let plan_renditions =
        matches!(get(body, &c.derivatives.field), Some(Json::List(l)) if !l.is_empty());
    let branch_list = branches(
        need(body, "branches", "branches")?,
        derived_work || plan_renditions,
    )?;
    let default_crops = Json::Str("none".into());
    let crops = string(
        or(body, "crops", &default_crops),
        "crops",
        Some(&c.plan.crops_modes),
    )?;
    let raw_classes = get(body, "embed_classes").filter(|v| **v != Json::Null);
    let empty_object = Json::Object(Vec::new());
    let Json::Object(conditions) = or(body, "if_detected", &empty_object) else {
        return Err(bad("if_detected"));
    };
    let empty_list = Json::List(Vec::new());
    let Json::List(rendition_list) = or(body, &c.derivatives.field, &empty_list) else {
        return Err(bad(&c.derivatives.field));
    };
    let plan = EnginePlan {
        version: u32::try_from(c.model.protocol_version).unwrap_or(1),
        branches: branch_list,
        crops: if crops == "inline" {
            Crops::Inline
        } else {
            Crops::None
        },
        detector: get(body, "detector").map(detector).transpose()?,
        embed: get(body, "embed").map(embed).transpose()?,
        crop_embed: get(body, "crop_embed").map(crop_embed).transpose()?,
        embed_classes: raw_classes
            .map(|raw| class_ids(raw, "embed_classes").map(|ids| ids.into_iter().collect()))
            .transpose()?,
        if_detected: conditions
            .iter()
            .map(|(k, v)| class_ids(v, &format!("if_detected.{k}")).map(|ids| (k.clone(), ids)))
            .collect::<Parsed<_>>()?,
        faces: get(body, "faces").map(faces).transpose()?,
        ocr: get(body, "ocr").map(ocr).transpose()?,
        derivatives: renditions(rendition_list)?,
        more_detectors: get(body, "more_detectors")
            .map(more_detectors)
            .transpose()?
            .unwrap_or_default(),
        region_detector: get(body, "region_detector")
            .map(region_detector)
            .transpose()?,
    };
    check_dependencies(&plan, has_boxes)?;
    Ok(plan)
}
