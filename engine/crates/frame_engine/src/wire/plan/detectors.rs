//! The detector settings objects of the plan: the main `detector`, the later `more_detectors`, the
//! `region_detector` of the branch `region`, the `pose` model of the branch `pose` and the `obb`
//! model of the branch `obb`, and their parsers (one concern, the models that find boxes; the
//! order of the checks inside each is the Python constructor's).

use std::collections::BTreeSet;

use serde::Serialize;

use super::suppression::{self, SuppressionSpec};
use super::{
    Object, Parsed, PlanError, as_object, bad, class_ids, fault, float, get, int, need, string,
};
use crate::wire::contract::contract;
use crate::wire::json::Json;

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

/// The key-point model the branch `pose` runs on the whole photo: its own letterbox, rows of a box,
/// a score, a class and the box's key points.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct PoseSpec {
    /// Pose model name on the model server.
    pub model: String,
    /// Side of the square network input, pixels.
    pub input_size: u32,
    /// Letterbox padding value, 0 to 255.
    pub letterbox_fill: u32,
    /// What the call asks the model's suppression to use; absent is the model's own.
    #[serde(skip_serializing_if = "suppression::absent")]
    pub suppression: Option<SuppressionSpec>,
}

/// The oriented-box model the branch `obb` runs on the whole photo: its own letterbox, rows of a
/// rotated box, a score and a class.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ObbSpec {
    /// Oriented-box model name on the model server.
    pub model: String,
    /// Side of the square network input, pixels.
    pub input_size: u32,
    /// Letterbox padding value, 0 to 255.
    pub letterbox_fill: u32,
    /// What the call asks the model's suppression to use; absent is the model's own. `iou` and
    /// `agnostic` are taken only by a head with a suppression of its own; a one-row-per-object
    /// head refuses the call, which ends the branch `model_error`.
    #[serde(skip_serializing_if = "suppression::absent")]
    pub suppression: Option<SuppressionSpec>,
}

pub(super) fn detector(raw: &Json) -> Parsed<DetectorSpec> {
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

/// The fields of a model of its own on the whole photo (`pose`, `obb`).
const WHOLE_FRAME_FIELDS: [&str; 4] = ["model", "input_size", "letterbox_fill", "suppression"];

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

pub(super) fn more_detectors(raw: &Json) -> Parsed<Vec<ExtraDetectorSpec>> {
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

pub(super) fn region_detector(raw: &Json) -> Parsed<RegionDetectorSpec> {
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

/// The settings of a model of its own on the whole photo, checked in the order written.
fn whole_frame(raw: &Json, at: &str) -> Parsed<(String, u32, u32, Option<SuppressionSpec>)> {
    let o = as_object(raw, at, &WHOLE_FRAME_FIELDS)?;
    let (model, input_size, letterbox_fill) = detector_fields(o, at)?;
    Ok((
        model,
        input_size,
        letterbox_fill,
        suppression::parse(o, at)?,
    ))
}

pub(super) fn pose(raw: &Json) -> Parsed<PoseSpec> {
    let (model, input_size, letterbox_fill, suppression) = whole_frame(raw, "pose")?;
    Ok(PoseSpec {
        model,
        input_size,
        letterbox_fill,
        suppression,
    })
}

pub(super) fn obb(raw: &Json) -> Parsed<ObbSpec> {
    let (model, input_size, letterbox_fill, suppression) = whole_frame(raw, "obb")?;
    Ok(ObbSpec {
        model,
        input_size,
        letterbox_fill,
        suppression,
    })
}
