//! The `expressions` settings object of the plan (`ExpressionSpec` of
//! `src/domain/frame_engine_faces.py`): the face landmarker, the blendshape model, the faces per
//! landmarker call, the smallest face judged, and the optional `given` faces of a backfill (stored
//! faces judged again with no detector run). The order of the checks is the Python constructor's.

use serde::Serialize;

use super::{Object, Parsed, as_object, bad, get, int, need, or, string};
use crate::wire::json::Json;

/// The most `expressions.given` faces a plan names.
pub const MAX_GIVEN_FACES: usize = 512;

/// The largest coordinate of a given face, photo pixels.
pub const MAX_GIVEN_PIXEL: f64 = 1_000_000.0;

/// A stored face the branch judges in `given` mode: its box and, when the detector found it, its
/// five points, in the photo's pixels (the units of `face_boxes` and `face_landmarks`).
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct GivenFace {
    /// `x1, y1, x2, y2`, with `x1 < x2` and `y1 < y2`.
    #[serde(rename = "box")]
    pub bbox: [f64; 4],
    /// The detector's five points, `x, y` each; absent for a face a person drew, which is not
    /// judged.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub landmarks: Option<[f64; 10]>,
}

/// The `expressions` branch: per face, the eyes-closed and smile scores of the Face Landmarker's
/// two models.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ExpressionSpec {
    /// The landmarker model (`facemesh_v2`).
    pub landmarker: String,
    /// The blendshape model (`blendshape_v2`).
    pub blendshapes: String,
    /// Face crops sent per landmarker call.
    pub batch: u32,
    /// A face whose box is narrower or lower than this, photo pixels, is not judged.
    pub min_side_px: u32,
    /// The faces to judge in place of the `faces` branch's (backfill mode); `None` in ingest mode.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub given: Option<Vec<GivenFace>>,
}

const FIELDS: [&str; 5] = ["landmarker", "blendshapes", "batch", "min_side_px", "given"];

/// Faces per landmarker call when the plan names none.
pub const DEFAULT_BATCH: u32 = 16;

/// The smallest face judged when the plan names none: R5's smallest face (plan 17 section 3.1).
pub const DEFAULT_MIN_SIDE_PX: u32 = 64;

/// `count` numbers in `0..=MAX_GIVEN_PIXEL`, or `None`.
fn pixels<const N: usize>(raw: &Json) -> Option<[f64; N]> {
    let Json::List(items) = raw else {
        return None;
    };
    let values: Vec<f64> = items
        .iter()
        .map(|v| v.number_in(0.0, MAX_GIVEN_PIXEL))
        .collect::<Option<_>>()?;
    values.try_into().ok()
}

fn given_face(raw: &Json) -> Option<GivenFace> {
    let Json::Object(pairs) = raw else {
        return None;
    };
    if pairs.iter().any(|(k, _)| k != "box" && k != "landmarks") {
        return None;
    }
    let bbox: [f64; 4] = pixels(get(pairs, "box")?)?;
    if bbox[2] <= bbox[0] || bbox[3] <= bbox[1] {
        return None;
    }
    let landmarks = match get(pairs, "landmarks") {
        None => None,
        Some(l) => Some(pixels::<10>(l)?),
    };
    Some(GivenFace { bbox, landmarks })
}

/// `expressions.given`: at most [`MAX_GIVEN_FACES`] objects, each a `box` of four pixels with
/// `x1 < x2` and `y1 < y2` and an optional `landmarks` of ten; anything else refuses the field.
fn given(raw: &Json) -> Parsed<Vec<GivenFace>> {
    let name = "expressions.given";
    let Json::List(items) = raw else {
        return Err(bad(name));
    };
    if items.len() > MAX_GIVEN_FACES {
        return Err(bad(name));
    }
    items
        .iter()
        .map(|item| given_face(item).ok_or_else(|| bad(name)))
        .collect()
}

pub(super) fn expressions(raw: &Json) -> Parsed<ExpressionSpec> {
    let e: Object<'_> = as_object(raw, "expressions", &FIELDS)?;
    let batch = Json::Int(DEFAULT_BATCH.to_string());
    let min_side = Json::Int(DEFAULT_MIN_SIDE_PX.to_string());
    Ok(ExpressionSpec {
        landmarker: string(
            need(e, "landmarker", "expressions.landmarker")?,
            "expressions.landmarker",
            None,
        )?,
        blendshapes: string(
            need(e, "blendshapes", "expressions.blendshapes")?,
            "expressions.blendshapes",
            None,
        )?,
        batch: int(or(e, "batch", &batch), "expressions.batch", 1, 1024)?,
        min_side_px: int(
            or(e, "min_side_px", &min_side),
            "expressions.min_side_px",
            0,
            65_535,
        )?,
        given: get(e, "given").map(given).transpose()?,
    })
}
