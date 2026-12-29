//! The optional `suppression` object of a detector on the plan wire: the score floor, overlap
//! threshold, class rule and row limit a call asks for in place of the model's own (the plan cases
//! pin the bounds with `src/domain/suppression.py`). Every field is optional; a missing one is the
//! model's own value.

use serde::Serialize;

use super::{Json, Parsed, as_object, bad, contract, float, get, int};

/// What a detector's call asks the suppression to use.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize)]
pub struct SuppressionSpec {
    /// Rows score strictly above this, 0 to 1.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub conf: Option<f64>,
    /// A box is dropped when a better one overlaps it above this, 0 to 1.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub iou: Option<f64>,
    /// `true`: classes share one set of boxes; `false`: each class suppresses alone.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub agnostic: Option<bool>,
    /// Rows kept at most, from 1 to the contract's `suppression_max_det`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_det: Option<u32>,
}

/// Whether a detector's `suppression` is left out of the plan Rust writes back: none given, or an
/// object that asks for nothing (Python writes neither).
#[expect(
    clippy::ref_option,
    reason = "serde's `skip_serializing_if` hands the field by reference"
)]
pub(super) fn absent(spec: &Option<SuppressionSpec>) -> bool {
    spec.as_ref().is_none_or(SuppressionSpec::is_empty)
}

impl SuppressionSpec {
    /// Whether the call asks for nothing (every field the model's own).
    pub fn is_empty(&self) -> bool {
        *self == Self::default()
    }
}

const FIELDS: [&str; 4] = ["conf", "iou", "agnostic", "max_det"];

/// The `suppression` of the detector at `at` (`detector`, `more_detectors[0]`, `region_detector`,
/// `pose`, `obb`),
/// when it names one.
pub(super) fn parse(object: &[(String, Json)], at: &str) -> Parsed<Option<SuppressionSpec>> {
    let name = format!("{at}.suppression");
    let Some(raw) = get(object, "suppression") else {
        return Ok(None);
    };
    let s = as_object(raw, &name, &FIELDS)?;
    let field = |key: &str| format!("{name}.{key}");
    let mut spec = SuppressionSpec::default();
    if let Some(v) = get(s, "conf") {
        spec.conf = Some(float(v, &field("conf"), 0.0, 1.0)?);
    }
    if let Some(v) = get(s, "iou") {
        spec.iou = Some(float(v, &field("iou"), 0.0, 1.0)?);
    }
    if let Some(v) = get(s, "agnostic") {
        let Json::Bool(flag) = v else {
            return Err(bad(&field("agnostic")));
        };
        spec.agnostic = Some(*flag);
    }
    if let Some(v) = get(s, "max_det") {
        spec.max_det = Some(int(
            v,
            &field("max_det"),
            1,
            contract().plan.suppression_max_det,
        )?);
    }
    Ok(Some(spec))
}
