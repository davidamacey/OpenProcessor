//! What the stub answers for number plates: one low in every box the plan searches, found and kept by
//! the engine's own rules, all of them read.

use crate::branches::detect::Detections;
use crate::branches::plates::{Detected, PlatesAnswer, keep, search_boxes};
use crate::branches::region::Found;
use crate::photo::cut::plain_boxes;
use crate::wire::EnginePlan;
use crate::wire::branch_status::BranchState;

/// The plate, in 0 to 1 of the box it is on.
const PLATE: [f64; 4] = [0.3, 0.7, 0.7, 0.9];

/// The plates of a photo whose main detector found `detections`; `None` for a plan without plates.
pub(super) fn plates(
    plan: &EnginePlan,
    detections: Option<&Detections>,
    frame: (u32, u32),
) -> Option<PlatesAnswer> {
    let spec = plan.plates.as_ref()?;
    let boxes = detections.map_or_else(Vec::new, |d| plain_boxes(None, &d.frame_boxes(), frame));
    let detected = detections.map(|d| Detected {
        classes: &d.classes,
        scores: &d.scores,
        boxes: &boxes,
    });
    let areas = match search_boxes(spec, detected) {
        Ok(areas) => areas,
        Err(state) => return Some(PlatesAnswer::none(state)),
    };
    let one = Found {
        boxes: vec![PLATE],
        scores: vec![0.9],
        classes: vec![0],
    };
    let mut rows = keep(&areas, &vec![one; areas.len()], &spec.rules);
    for (at, row) in rows.iter_mut().enumerate() {
        (row.text, row.text_score) = (format!("STUB{at}"), 0.75);
    }
    Some(PlatesAnswer {
        rows,
        state: BranchState::Ok,
    })
}
