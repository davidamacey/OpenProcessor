//! `Text`: the lines of one page in reading order, under the product's score floors and the
//! request's line limit.

use op_vision_proto::limits::MAX_TEXT_LINES;
use op_vision_proto::v1beta1 as pb;
use serde::Deserialize;

use super::{Answered, MapFault, at_most, clamped_point};
use crate::front::vision::spaces::{SpacesError, defaults};

/// A line below either score is not answered.
#[derive(Debug, Clone, Copy, PartialEq, Deserialize)]
pub struct Floors {
    /// The least confidence in the line's place.
    pub min_det_score: f32,
    /// The least confidence in the text.
    pub min_rec_score: f32,
}

impl Floors {
    /// The floors `POST /ocr` applies.
    ///
    /// # Errors
    ///
    /// [`SpacesError::File`] when the embedded file cannot be read.
    pub fn shipped() -> Result<Self, SpacesError> {
        Ok(defaults()?.text_floors)
    }
}

/// The `most` lines with the highest detector scores, still in reading order.
fn strongest(lines: Vec<pb::TextLine>, most: usize) -> Vec<pb::TextLine> {
    let mut kept: Vec<(usize, pb::TextLine)> = lines.into_iter().enumerate().collect();
    kept.sort_by(|a, b| b.1.detector_score.total_cmp(&a.1.detector_score));
    kept.truncate(most);
    kept.sort_by_key(|&(at, _)| at);
    kept.into_iter().map(|(_, line)| line).collect()
}

/// The text of one page, read by `models` (detector first).
///
/// # Errors
///
/// [`MapFault`] for a missing or misshapen output.
pub fn text(
    answered: &Answered<'_>,
    spec: &pb::TextSpec,
    floors: Floors,
    models: Vec<pb::ModelRef>,
) -> Result<pb::TextResult, MapFault> {
    let quads = answered.rows::<f32, 8>("ocr_quads")?;
    let count = quads.len();
    let texts = answered.texts("ocr_texts", count)?;
    let scores = answered.list::<f32>("ocr_scores", count)?;
    let detector_scores = answered.list::<f32>("ocr_det_scores", count)?;
    let [overflow] = answered.array::<i32, 1>("ocr_overflow")?;
    let corner = |x: f32, y: f32| Some(clamped_point([x.into(), y.into()], answered.size));
    let mut lines: Vec<pb::TextLine> = quads
        .iter()
        .zip(texts)
        .zip(scores.iter().zip(detector_scores))
        .filter(|&(_, (&score, &detector))| {
            detector >= floors.min_det_score && score >= floors.min_rec_score
        })
        .map(|((q, text), (&score, &detector_score))| pb::TextLine {
            quad: Some(pb::Quad {
                top_left: corner(q[0], q[1]),
                top_right: corner(q[2], q[3]),
                bottom_right: corner(q[4], q[5]),
                bottom_left: corner(q[6], q[7]),
            }),
            text,
            score,
            detector_score,
        })
        .collect();
    let most = at_most(spec.max_lines, MAX_TEXT_LINES);
    let cut = lines.len() > most;
    if cut {
        lines = strongest(lines, most);
    }
    Ok(pb::TextResult {
        models,
        lines,
        truncated: cut || overflow > 0,
    })
}
