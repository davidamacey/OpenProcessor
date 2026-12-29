//! Number plates: where they are looked for, which finds are kept, and what of a reading is the text of
//! a plate. The rules are those of the product's plate pass (`src/domain/plate_finds.py`,
//! `src/services/detection/region_text_rules.py`), the numbers of it come with the plan.

use std::collections::BTreeSet;

use super::ocr::slots::LineRead;
use super::region::Found;
use crate::wire::branch_status::{BranchState, DEPENDENCY_FAILED};
use crate::wire::plan::{PlateRules, PlateSearch, PlateTextRules, PlatesSpec};

/// The most vehicles searched in one photo, and the most plates answered.
pub const MOST: usize = 256;

/// The whole frame as a search box.
const WHOLE: [f64; 4] = [0.0, 0.0, 1.0, 1.0];

/// One plate of the photo.
#[derive(Debug, Clone, PartialEq)]
pub struct PlateRow {
    /// Where the vehicle it was found in stands in the plan's boxes, or in the main detector's rows;
    /// `None` when the whole frame was searched.
    pub vehicle: Option<usize>,
    /// `x1, y1, x2, y2` in 0 to 1 of the frame.
    pub bbox: [f64; 4],
    /// The detector's score.
    pub score: f64,
    /// The characters read; empty when nothing could be read.
    pub text: String,
    /// The mean probability of the characters; 0 with no text.
    pub text_score: f32,
}

/// The plates of a photo.
#[derive(Debug, Clone, PartialEq)]
pub struct PlatesAnswer {
    /// Each plate, in the order of the vehicles, the best of a vehicle first.
    pub rows: Vec<PlateRow>,
    /// How the plates ended. After an error `rows` holds what was found before it.
    pub state: BranchState,
}

impl PlatesAnswer {
    /// An answer with no plate.
    pub fn none(state: BranchState) -> Self {
        Self {
            rows: Vec::new(),
            state,
        }
    }
}

/// The rows of the main detector.
#[derive(Debug, Clone, Copy)]
pub struct Detected<'a> {
    /// The class of each row.
    pub classes: &'a [i32],
    /// The score of each row.
    pub scores: &'a [f32],
    /// The box of each row, 0 to 1 of the frame.
    pub boxes: &'a [[f64; 4]],
}

/// A box plates are looked for in.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SearchBox {
    /// See [`PlateRow::vehicle`].
    pub vehicle: Option<usize>,
    /// 0 to 1 of the frame.
    pub bbox: [f64; 4],
}

fn is_of(classes: &BTreeSet<u32>, class: i32) -> bool {
    u32::try_from(class).is_ok_and(|class| classes.contains(&class))
}

/// The boxes to search.
///
/// # Errors
///
/// How the plates end without a search: the detector they wait for gave no answer (`detected` is
/// `None`), or found none of the classes they wait for.
pub fn search_boxes(
    spec: &PlatesSpec,
    detected: Option<Detected<'_>>,
) -> Result<Vec<SearchBox>, BranchState> {
    let rows = || detected.ok_or(BranchState::Error(DEPENDENCY_FAILED));
    if let Some(classes) = &spec.if_detected
        && !rows()?.classes.iter().any(|&class| is_of(classes, class))
    {
        return Err(BranchState::NotRun);
    }
    let given = |(at, bbox): (usize, &[f64; 4])| SearchBox {
        vehicle: Some(at),
        bbox: *bbox,
    };
    Ok(match &spec.inside {
        PlateSearch::WholeFrame => vec![SearchBox {
            vehicle: None,
            bbox: WHOLE,
        }],
        PlateSearch::Boxes(boxes) => boxes.iter().enumerate().map(given).collect(),
        PlateSearch::Detected(classes) => {
            let rows = rows()?;
            let mut of: Vec<(f32, SearchBox)> = rows
                .classes
                .iter()
                .zip(rows.scores)
                .zip(rows.boxes.iter().enumerate())
                .filter(|&((&class, _), _)| is_of(classes, class))
                .map(|((_, &score), row)| (score, given(row)))
                .collect();
            of.sort_by(|a, b| b.0.total_cmp(&a.0));
            of.truncate(MOST);
            of.into_iter().map(|(_, area)| area).collect()
        }
    })
}

/// A box in 0 to 1 of `area` as the same box in 0 to 1 of the frame.
fn in_frame([x1, y1, x2, y2]: [f64; 4], area: [f64; 4]) -> [f64; 4] {
    let (w, h) = (area[2] - area[0], area[3] - area[1]);
    [
        area[0] + x1 * w,
        area[1] + y1 * h,
        area[0] + x2 * w,
        area[1] + y2 * h,
    ]
}

/// Intersection over union of two boxes.
fn overlap(a: [f64; 4], b: [f64; 4]) -> f64 {
    let side = |low: usize, high: usize| (a[high].min(b[high]) - a[low].max(b[low])).max(0.0);
    let area = |r: [f64; 4]| (r[2] - r[0]) * (r[3] - r[1]);
    let inter = side(0, 2) * side(1, 3);
    let union = area(a) + area(b) - inter;
    if union > 0.0 { inter / union } else { 0.0 }
}

/// The plates of the photo, none read yet: what was `found` in each of `areas`, best first, less a
/// plate another box already gave and those over a vehicle's own limit.
pub fn keep(areas: &[SearchBox], found: &[Found], rules: &PlateRules) -> Vec<PlateRow> {
    let mut finds: Vec<(usize, PlateRow)> = areas
        .iter()
        .zip(found)
        .enumerate()
        .flat_map(|(at, (area, found))| {
            let rows = found.boxes.iter().zip(&found.scores);
            rows.map(move |(&plate, &score)| {
                let row = PlateRow {
                    vehicle: area.vehicle,
                    bbox: in_frame(plate, area.bbox),
                    score,
                    text: String::new(),
                    text_score: 0.0,
                };
                (at, row)
            })
        })
        .collect();
    finds.sort_by(|a, b| b.1.score.total_cmp(&a.1.score));
    let mut kept: Vec<(usize, PlateRow)> = Vec::new();
    for (at, row) in finds {
        let seen = kept.iter().any(|(other, held)| {
            *other != at && overlap(held.bbox, row.bbox) >= rules.duplicate_iou
        });
        let of_vehicle = kept.iter().filter(|(other, _)| *other == at).count();
        let full = row.vehicle.is_some() && of_vehicle >= rules.per_vehicle;
        if !seen && !full {
            kept.push((at, row));
        }
        if kept.len() == MOST {
            break;
        }
    }
    kept.sort_by_key(|(at, _)| *at);
    kept.into_iter().map(|(_, row)| row).collect()
}

/// The places in `rows` of the plates to read, in the order of `rows`: those high enough in a photo of
/// `height` pixels, the best where there are more than a photo's share.
pub fn to_read(rows: &[PlateRow], height: u32, rules: &PlateRules) -> Vec<usize> {
    let high = |row: &PlateRow| (row.bbox[3] - row.bbox[1]) * f64::from(height);
    let mut places: Vec<usize> = (0..rows.len())
        .filter(|&at| high(&rows[at]) >= rules.read_min_px)
        .collect();
    places.sort_by(|&a, &b| rows[b].score.total_cmp(&rows[a].score));
    places.truncate(rules.read_per_photo);
    places.sort_unstable();
    places
}

/// The text of a plate and its score, or `None` for a reading that is no plate: never a part of it.
pub fn text_of(read: &LineRead, rules: &PlateTextRules) -> Option<(String, f32)> {
    let text: String = read
        .text
        .to_uppercase()
        .chars()
        .filter(|&c| rules.allowed.contains(c))
        .collect();
    let length = text.chars().count();
    let fits = (rules.len_min..=rules.len_max).contains(&length)
        && f64::from(read.mean) >= rules.min_confidence;
    let placeholder = |word: &String| {
        *word == text || (length >= rules.placeholder_prefix_min && word.starts_with(&text))
    };
    let refused = rules.no_reading_words.contains(&text)
        || rules.placeholders.iter().any(placeholder)
        || is_run(&text, rules.run_min);
    (fits && !refused).then_some((text, read.mean))
}

/// One character repeated, or letters or digits that follow each other up or down.
fn is_run(text: &str, least: usize) -> bool {
    let bytes = text.as_bytes();
    let one_kind =
        bytes.iter().all(u8::is_ascii_digit) || bytes.iter().all(u8::is_ascii_alphabetic);
    let mut steps = bytes
        .windows(2)
        .map(|pair| i16::from(pair[1]) - i16::from(pair[0]));
    let Some(first) = steps.next() else {
        return false;
    };
    bytes.len() >= least && one_kind && (-1..=1).contains(&first) && steps.all(|s| s == first)
}

#[cfg(test)]
#[path = "plates_tests.rs"]
pub(crate) mod tests;
