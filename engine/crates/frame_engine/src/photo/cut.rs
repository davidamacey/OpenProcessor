//! The rectangles round 2 cuts from (`Photo.rects` and `Photo.classes` of the Python engine): the
//! detector's answer or, when the request carries `boxes`, the product's stored boxes
//! (`_branches`: `photo.rects = stored_box_rects(...)`), scaled from normalised coordinates of the
//! oriented frame, rounded half to even, cut to the frame and at least one pixel wide and high
//! ([`crate::geometry::stored_box_rects`]), in the request's order. Stored boxes carry no classes
//! (so no `embed_classes`, which the plan refuses beside `boxes`); a plan that cuts crops from them
//! also gets the blur sums of the frame and of each given box.

use super::{Stop, engine};
use crate::branches::detect::{self, Detected, Detections};
use crate::geometry::stored_box_rects;

/// The blur sums' rectangles (`detect::blur_rects`): the summed ones, and each detection's
/// clamped rectangle or `None`.
pub type BlurRects = (Vec<[i64; 4]>, Vec<Option<[i64; 4]>>);

/// The boxes of the branches that find their own on the whole photo, in the order of the crop list:
/// `pose`, then `obb`.
pub type OwnBoxes<'a> = [Option<&'a Detections>; 2];

/// The rectangles round 2 cuts from, and where they came from.
pub struct Cut {
    /// Frame rectangles `x1, y1, x2, y2` (the last two exclusive), in order.
    pub rects: Vec<[i64; 4]>,
    /// The detector's class of each rectangle, in the class ids of the detector that gave it;
    /// `None` for stored boxes.
    pub classes: Option<Vec<i32>>,
    /// The detector's score of each rectangle; empty for stored boxes.
    pub scores: Vec<f32>,
    /// The float frame box of each rectangle, before rounding (what the crop is named by); empty
    /// for stored boxes.
    pub frame_boxes: Vec<[f64; 4]>,
    /// The index in the plan of the detector that gave each rectangle (0 is the main one); empty
    /// for stored boxes.
    pub sources: Vec<usize>,
    /// How many leading rectangles the main detector gave.
    main: usize,
    /// The blur sums' rectangles of the frame and of each rectangle (`detect::blur_rects`).
    pub blur: Option<BlurRects>,
}

impl Cut {
    /// The rectangles of every detector that answered, the main detector's first, then each later
    /// one's in plan order (the order of `det_boxes`), then the pose model's and the oriented-box
    /// model's when the plan runs them (a source each, after the later detectors: they have no
    /// `embed_classes`, so every box they keep gets a crop vector), with their classes, sources
    /// and blur rectangles. A plan with no detector (`found` is `None`) cuts from their boxes
    /// alone.
    pub fn detected(found: Option<&Detected>, own: OwnBoxes<'_>, (w, h): (u32, u32)) -> Self {
        let mut parts = found.map_or_else(Vec::new, Detected::parts);
        let first_own = found.map_or(0, |f| f.later.len()) + 1;
        parts.extend(
            own.into_iter()
                .enumerate()
                .filter_map(|(i, d)| d.map(|d| (first_own + i, d))),
        );
        let detections: Vec<&Detections> = parts.iter().map(|(_, d)| *d).collect();
        Self {
            rects: detections.iter().flat_map(|d| d.rects.clone()).collect(),
            classes: Some(detections.iter().flat_map(|d| d.classes.clone()).collect()),
            scores: detections.iter().flat_map(|d| d.scores.clone()).collect(),
            frame_boxes: detections.iter().flat_map(|d| d.frame_boxes()).collect(),
            sources: parts
                .iter()
                .flat_map(|(i, d)| std::iter::repeat_n(*i, d.rects.len()))
                .collect(),
            main: found.map_or(0, |f| f.main.rects.len()),
            blur: Some(detect::blur_rects_of(&detections, w, h)),
        }
    }

    /// The main detector's classes: what an `if_detected` condition is checked against (the plan
    /// names the main detector's class ids).
    pub fn main_classes(&self) -> Option<&[i32]> {
        self.classes
            .as_deref()
            .map(|c| &c[..self.main.min(c.len())])
    }

    /// The stored boxes' rectangles, with the blur rectangles of the frame and of each box when
    /// `with_blur` (the plan runs `embed_crops` or has `crops: inline`).
    ///
    /// # Errors
    ///
    /// A coordinate that is not a finite number fails the photo, as Python's `round` raises on it.
    pub fn stored(boxes: &[[f64; 4]], (w, h): (u32, u32), with_blur: bool) -> Result<Self, Stop> {
        if boxes.iter().flatten().any(|v| !v.is_finite()) {
            return Err(engine(
                "stored boxes hold a coordinate that is not a finite number",
            ));
        }
        let rects = stored_box_rects(boxes, i64::from(w), i64::from(h));
        let blur = with_blur.then(|| detect::blur_rects_given(&rects, w, h));
        Ok(Self {
            rects,
            classes: None,
            scores: Vec::new(),
            frame_boxes: Vec::new(),
            sources: Vec::new(),
            main: 0,
            blur,
        })
    }
}

/// The normalised box each plain crop is named by: the request's stored boxes as given, else each
/// detection's float frame box over the frame size, clamped to 0 to 1 (`bbox_norm` of
/// `src/services/detection/geometry.py`; not the cut's integer rectangle, which the product never
/// stores), in the detections' order.
pub fn plain_boxes(
    stored: Option<&[[f64; 4]]>,
    frame_boxes: &[[f64; 4]],
    (w, h): (u32, u32),
) -> Vec<[f64; 4]> {
    if let Some(boxes) = stored {
        return boxes.to_vec();
    }
    let (w, h) = (f64::from(w.max(1)), f64::from(h.max(1)));
    let unit = |v: f64, size: f64| (v / size).clamp(0.0, 1.0);
    frame_boxes
        .iter()
        .map(|[x1, y1, x2, y2]| [unit(*x1, w), unit(*y1, h), unit(*x2, w), unit(*y2, h)])
        .collect()
}

/// A value rounded to six decimals, as Python's `round(v, 6)` does.
fn round6(v: f64) -> f64 {
    format!("{v:.6}").parse().unwrap_or(v)
}

/// One axis of a box in pixels, clamped to the frame and at least one pixel wide when the box has
/// any width (`_pixel_edge` of `src/services/curation/crop_preview.py`).
fn pixel_edge(low: f64, high: f64, size: i64) -> (i64, i64) {
    let start = ((low * size as f64) as i64).clamp(0, size - 1);
    let end = ((high * size as f64) as i64).min(size).max(start + 1);
    (start, end)
}

/// The rectangle a variant cut is made from: the normalised `bbox` in pixels of a `w x h` frame
/// grown by `pad` of its own width and height on every side (rounded half to even), clamped to
/// the frame (`padded_pixel_box` of `crop_preview.py`). A box inside 0 to 1 always keeps one
/// pixel.
pub fn variant_rect(bbox: [f64; 4], pad: f64, (w, h): (u32, u32)) -> [i64; 4] {
    let [x1, y1, x2, y2] = bbox.map(round6);
    let (w, h) = (i64::from(w), i64::from(h));
    let ((bx1, bx2), (by1, by2)) = (pixel_edge(x1, x2, w), pixel_edge(y1, y2, h));
    let grow = |len: i64| ((len as f64 * pad).round_ties_even()) as i64;
    let (mx, my) = (grow(bx2 - bx1), grow(by2 - by1));
    [
        (bx1 - mx).max(0),
        (by1 - my).max(0),
        (bx2 + mx).min(w),
        (by2 + my).min(h),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plain_boxes_are_the_stored_boxes_or_the_rectangles_over_the_frame() {
        let frame_boxes = [[10.0, 20.0, 60.0, 80.0], [-5.0, 0.0, 120.0, 100.0]];
        assert_eq!(
            plain_boxes(None, &frame_boxes, (100, 100)),
            [[0.1, 0.2, 0.6, 0.8], [0.0, 0.0, 1.0, 1.0]]
        );
        let stored = [[0.25, 0.25, 0.5, 0.5]];
        assert_eq!(plain_boxes(Some(&stored), &frame_boxes, (100, 100)), stored);
        // a non-integer box keeps its fraction: the name is not the rounded rectangle's
        let [[x1, ..]] =
            plain_boxes(None, &[[1234.37, 567.81, 2480.22, 1990.64]], (4032, 3024))[..]
        else {
            unreachable!("one box in, one box out")
        };
        assert_eq!(x1, 1234.37 / 4032.0);
    }

    #[test]
    fn a_variant_rect_pads_by_a_share_of_the_box_and_stays_in_the_frame() {
        // 200 x 100 frame; the box is 40 x 20 px at (60, 30); pad 0.5 adds 20 x 10 each side
        assert_eq!(
            variant_rect([0.3, 0.3, 0.5, 0.5], 0.5, (200, 100)),
            [40, 20, 120, 60]
        );
        assert_eq!(
            variant_rect([0.3, 0.3, 0.5, 0.5], 0.0, (200, 100)),
            [60, 30, 100, 50]
        );
        // pad past an edge is cut at the frame
        assert_eq!(
            variant_rect([0.0, 0.0, 0.5, 0.5], 2.0, (200, 100)),
            [0, 0, 200, 100]
        );
    }

    #[test]
    fn a_box_smaller_than_a_pixel_keeps_the_pixel_it_sits_in_even_at_the_far_edge() {
        assert_eq!(
            variant_rect([0.501, 0.5, 0.502, 0.6], 0.0, (100, 100)),
            [50, 50, 51, 60]
        );
        assert_eq!(
            variant_rect([0.9999, 0.0, 1.0, 1.0], 0.0, (100, 100)),
            [99, 0, 100, 100]
        );
    }
}
