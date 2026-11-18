//! The rectangles round 2 cuts from (`Photo.rects` and `Photo.classes` of the Python engine): the
//! detector's answer or, when the request carries `boxes`, the product's stored boxes
//! (`_branches`: `photo.rects = stored_box_rects(...)`), scaled from normalised coordinates of the
//! oriented frame, rounded half to even, cut to the frame and at least one pixel wide and high
//! ([`crate::geometry::stored_box_rects`]), in the request's order. Stored boxes carry no classes
//! (so no `embed_classes`, which the plan refuses beside `boxes`); a plan that cuts crops from them
//! also gets the blur sums of the frame and of each given box.

use super::{Stop, engine};
use crate::branches::detect::{self, Detected};
use crate::geometry::stored_box_rects;

/// The blur sums' rectangles (`detect::blur_rects`): the summed ones, and each detection's
/// clamped rectangle or `None`.
pub type BlurRects = (Vec<[i64; 4]>, Vec<Option<[i64; 4]>>);

/// The rectangles round 2 cuts from, and where they came from.
pub struct Cut {
    /// Frame rectangles `x1, y1, x2, y2` (the last two exclusive), in order.
    pub rects: Vec<[i64; 4]>,
    /// The detector's class of each rectangle, in the class ids of the detector that gave it;
    /// `None` for stored boxes.
    pub classes: Option<Vec<i32>>,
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
    /// one's in plan order (the order of `det_boxes`), with their classes, sources and blur
    /// rectangles.
    pub fn detected(found: &Detected, (w, h): (u32, u32)) -> Self {
        let parts = found.parts();
        let detections: Vec<&detect::Detections> = parts.iter().map(|(_, d)| *d).collect();
        Self {
            rects: detections.iter().flat_map(|d| d.rects.clone()).collect(),
            classes: Some(detections.iter().flat_map(|d| d.classes.clone()).collect()),
            sources: parts
                .iter()
                .flat_map(|(i, d)| std::iter::repeat_n(*i, d.rects.len()))
                .collect(),
            main: found.main.rects.len(),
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
            sources: Vec::new(),
            main: 0,
            blur,
        })
    }
}
