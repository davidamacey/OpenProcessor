//! What the stub answers for the branches over boxes: several detectors, `pose`, `obb`, `region`
//! and `classify_crops` (see the module documentation of [`super`]).

use super::{PipelineError, Tensor};
use crate::branches::detect::{self, Detections};
use crate::geometry::letterbox_geometry;
use crate::wire::EnginePlan;
use crate::wire::plan::DetectorSpec;

/// What the stub's detectors found: the main detector's detections, and each later detector's
/// own (the same boxes under that detector's letterbox, so two detectors give two boxes each).
pub(super) struct Found {
    pub(super) main: Detections,
    pub(super) later: Vec<Detections>,
}

impl Found {
    pub(super) fn new(
        plan: &EnginePlan,
        main: Detections,
        frame: (u32, u32),
    ) -> Result<Self, PipelineError> {
        let later = plan
            .more_detectors
            .iter()
            .map(|spec| relocated(&main, frame, spec.input_size))
            .collect::<Result<_, _>>()?;
        Ok(Self { main, later })
    }

    fn parts(&self) -> Vec<&Detections> {
        std::iter::once(&self.main).chain(&self.later).collect()
    }

    /// Float frame boxes of every kept box, the main detector's first.
    pub(super) fn frame_boxes(&self) -> Vec<[f64; 4]> {
        self.parts()
            .into_iter()
            .flat_map(Detections::frame_boxes)
            .collect()
    }
}

/// The rows of `rows` whose place in `keep` is true.
fn kept<T>(rows: Vec<T>, keep: &[bool]) -> Vec<T> {
    rows.into_iter()
        .zip(keep)
        .filter_map(|(row, &keep)| keep.then_some(row))
        .collect()
}

/// `found` without the rows under the score floor the plan asks `spec` for: the engine keeps a row
/// that scores strictly above it (`keep_asked` in `models/yolo.rs`).
pub(crate) fn above_floor(found: Detections, spec: &DetectorSpec) -> Detections {
    let Some(floor) = spec.suppression.as_ref().and_then(|asked| asked.conf) else {
        return found;
    };
    let keep: Vec<bool> = found.scores.iter().map(|&s| s > floor as f32).collect();
    Detections {
        boxes: kept(found.boxes, &keep),
        scores: kept(found.scores, &keep),
        classes: kept(found.classes, &keep),
        rects: kept(found.rects, &keep),
        letterbox: found.letterbox,
    }
}

/// `main`'s boxes as a detector with another `input_size` letterboxes them.
fn relocated(
    main: &Detections,
    (w, h): (u32, u32),
    input_size: u32,
) -> Result<Detections, PipelineError> {
    let lb = letterbox_geometry(i64::from(w), i64::from(h), i64::from(input_size))
        .map_err(|e| PipelineError::Engine(format!("stub letterbox: {e}")))?;
    let canvas = |[x1, y1, x2, y2]: [i64; 4]| {
        [
            x1 as f64 * lb.scale + lb.pad_w,
            y1 as f64 * lb.scale + lb.pad_h,
            x2 as f64 * lb.scale + lb.pad_w,
            y2 as f64 * lb.scale + lb.pad_h,
        ]
        .map(|v| v as f32)
    };
    Ok(Detections {
        boxes: main.rects.iter().copied().map(canvas).collect(),
        scores: main.scores.clone(),
        classes: main.classes.clone(),
        rects: main.rects.clone(),
        letterbox: lb,
    })
}

pub(super) fn detect_tensor(name: &str, found: &Found, frame: (u32, u32)) -> Option<Tensor> {
    let later: Vec<detect::LaterResult> = found.later.iter().cloned().map(Ok).collect();
    if let Some((_, t)) = detect::outputs(&found.main, &later)
        .into_iter()
        .find(|(n, _)| *n == name)
    {
        return Some(t);
    }
    rect_tensor(
        name,
        detect::blur_rects_of(&found.parts(), frame.0, frame.1),
        frame,
    )
}

/// `blur_sums` or `box_exposure` over `(summed, clamped)` rectangles, each summed as the stub's
/// photo does; `None` for any other name.
fn rect_tensor(
    name: &str,
    (summed, clamped): (Vec<[i64; 4]>, Vec<Option<[i64; 4]>>),
    frame: (u32, u32),
) -> Option<Tensor> {
    let (pair, rows): (fn(i64) -> [i64; 2], RectRows) = match name {
        "blur_sums" => (super::sums_of, detect::blur_sums),
        "box_exposure" => (super::exposure_of, detect::box_exposure),
        _ => return None,
    };
    let pairs: Vec<[i64; 2]> = summed
        .iter()
        .map(|[x1, y1, x2, y2]| pair((x2 - x1) * (y2 - y1)))
        .collect();
    rows(frame.0, frame.1, &clamped, &pairs).ok()
}

/// The builder of a tensor of rows from the pairs of each rectangle ([`detect::blur_sums`]).
type RectRows = fn(u32, u32, &[Option<[i64; 4]>], &[[i64; 2]]) -> Result<Tensor, String>;

/// `blur_sums` or `box_exposure` of the request's given boxes: the frame's row, then one per box,
/// from the rectangles `stored_box_rects` made.
pub(super) fn given_rect_tensor(
    name: &str,
    rects: &[[i64; 4]],
    frame: (u32, u32),
) -> Option<Tensor> {
    rect_tensor(
        name,
        detect::blur_rects_given(rects, frame.0, frame.1),
        frame,
    )
}

/// The answers of the branch `pose`: the stub finds no one, so every tensor has no row (the
/// key-point tensor is as wide as COCO's 17 points of three values).
pub(super) fn pose_tensor(name: &str) -> Option<Tensor> {
    Some(match name {
        "pose_boxes" => Tensor::Fp32 {
            shape: vec![0, 4],
            data: Vec::new(),
        },
        "pose_keypoints" => Tensor::Fp32 {
            shape: vec![0, 51],
            data: Vec::new(),
        },
        "pose_scores" => Tensor::Fp32 {
            shape: vec![0],
            data: Vec::new(),
        },
        "pose_classes" => Tensor::Int32 {
            shape: vec![0],
            data: Vec::new(),
        },
        _ => return None,
    })
}

/// The answers of the branch `obb`: the stub finds no box, so every tensor has no row.
pub(super) fn obb_tensor(name: &str) -> Option<Tensor> {
    Some(match name {
        "obb_corners" => Tensor::Fp32 {
            shape: vec![0, 8],
            data: Vec::new(),
        },
        "obb_boxes" => Tensor::Fp32 {
            shape: vec![0, 4],
            data: Vec::new(),
        },
        "obb_scores" => Tensor::Fp32 {
            shape: vec![0],
            data: Vec::new(),
        },
        "obb_classes" => Tensor::Int32 {
            shape: vec![0],
            data: Vec::new(),
        },
        _ => return None,
    })
}

/// The answers of the branch `region`: one box inside each given box, the same for every one.
pub(super) fn region_tensor(name: &str, given: usize) -> Option<Tensor> {
    let n = i64::try_from(given).ok()?;
    Some(match name {
        "region_boxes" => Tensor::Fp64 {
            shape: vec![n, 4],
            data: [0.1, 0.1, 0.9, 0.9].repeat(given),
        },
        "region_scores" => Tensor::Fp64 {
            shape: vec![n],
            data: vec![0.9; given],
        },
        "region_classes" => Tensor::Int32 {
            shape: vec![n],
            data: vec![0; given],
        },
        "region_counts" => Tensor::Int32 {
            shape: vec![n],
            data: vec![1; given],
        },
        _ => return None,
    })
}

/// The answers of the branch `classify_crops`: every box is classified, as classes 0, 1 and so on,
/// each half as probable as the one before.
pub(super) fn classify_tensor(name: &str, rows: usize, plan: &EnginePlan) -> Option<Tensor> {
    let top_k = plan.crop_classify.as_ref()?.top_k;
    let shape = vec![i64::try_from(rows).ok()?, i64::from(top_k)];
    Some(match name {
        "crop_class_ids" => Tensor::Int32 {
            shape,
            data: (0..rows)
                .flat_map(|_| (0..top_k).filter_map(|k| i32::try_from(k).ok()))
                .collect(),
        },
        "crop_class_scores" => Tensor::Fp32 {
            shape,
            data: (0..rows)
                .flat_map(|_| {
                    std::iter::successors(Some(0.5_f32), |p| Some(p / 2.0))
                        .zip(0..top_k)
                        .map(|(p, _)| p)
                })
                .collect(),
        },
        "crop_classified" => Tensor::Bool {
            shape: vec![i64::try_from(rows).ok()?],
            data: vec![true; rows],
        },
        _ => return None,
    })
}
