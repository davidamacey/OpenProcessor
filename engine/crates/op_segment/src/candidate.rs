//! Candidates: what the service answers for one prompt on one image.
//!
//! The model gives pixel boxes, scores and one mask per instance; this module turns them into the
//! wire's candidates (v0.8.0 card S2). The rules are the Python service's, except the box rule, which
//! does not guess whether a box is in pixels or already normalized (sam3rs always answers pixels).

use mask_outline::mask_polygon;

use crate::error::SegmentError;

/// The most candidates one prompt can ask for (`GET /health`'s `max_candidates`).
pub const MAX_CANDIDATES: usize = 128;
/// `max_candidates` of a request that omits it.
pub const DEFAULT_MAX_CANDIDATES: usize = 4;
/// The score floor of a request that omits `min_score`, and the lowest floor the model can give:
/// sam3rs keeps only instances scoring above this (`sam3rs::SCORE_THRESHOLD`, the upstream
/// `Sam3Processor.confidence_threshold`).
pub const DEFAULT_MIN_SCORE: f32 = sam3rs::SCORE_THRESHOLD;

/// One segmented instance in the submitted image's normalized frame.
#[derive(Debug, Clone, PartialEq)]
pub struct Candidate {
    /// `[x1, y1, x2, y2]`, each in `[0, 1]`, corners ordered, never zero in width or height.
    pub bbox_norm: [f64; 4],
    /// The model's confidence.
    pub score: f32,
    /// Rectangularity: mask area over the area of the mask's own tight box.
    pub mask_iou: f64,
    /// The mask's largest outer contour, simplified, normalized; only when the request asked for it,
    /// and `None` for a mask whose contour degenerates below a triangle.
    pub mask_polygon: Option<Vec<[f64; 2]>>,
}

/// One instance as the model reports it: the pixel box, the score and the full-size mask
/// (`height * width` bytes, nonzero is foreground).
#[derive(Debug, Clone, Copy)]
pub struct Detected<'a> {
    /// The model's score.
    pub score: f32,
    /// `[x0, y0, x1, y1]` in pixels, not clamped.
    pub bbox_px: [f32; 4],
    /// The instance's mask.
    pub mask: &'a [u8],
}

/// How one prompt's instances are chosen.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Rules {
    /// Keep instances scoring strictly above this.
    pub min_score: f32,
    /// Keep at most this many, best first (capped at [`MAX_CANDIDATES`]).
    pub max_candidates: usize,
}

/// The pixel box over the image size, clamped to the frame with its corners ordered; `None` for a box
/// with no area left (a degenerate box is dropped, never emitted).
#[must_use]
pub fn bbox_norm(bbox_px: [f32; 4], width: usize, height: usize) -> Option<[f64; 4]> {
    if width == 0 || height == 0 || bbox_px.iter().any(|v| !v.is_finite()) {
        return None;
    }
    let [ax, ay, bx, by] = bbox_px.map(f64::from);
    let (w, h) = (width as f64, height as f64);
    let unit = |v: f64| v.clamp(0.0, 1.0);
    let (x1, x2) = (unit(ax.min(bx) / w), unit(ax.max(bx) / w));
    let (y1, y2) = (unit(ay.min(by) / h), unit(ay.max(by) / h));
    (x2 > x1 && y2 > y1).then_some([x1, y1, x2, y2])
}

/// Mask area over the area of the mask's tight bounding box; 0 for an empty mask. About 1 means the
/// mask fills its box.
#[must_use]
pub fn rectangularity(mask: &[u8], width: usize, height: usize) -> f64 {
    if width == 0 || mask.len() != width * height {
        return 0.0;
    }
    let (mut x_min, mut x_max, mut y_min, mut y_max) = (usize::MAX, 0, usize::MAX, 0);
    let mut area = 0_usize;
    for (y, row) in mask.chunks_exact(width).enumerate() {
        let Some(first) = row.iter().position(|&v| v != 0) else {
            continue;
        };
        let last = row.iter().rposition(|&v| v != 0).unwrap_or(first);
        area += row.iter().filter(|&&v| v != 0).count();
        x_min = x_min.min(first);
        x_max = x_max.max(last);
        y_min = y_min.min(y);
        y_max = y.max(y_max);
    }
    if area == 0 {
        return 0.0;
    }
    area as f64 / ((x_max - x_min + 1) * (y_max - y_min + 1)) as f64
}

/// The instances of one prompt that are answered: those above the floor with a usable box, best score
/// first (equal scores keep the model's order), at most `rules.max_candidates`. Each is its score, its
/// normalized box and its mask.
pub(crate) fn choose<'a>(
    detected: &[Detected<'a>],
    width: usize,
    height: usize,
    rules: Rules,
) -> Vec<(f32, [f64; 4], &'a [u8])> {
    let mut kept: Vec<(f32, [f64; 4], &[u8])> = detected
        .iter()
        .filter(|d| d.score > rules.min_score)
        .filter_map(|d| bbox_norm(d.bbox_px, width, height).map(|b| (d.score, b, d.mask)))
        .collect();
    kept.sort_by(|a, b| b.0.total_cmp(&a.0));
    kept.truncate(rules.max_candidates.min(MAX_CANDIDATES));
    kept
}

/// The candidates of one prompt: instances above the floor with a usable box, best score first
/// (equal scores keep the model's order), at most `rules.max_candidates`, each with its rectangularity
/// and, when `return_masks`, its polygon. Masks are read only for the instances that are kept.
///
/// # Errors
///
/// [`SegmentError::Model`] when a kept instance's mask is not `width * height` bytes.
pub fn build_candidates(
    detected: &[Detected<'_>],
    width: usize,
    height: usize,
    rules: Rules,
    return_masks: bool,
) -> Result<Vec<Candidate>, SegmentError> {
    choose(detected, width, height, rules)
        .into_iter()
        .map(|(score, bbox_norm, mask)| {
            if mask.len() != width * height {
                return Err(SegmentError::Model(format!(
                    "a mask of {} bytes for a {width}x{height} image",
                    mask.len()
                )));
            }
            Ok(Candidate {
                bbox_norm,
                score,
                mask_iou: rectangularity(mask, width, height),
                mask_polygon: if return_masks {
                    mask_polygon(mask, width, height)
                } else {
                    None
                },
            })
        })
        .collect()
}
