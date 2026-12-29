//! `SegmentPrompt` of the fake: a mask is an ellipse around the first point on the object, or inside the
//! box, less a disc at every point that is not on it. So a client sees that its points matter. The runs
//! and the outline come from `mask_outline`, the writer the engine uses, from a grid of the kind a model
//! draws on.

use mask_outline::{Grid, Runs, from_grid, mask_polygon};
use op_vision_proto::limits::MAX_MASK_RUNS;
use op_vision_proto::reason::Reason;
use op_vision_proto::v1beta1::{
    Box as Rect, MaskRuns, Point, Prompt, PromptCandidate, PromptResult,
};
use sha2::{Digest, Sha256};
use tonic::Status;

use crate::State;
use crate::answers::{rect, score, unit};
use crate::errors::{item_status, refuse};
use crate::models::IMAGE;
use crate::source::Seed;

/// The cells of a side of the grid.
const GRID: usize = 288;
/// The radius of the disc an exclude point cuts out, as a part of the picture's side. Several cells, so
/// that the pixel at the point is outside the mask.
const CUT: f32 = 0.05;
/// The candidates a prompt of words has.
const WORD_CANDIDATES: usize = 2;

/// What the request asks to have beside box and score.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Want {
    pub(crate) outlines: bool,
    pub(crate) masks: bool,
}

/// One object: an ellipse and the points that are cut out of it, all normalized.
struct Shape<'a> {
    centre: (f32, f32),
    radii: (f32, f32),
    cut: &'a [Point],
}

impl Shape<'_> {
    /// The ellipse that touches the four sides of `area`.
    fn inside(area: &Rect) -> Self {
        Self {
            centre: ((area.x1 + area.x2) / 2.0, (area.y1 + area.y2) / 2.0),
            radii: ((area.x2 - area.x1) / 2.0, (area.y2 - area.y1) / 2.0),
            cut: &[],
        }
    }

    /// Above 0 inside the object, at every cell's centre, row by row.
    fn grid(&self) -> Vec<f32> {
        let place = |cell: usize| (cell as f32 + 0.5) / GRID as f32;
        (0..GRID * GRID)
            .map(|cell| {
                let (x, y) = (place(cell % GRID), place(cell / GRID));
                let (u, v) = (
                    (x - self.centre.0) / self.radii.0,
                    (y - self.centre.1) / self.radii.1,
                );
                self.cut.iter().fold(1.0 - u.hypot(v), |inside, point| {
                    inside.min((x - point.x).hypot(y - point.y) - CUT)
                })
            })
            .collect()
    }
}

/// The runs of `values` at the displayed size, as the wire states them, and the bounds in pixels.
fn runs(values: &[f32], state: &State) -> Result<(MaskRuns, Option<[u32; 4]>), Status> {
    let (mut width, mut height) = (
        IMAGE.width_px.unsigned_abs(),
        IMAGE.height_px.unsigned_abs(),
    );
    if planted!(state, MaskOfCodedSize) {
        std::mem::swap(&mut width, &mut height);
    }
    let written = |values: &[f32], width, height| -> Result<Runs, Status> {
        let grid = Grid {
            values,
            width: GRID,
            height: GRID,
        };
        from_grid(grid, width, height, MAX_MASK_RUNS).map_err(|_| refuse(Reason::EngineFault))
    };
    let mut mask = written(values, width, height)?;
    if planted!(state, MaskInRowOrder) {
        // the runs down the columns of the transposed picture are the runs along the rows of this one
        let turned: Vec<f32> = (0..GRID * GRID)
            .map(|cell| values[cell % GRID * GRID + cell / GRID])
            .collect();
        mask.counts = written(&turned, height, width)?.counts;
    }
    if planted!(state, MaskFirstRunSet) && mask.counts.len() > 1 {
        let first = mask.counts.remove(0);
        if let Some(last) = mask.counts.last_mut() {
            *last += first;
        }
    }
    let wire = MaskRuns {
        height_px: height as i32,
        width_px: width as i32,
        runs: mask.counts,
    };
    Ok((wire, mask.bounds))
}

/// The box around pixel bounds, normalized by the size of the mask that has them.
fn bounds_box(bounds: [u32; 4], mask: &MaskRuns) -> Rect {
    let [x0, y0, x1, y1] = bounds.map(|edge| edge as f32);
    let (width, height) = (mask.width_px as f32, mask.height_px as f32);
    Rect {
        x1: x0 / width,
        y1: y0 / height,
        x2: x1 / width,
        y2: y1 / height,
    }
}

fn outline(values: &[f32]) -> Vec<Point> {
    let mask: Vec<u8> = values.iter().map(|value| u8::from(*value > 0.0)).collect();
    mask_polygon(&mask, GRID, GRID)
        .into_iter()
        .flatten()
        .map(|[x, y]| Point {
            x: x as f32,
            y: y as f32,
        })
        .collect()
}

/// The candidate of `shape`: none when its mask is empty. `area` is the box of a prompt of words, which
/// is the detector's own; without it the box is the mask's.
fn candidate(
    shape: &Shape<'_>,
    area: Option<Rect>,
    score: f32,
    want: Want,
    state: &State,
) -> Result<Option<PromptCandidate>, Status> {
    let values = shape.grid();
    let (mask, bounds) = runs(&values, state)?;
    let Some(bounds) = bounds else {
        return Ok(None);
    };
    Ok(Some(PromptCandidate {
        r#box: Some(area.unwrap_or_else(|| bounds_box(bounds, &mask))),
        score,
        outline: if want.outlines {
            outline(&values)
        } else {
            Vec::new()
        },
        mask: want.masks.then_some(mask),
    }))
}

/// The object a prompt points at: inside its box, or around its first point on the object.
fn pointed<'a>(seed: &Seed, prompt: &'a Prompt, state: &State) -> Option<Shape<'a>> {
    let cut: &[Point] = if planted!(state, ExcludeIgnored) {
        &[]
    } else {
        &prompt.exclude
    };
    if let Some(area) = &prompt.r#box {
        return Some(Shape {
            cut,
            ..Shape::inside(area)
        });
    }
    let point = prompt.include.first()?;
    let radius = |index| 0.15 + unit(seed, "radius", index) * 0.15;
    Some(Shape {
        centre: (point.x, point.y),
        radii: (radius(0), radius(1)),
        cut,
    })
}

/// The candidates of one prompt over one image.
///
/// # Errors
///
/// A mask that cannot be written, which is a defect of the fake.
pub(crate) fn prompted(
    seed: &Seed,
    prompt: &Prompt,
    want: Want,
    state: &State,
) -> Result<PromptResult, Status> {
    let mut hash = Sha256::new();
    hash.update(seed);
    hash.update(prompt.text.as_bytes());
    let seed: Seed = hash.finalize().into();
    let mut candidates = Vec::new();
    if prompt.text.is_empty() {
        let floor = prompt.score_min.unwrap_or(0.0);
        let score = score(&seed, "prompt", 0);
        if let Some(shape) = pointed(&seed, prompt, state).filter(|_| score >= floor) {
            candidates.extend(candidate(&shape, None, score, want, state)?);
        }
    } else {
        let most = prompt
            .max_candidates
            .map_or(WORD_CANDIDATES, |n| usize::try_from(n).unwrap_or(0));
        let floor = prompt.score_min.unwrap_or(0.5);
        for index in 0..WORD_CANDIDATES {
            let area = rect(&seed, "prompt", index);
            let score = score(&seed, "prompt", index);
            if score < floor || candidates.len() == most {
                continue;
            }
            let shape = Shape::inside(&area);
            candidates.extend(candidate(&shape, Some(area), score, want, state)?);
        }
    }
    Ok(PromptResult {
        candidates,
        status: Some(item_status(None)),
    })
}
