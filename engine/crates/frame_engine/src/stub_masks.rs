//! The masks of an engine with no card and no segmenter. An object pointed at is an ellipse around its
//! first point, less a disc at every point that is not on it; words find two objects that stand still.
//! It keeps the rules of the real model, so that a caller written against it holds.

use std::sync::Arc;

use mask_outline::{Grid, from_grid, mask_polygon};
use op_vision_proto::limits::MAX_MASK_RUNS;
use op_vision_proto::reason::Reason;
use op_vision_proto::v1beta1 as pb;
use op_vision_server::refusal::{Refusal, item_status};

use crate::front::vision::masks::{MaskAsk, MaskDesk, MaskPrompt, MaskState, Masks};

/// The name the real model is served by.
const MODEL: &str = "sam3";
/// The cells of a side of the grid a mask is drawn on.
const GRID: usize = 288;
/// The radius of an object that is pointed at, as a share of the picture's side.
const RADIUS: f32 = 0.2;
/// The radius of the disc an exclude point cuts out: several cells, so that the pixel at the point is
/// outside the mask.
const CUT: f32 = 0.05;
const SCORE: f32 = 0.9;
/// What words find: the box of each and its score.
const FOUND: [([f32; 4], f32); 2] = [
    ([0.10, 0.20, 0.40, 0.60], SCORE),
    ([0.55, 0.30, 0.85, 0.80], 0.7),
];

/// The stand-in for the segmenter: always loaded, never full.
#[derive(Debug, Default)]
pub struct StubMasks;

impl StubMasks {
    /// The masks of a stub engine that has a segmenter.
    #[must_use]
    pub fn desk() -> MaskDesk {
        MaskDesk::new(Arc::new(Self))
    }
}

#[tonic::async_trait]
impl Masks for StubMasks {
    async fn shapes(&self, ask: MaskAsk) -> Result<Vec<pb::PromptResult>, Refusal> {
        let asked = &ask;
        let results = asked.prompts.iter().map(|prompt| result(asked, prompt));
        results.collect()
    }

    fn state(&self) -> MaskState {
        MaskState::Ready(MODEL.to_owned())
    }
}

/// An ellipse and the points cut out of it, in shares of the picture.
struct Ellipse<'a> {
    centre: (f32, f32),
    radii: (f32, f32),
    cut: &'a [pb::Point],
}

impl Ellipse<'_> {
    /// Above 0 inside the object, at every cell's centre, row by row.
    fn grid(&self) -> Vec<f32> {
        let place = |cell: usize| (cell as f32 + 0.5) / GRID as f32;
        let inside = |cell| {
            let (x, y) = (place(cell % GRID), place(cell / GRID));
            let u = (x - self.centre.0) / self.radii.0;
            let v = (y - self.centre.1) / self.radii.1;
            let cut =
                |inside: f32, point: &pb::Point| inside.min((x - point.x).hypot(y - point.y) - CUT);
            self.cut.iter().fold(1.0 - u.hypot(v), cut)
        };
        (0..GRID * GRID).map(inside).collect()
    }
}

fn result(ask: &MaskAsk, prompt: &MaskPrompt) -> Result<pb::PromptResult, Refusal> {
    let mut candidates = Vec::new();
    match prompt {
        MaskPrompt::Shape {
            include, exclude, ..
        } => {
            if let Some(point) = include.first() {
                let ellipse = Ellipse {
                    centre: (point.x, point.y),
                    radii: (RADIUS, RADIUS),
                    cut: exclude,
                };
                candidates.extend(candidate(ask, &ellipse, None, SCORE)?);
            }
        }
        MaskPrompt::Words { score_min, .. } => {
            for ([x1, y1, x2, y2], score) in FOUND {
                if score <= *score_min {
                    continue;
                }
                let ellipse = Ellipse {
                    centre: (f32::midpoint(x1, x2), f32::midpoint(y1, y2)),
                    radii: ((x2 - x1) / 2.0, (y2 - y1) / 2.0),
                    cut: &[],
                };
                let area = pb::Box { x1, y1, x2, y2 };
                candidates.extend(candidate(ask, &ellipse, Some(area), score)?);
            }
        }
    }
    Ok(pb::PromptResult {
        candidates,
        status: Some(item_status(None, None)),
    })
}

/// The candidate of `ellipse`; none where its mask is empty. `area` is the box of what words found;
/// without it the box is the mask's.
fn candidate(
    ask: &MaskAsk,
    ellipse: &Ellipse<'_>,
    area: Option<pb::Box>,
    score: f32,
) -> Result<Option<pb::PromptCandidate>, Refusal> {
    let values = ellipse.grid();
    let (width, height) = ask.display;
    let grid = Grid {
        values: &values,
        width: GRID,
        height: GRID,
    };
    // above the most a mask has, the answer's own rule fails the prompt
    let runs = from_grid(grid, width, height, MAX_MASK_RUNS + 1)
        .map_err(|_| Refusal::new(Reason::EngineFault))?;
    let Some([left, top, right, bottom]) = runs.bounds else {
        return Ok(None);
    };
    let bounds = || pb::Box {
        x1: left as f32 / width as f32,
        y1: top as f32 / height as f32,
        x2: right as f32 / width as f32,
        y2: bottom as f32 / height as f32,
    };
    let outline = if ask.want_outlines {
        let mask: Vec<u8> = values.iter().map(|value| u8::from(*value > 0.0)).collect();
        let points = mask_polygon(&mask, GRID, GRID).into_iter().flatten();
        let point = |[x, y]: [f64; 2]| pb::Point {
            x: x as f32,
            y: y as f32,
        };
        points.map(point).collect()
    } else {
        Vec::new()
    };
    let side = |side: u32| i32::try_from(side).unwrap_or(i32::MAX);
    Ok(Some(pb::PromptCandidate {
        r#box: Some(area.unwrap_or_else(bounds)),
        score,
        outline,
        mask: ask.want_runs.then(|| pb::MaskRuns {
            height_px: side(height),
            width_px: side(width),
            runs: runs.counts,
        }),
    }))
}
