//! One square picture's prompts, words and clicks, to masks at its display size (plan 39 sections B2
//! and D4).
//!
//! The picture is encoded once for a job's words and its objects of several clicks, and [`Kept`] holds that
//! embedding for the next job on the same picture. An object of one click is asked in one pass
//! ([`SquareModel::click_unfilled`]), once more encoded for all of them: on 200 COCO objects the crate's two
//! passes left 80 single clicks under half overlap and one pass 55, while from the second click on the two
//! passes are the better answer (plan 39, B1a). The run lengths are written straight from the model's square mask
//! ([`mask_outline::runs`]), so no mask is ever built at the display size.
//!
//! No word and no click coordinate is in any error: the crate's own errors can hold them, so their text
//! is dropped.

use mask_outline::{Grid, MAX_SIDE as MAX_DISPLAY_SIDE, Runs, RunsError, from_grid, mask_polygon};
use sam3rs::{PointPrompt, RgbImage};
use sha2::{Digest, Sha256};

use crate::candidate::{Detected, Rules, choose};
use crate::error::SegmentError;
use crate::segmenter::PromptSpec;
use crate::shapes::{LOW_RES_SIDE, SHAPES_PER_CALL, SQUARE_SIDE, Shape, SquareModel, TrackedMask};

/// The most prompts of one job.
pub const MAX_JOB_PROMPTS: usize = 32;
/// The most runs of one mask.
pub const MAX_RUNS_PER_MASK: usize = 262_144;
/// The most runs of all the masks of one job.
pub const MAX_RUNS_PER_JOB: usize = 2_097_152;

const SQUARE_PIXELS: usize = SQUARE_SIDE * SQUARE_SIDE;

/// What to find on the picture.
#[derive(Clone)]
pub enum MaskPrompt {
    /// Everything that matches the words.
    Words(PromptSpec),
    /// One object, clicked on.
    Shape(Shape),
}

/// One picture and what to find on it.
#[derive(Clone)]
pub struct MaskJob {
    /// The picture scaled to [`SQUARE_SIDE`] squared: rows of RGB.
    pub square: Vec<u8>,
    /// The displayed picture's width and height, the size the answers are for.
    pub display: (u32, u32),
    /// The prompts, in the order their results come back.
    pub prompts: Vec<MaskPrompt>,
    /// Whether each mask carries its run lengths.
    pub want_runs: bool,
    /// Whether each mask carries its outline.
    pub want_outline: bool,
}

impl MaskJob {
    /// Refuse a job outside the limits. [`run_masks`] asks it too; a service asks it before the job
    /// takes a place in the queue.
    ///
    /// # Errors
    ///
    /// [`SegmentError::BadPrompt`]: it names the prompt's number, and never a word or a coordinate.
    pub fn check(&self) -> Result<(), SegmentError> {
        let bad = |what: String| Err(SegmentError::BadPrompt(what));
        if self.square.len() != SQUARE_PIXELS * 3 {
            return bad(format!("the square is not {SQUARE_SIDE}x{SQUARE_SIDE} RGB"));
        }
        let fits = |side: u32| (1..=MAX_DISPLAY_SIDE).contains(&side);
        if !(fits(self.display.0) && fits(self.display.1)) {
            return bad(format!("each display side must be 1 to {MAX_DISPLAY_SIDE}"));
        }
        if !(1..=MAX_JOB_PROMPTS).contains(&self.prompts.len()) {
            return bad(format!("a call holds 1 to {MAX_JOB_PROMPTS} prompts"));
        }
        for (index, prompt) in self.prompts.iter().enumerate() {
            let fault = match prompt {
                MaskPrompt::Words(spec) => spec.validate().err().map(|e| e.to_string()),
                MaskPrompt::Shape(shape) => shape.fault(),
            };
            if let Some(what) = fault {
                return bad(format!("prompt {index}: {what}"));
            }
        }
        Ok(())
    }
}

/// One object found.
#[derive(Debug, Clone, PartialEq)]
pub struct FoundMask {
    /// Words: the detector's score. A shape: the predicted overlap of the mask, 0.0 to 1.0.
    pub score: f32,
    /// `[x0, y0, x1, y1]` in 0.0 to 1.0. Words: the detector's own box. A shape: the smallest box around
    /// the mask at the display size.
    pub bbox_norm: [f64; 4],
    /// COCO run lengths at the display size ([`mask_outline::Runs::counts`]).
    pub runs: Option<Vec<u32>>,
    /// The mask's largest outer contour, simplified; `None` also for a mask too thin for one.
    pub outline: Option<Vec<[f64; 2]>>,
}

/// One prompt's result, or why this prompt alone failed. Words: best first. A shape: one mask, or none
/// when it is empty.
pub type MaskOutcome = Result<Vec<FoundMask>, SegmentError>;

/// The embedding of the last picture, and no other: one takes 132 MiB of the card.
///
/// It must be dropped before the model it came from.
pub struct Kept<E> {
    last: Option<([u8; 32], E)>,
}

impl<E> Default for Kept<E> {
    fn default() -> Self {
        Self { last: None }
    }
}

impl<E> Kept<E> {
    /// The embedding of `square`: the one kept when it is of the same bytes, else a new one, which is
    /// kept in its place.
    fn of(
        &mut self,
        model: &impl SquareModel<Embedding = E>,
        square: &RgbImage,
    ) -> Result<&E, SegmentError> {
        let digest: [u8; 32] = Sha256::digest(square.data()).into();
        if self.last.as_ref().is_none_or(|(kept, _)| *kept != digest) {
            // freed first, so the card never holds two
            self.last = None;
            let embedding = model.encode(square).map_err(|_| model_failed())?;
            self.last = Some((digest, embedding));
        }
        self.last
            .as_ref()
            .map(|(_, embedding)| embedding)
            .ok_or_else(model_failed)
    }
}

/// Run `job` on `model`: one result per prompt, in order.
///
/// # Errors
///
/// [`SegmentError::BadPrompt`] for a job outside the limits, before the model is called, and
/// [`SegmentError::Model`] when the picture cannot be encoded or a call for clicks fails. Words that
/// fail, and a mask that does not fit the answer ([`SegmentError::TooManyRuns`]), fail in their own slot.
pub fn run_masks<M: SquareModel>(
    model: &M,
    kept: &mut Kept<M::Embedding>,
    job: MaskJob,
) -> Result<Vec<MaskOutcome>, SegmentError> {
    job.check()?;
    let MaskJob {
        square,
        display,
        prompts,
        want_runs,
        want_outline,
    } = job;
    let square = RgbImage::new(SQUARE_SIDE, SQUARE_SIDE, square).map_err(|_| model_failed())?;
    let mut answers = Answers {
        display,
        want_runs,
        want_outline,
        runs: 0,
    };
    let mut outcomes: Vec<(usize, MaskOutcome)> = Vec::with_capacity(prompts.len());
    let mut shapes: Vec<(usize, Vec<PointPrompt>)> = Vec::new();
    let mut one_pass: Vec<(usize, Vec<PointPrompt>)> = Vec::new();
    for (index, prompt) in prompts.iter().enumerate() {
        match prompt {
            MaskPrompt::Words(spec) => {
                let embedding = kept.of(model, &square)?;
                outcomes.push((index, words(model, embedding, spec, &mut answers)));
            }
            MaskPrompt::Shape(shape) => {
                let clicks = shape.clicks().ok_or_else(model_failed)?;
                let of_its_kind = if clicks.len() == 1 {
                    &mut one_pass
                } else {
                    &mut shapes
                };
                of_its_kind.push((index, clicks));
            }
        }
    }
    for call in shapes.chunks(SHAPES_PER_CALL) {
        let objects: Vec<&[PointPrompt]> = call.iter().map(|(_, clicks)| &**clicks).collect();
        let (scores, masks) = model
            .click(kept.of(model, &square)?, &objects)
            .map_err(|_| model_failed())?;
        if scores.len() != call.len() || masks.len() != call.len() * SQUARE_PIXELS {
            return Err(model_failed());
        }
        let filled = scores.iter().zip(masks.as_chunks::<SQUARE_PIXELS>().0);
        for ((index, clicks), (&overlap, mask)) in call.iter().zip(filled) {
            if excludes_ignored(clicks, mask) {
                one_pass.push((*index, clicks.clone()));
            } else {
                outcomes.push((*index, answers.clicked(overlap, mask)));
            }
        }
    }
    for call in one_pass.chunks(SHAPES_PER_CALL) {
        let objects: Vec<Vec<PointPrompt>> =
            call.iter().map(|(_, clicks)| clicks.clone()).collect();
        let tracked = model
            .click_unfilled(&square, &objects)
            .map_err(|_| model_failed())?;
        if tracked.len() != call.len() {
            return Err(model_failed());
        }
        for ((index, _), tracked) in call.iter().zip(&tracked) {
            outcomes.push((*index, answers.tracked(tracked)));
        }
    }
    outcomes.sort_by_key(|(index, _)| *index);
    Ok(outcomes.into_iter().map(|(_, outcome)| outcome).collect())
}

fn model_failed() -> SegmentError {
    SegmentError::Model("the model failed on this picture".into())
}

/// Whether an exclude point lies inside `mask`.
fn excludes_ignored(clicks: &[PointPrompt], mask: &[u8]) -> bool {
    let pixel = |v: f32| (v as usize).min(SQUARE_SIDE - 1);
    clicks
        .iter()
        .filter(|click| !click.positive())
        .any(|click| mask[pixel(click.y()) * SQUARE_SIDE + pixel(click.x())] != 0)
}

/// Everything on the picture that matches `spec`.
fn words<M: SquareModel>(
    model: &M,
    embedding: &M::Embedding,
    spec: &PromptSpec,
    answers: &mut Answers,
) -> MaskOutcome {
    let (instances, masks) = model
        .detect(embedding, &spec.text)
        .map_err(|_| model_failed())?;
    if masks.len() != instances.len() * SQUARE_PIXELS {
        return Err(model_failed());
    }
    let detected: Vec<Detected<'_>> = instances
        .iter()
        .zip(masks.as_chunks::<SQUARE_PIXELS>().0)
        .map(|(instance, mask)| Detected {
            score: instance.score,
            bbox_px: instance.bbox,
            mask,
        })
        .collect();
    let rules = Rules {
        min_score: spec.min_score,
        max_candidates: spec.max_candidates,
    };
    choose(&detected, SQUARE_SIDE, SQUARE_SIDE, rules)
        .into_iter()
        .map(|(score, bbox_norm, mask)| answers.matched(score, bbox_norm, mask))
        .collect()
}

/// The answers of one job, and the runs they hold so far.
struct Answers {
    display: (u32, u32),
    want_runs: bool,
    want_outline: bool,
    /// Runs of the masks answered; above [`MAX_RUNS_PER_JOB`] once a mask did not fit.
    runs: usize,
}

impl Answers {
    /// An instance that matched words.
    fn matched(
        &mut self,
        score: f32,
        bbox_norm: [f64; 4],
        mask: &[u8],
    ) -> Result<FoundMask, SegmentError> {
        let runs = if self.want_runs {
            let runs = self.runs(grid_of(&signed(mask), SQUARE_SIDE))?;
            Some(self.counted(runs.counts)?)
        } else {
            None
        };
        Ok(FoundMask {
            score,
            bbox_norm,
            runs,
            outline: self.outline(mask),
        })
    }

    /// The mask of an object clicked.
    fn clicked(&mut self, overlap: f32, mask: &[u8]) -> MaskOutcome {
        let runs = self.runs(grid_of(&signed(mask), SQUARE_SIDE))?;
        self.shape(overlap, runs, mask)
    }

    /// The same from the call that fills no hole, whose finer source is the model's own grid.
    fn tracked(&mut self, tracked: &TrackedMask) -> MaskOutcome {
        if !tracked.present {
            return Ok(Vec::new());
        }
        let runs = self.runs(grid_of(&tracked.low_res, LOW_RES_SIDE))?;
        self.shape(tracked.overlap, runs, &tracked.mask)
    }

    fn shape(&mut self, overlap: f32, runs: Runs, mask: &[u8]) -> MaskOutcome {
        let Some([x0, y0, x1, y1]) = runs.bounds else {
            return Ok(Vec::new());
        };
        let runs = if self.want_runs {
            Some(self.counted(runs.counts)?)
        } else {
            None
        };
        let (width, height) = self.display;
        let unit = |pixel: u32, side: u32| f64::from(pixel) / f64::from(side);
        Ok(vec![FoundMask {
            score: overlap.clamp(0.0, 1.0),
            bbox_norm: [
                unit(x0, width),
                unit(y0, height),
                unit(x1, width),
                unit(y1, height),
            ],
            runs,
            outline: self.outline(mask),
        }])
    }

    /// The runs of `grid` at the display size, unless the job's are already spent.
    fn runs(&self, grid: Grid<'_>) -> Result<Runs, SegmentError> {
        if self.runs > MAX_RUNS_PER_JOB {
            return Err(SegmentError::TooManyRuns);
        }
        let (width, height) = self.display;
        from_grid(grid, width, height, MAX_RUNS_PER_MASK).map_err(|e| match e {
            RunsError::TooManyRuns { .. } => SegmentError::TooManyRuns,
            RunsError::GridShape | RunsError::DisplaySide(_) | RunsError::NotFinite => {
                model_failed()
            }
        })
    }

    /// Runs that go into the answer.
    fn counted(&mut self, counts: Vec<u32>) -> Result<Vec<u32>, SegmentError> {
        self.runs += counts.len();
        if self.runs > MAX_RUNS_PER_JOB {
            return Err(SegmentError::TooManyRuns);
        }
        Ok(counts)
    }

    fn outline(&self, mask: &[u8]) -> Option<Vec<[f64; 2]>> {
        self.want_outline
            .then(|| mask_polygon(mask, SQUARE_SIDE, SQUARE_SIDE))
            .flatten()
    }
}

/// A byte mask as values whose sign is the mask.
fn signed(mask: &[u8]) -> Vec<f32> {
    mask.iter()
        .map(|&v| if v == 0 { -0.5 } else { 0.5 })
        .collect()
}

fn grid_of(values: &[f32], side: usize) -> Grid<'_> {
    Grid {
        values,
        width: side,
        height: side,
    }
}
