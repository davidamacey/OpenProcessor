//! SCRFD as a [`Forward`]: the nine head tensors of the shipped graph, or the cells at or above the
//! session's floor (the compact read the video path asks for), run in one step ([`Forward::forward`])
//! or launched and finished in two, so the runtime can queue the next batch before it waits for
//! this one (plan 16 V4).

use faces_rs::scrfd::{Heads, ScrfdSpec};
use gpu_nn::net::cuda::ImageRows;
use gpu_runtime::Fault;

use super::{Batched, RowsRun, cut};
use crate::branches::faces::cells::{self, CellImage};
use crate::branches::faces::scrfd::order_rows;
use crate::models::floors::FloorGuard;
use crate::models::job::{InferJob, Outputs};
use crate::models::wired::{Forward, Launch, Pending, dim, first_input_hw, fp32};

/// The strides of the SCRFD heads, as the tracked config names its outputs (`score_8` ...).
const STRIDES: [usize; 3] = [8, 16, 32];

/// SCRFD: the nine head tensors of the shipped graph, split from the session's cell rows, or, for
/// a call that asks for [`cells::NAMES`], the cells at or above the session's floor. The anchor grid
/// is the batch's own input shape, one of the shapes the session was built for.
///
/// A call that asks for cells is always answered: by the session's compact read when it has one and
/// every call of the batch asks for cells, else from the full read as images that hold every cell.
pub struct ScrfdForward<R: RowsRun> {
    pub(super) run: R,
    spec: ScrfdSpec,
    // lives as long as the session: the engine's floor table forgets the floor when it is dropped
    _offer: Option<FloorGuard>,
}

/// A batch [`ScrfdForward::launch`] queued, with what its answer is cut by.
enum Queued {
    /// The compact read of calls of `rows` rows each.
    Compact { pending: Pending, rows: Vec<usize> },
    /// The full read of calls of `rows` rows each; `asks` says which calls asked for cells.
    Full {
        pending: Pending,
        rows: Vec<usize>,
        asks: Vec<bool>,
        input_hw: (usize, usize),
    },
}

impl<R: RowsRun> ScrfdForward<R> {
    /// The forward pass over `run`, a detector of `spec`.
    pub fn new(run: R, spec: ScrfdSpec) -> Self {
        Self {
            run,
            spec,
            _offer: None,
        }
    }

    /// This forward pass, the floor it offers callers kept in the engine's table while it lives.
    #[must_use]
    pub fn offering(self, offer: FloorGuard) -> Self {
        Self {
            _offer: Some(offer),
            ..self
        }
    }

    /// Each call's cells from the compact read of a batch of calls of `rows` rows each.
    fn cells_of(rows: &[usize], floor: f32, images: Vec<ImageRows>) -> Result<Vec<Outputs>, Fault> {
        let batch: usize = rows.iter().sum();
        if images.len() != batch {
            return Err(Fault::Failed(format!(
                "{} images read for {batch}",
                images.len()
            )));
        }
        let mut images = images.into_iter();
        let mut answers = Vec::with_capacity(rows.len());
        for &n in rows {
            let cells = images
                .by_ref()
                .take(n)
                .map(|image| match image {
                    ImageRows::Kept(kept) => order_rows(&kept.ids, &kept.values)
                        .map(|(ids, values)| CellImage { floor, ids, values })
                        .map_err(|e| Fault::Failed(format!("a compact read: {e}"))),
                    ImageRows::Whole(rows) => Ok(CellImage::whole(rows)),
                })
                .collect::<Result<Vec<_>, _>>()?;
            answers.push(cells::tensors(&cells));
        }
        Ok(answers)
    }

    /// Each call's answer from the full output `buffer` of a batch of calls of `rows` rows each:
    /// whole cells for a call that asked for cells (`asks`), the nine head tensors otherwise.
    fn full_of(
        &self,
        (rows, asks, input_hw): (&[usize], &[bool], (usize, usize)),
        buffer: &[f32],
    ) -> Result<Vec<Outputs>, Fault> {
        let cut = cut(buffer, rows)?;
        Ok(cut
            .per_job
            .iter()
            .zip(asks)
            .map(|(&(n, rows), &cells_asked)| {
                if cells_asked {
                    let whole: Vec<CellImage> = rows
                        .chunks(cut.row_len)
                        .map(|image| CellImage::whole(image.to_vec()))
                        .collect();
                    cells::tensors(&whole)
                } else {
                    self.heads(input_hw, n, rows)
                }
            })
            .collect())
    }

    /// The nine head tensors of `n` images of `rows`.
    fn heads(&self, input_hw: (usize, usize), n: usize, rows: &[f32]) -> Outputs {
        let heads = Heads::split(&self.spec, input_hw, rows, n);
        let mut out = Vec::with_capacity(9);
        for (what, width) in [("score", 1usize), ("bbox", 4), ("kps", 10)] {
            for (level, stride) in STRIDES.iter().enumerate() {
                let anchors = heads[0].levels[level].scores.len();
                let mut values = Vec::with_capacity(n * anchors * width);
                for image in &heads {
                    let l = &image.levels[level];
                    values.extend_from_slice(match what {
                        "score" => &l.scores,
                        "bbox" => &l.boxes,
                        _ => &l.points,
                    });
                }
                out.push(fp32(
                    &format!("{what}_{stride}"),
                    vec![dim(n), dim(anchors), dim(width)],
                    &values,
                ));
            }
        }
        out
    }
}

impl<R: RowsRun> Forward for ScrfdForward<R> {
    fn forward(&mut self, jobs: &[&InferJob]) -> Result<Vec<Outputs>, Fault> {
        let input_hw = first_input_hw(jobs)?;
        let asks: Vec<bool> = jobs.iter().map(|j| cells::asked(&j.outputs)).collect();
        let batched = Batched::of(jobs)?;
        if asks.iter().all(|a| *a)
            && let Some((floor, images)) =
                self.run
                    .compact_rows(batched.trailing, batched.batch, &batched.parts)?
        {
            return Self::cells_of(&batched.rows, floor, images);
        }
        let buffer = self
            .run
            .rows(batched.trailing, batched.batch, &batched.parts)?;
        self.full_of((&batched.rows, &asks, input_hw), &buffer)
    }

    fn launch(&mut self, jobs: &[&InferJob]) -> Result<Launch, Fault> {
        let input_hw = first_input_hw(jobs)?;
        let asks: Vec<bool> = jobs.iter().map(|j| cells::asked(&j.outputs)).collect();
        let Batched {
            parts,
            rows,
            batch,
            trailing,
        } = Batched::of(jobs)?;
        if asks.iter().all(|a| *a) {
            match self.run.launch_compact(trailing, batch, &parts)? {
                Some(Launch::Done((floor, images))) => {
                    return Self::cells_of(&rows, floor, images).map(Launch::Done);
                }
                Some(Launch::Queued(pending)) => {
                    return Ok(Launch::Queued(Pending::new(Queued::Compact {
                        pending,
                        rows,
                    })));
                }
                None => {}
            }
        }
        match self.run.launch_rows(trailing, batch, &parts)? {
            Launch::Done(buffer) => self
                .full_of((&rows, &asks, input_hw), &buffer)
                .map(Launch::Done),
            Launch::Queued(pending) => Ok(Launch::Queued(Pending::new(Queued::Full {
                pending,
                rows,
                asks,
                input_hw,
            }))),
        }
    }

    fn finish(&mut self, _jobs: &[&InferJob], pending: Pending) -> Result<Vec<Outputs>, Fault> {
        match pending.take::<Queued>()? {
            Queued::Compact { pending, rows } => {
                let (floor, images) = self.run.finish_compact(pending)?;
                Self::cells_of(&rows, floor, images)
            }
            Queued::Full {
                pending,
                rows,
                asks,
                input_hw,
            } => {
                let buffer = self.run.finish_rows(pending)?;
                self.full_of((&rows, &asks, input_hw), &buffer)
            }
        }
    }
}

#[cfg(test)]
mod tests;
