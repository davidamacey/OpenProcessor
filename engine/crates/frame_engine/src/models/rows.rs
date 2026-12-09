//! The families whose session answers an output buffer of `f32` rows (the vision towers, the plate
//! reader, the face and text networks): one [`RowsRun`] over the family's device session, one
//! [`Forward`] per way the rows become the model server's tensors.
//!
//! A call carries `n` images; the calls of a batch are copied one after another into the session's
//! input and run as one batch, then the output rows are cut back per call. Every
//! [`Forward`] here only names, shapes and types what the session's rows already hold, so the
//! numbers are the session's: the crates prove them against their references.

use faces_rs::scrfd::{Heads, ScrfdSpec};
use gpu_nn::net::cuda::DeviceSource;
use gpu_runtime::Fault;
use ppocr_rs::buckets::Shape;
use ppocr_rs::decode::{best_classes, unshuffle_map};
use vit_rs::cct::decode::read;

use super::job::{InferJob, Outputs};
use super::wired::{Forward, dim, fault, first_inputs, fp32, int32, split_rows};

/// The strides of the SCRFD heads, as the tracked config names its outputs (`score_8` ...).
const STRIDES: [usize; 3] = [8, 16, 32];

/// A session that answers `batch` images read from device ranges as one buffer of `f32` rows.
pub trait RowsRun: Send + 'static {
    /// The output buffer, `[batch][..]`, of `batch` images of trailing shape `trailing` (the input
    /// shape after the batch dimension) read from `parts`.
    ///
    /// # Errors
    ///
    /// The session's failure, as the runtime's [`Fault`].
    fn rows(
        &mut self,
        trailing: &[i64],
        batch: usize,
        parts: &[DeviceSource],
    ) -> Result<Vec<f32>, Fault>;
}

impl RowsRun for Box<dyn RowsRun> {
    fn rows(
        &mut self,
        trailing: &[i64],
        batch: usize,
        parts: &[DeviceSource],
    ) -> Result<Vec<f32>, Fault> {
        (**self).rows(trailing, batch, parts)
    }
}

/// What a batch of calls produced: each call's rows and their width.
struct Cut<'a> {
    per_job: Vec<(usize, &'a [f32])>,
    row_len: usize,
}

/// Run the calls of `jobs` as one batch and cut the output back per call.
fn run_batch<'a>(
    run: &mut dyn RowsRun,
    jobs: &[&InferJob],
    buffer: &'a mut Vec<f32>,
) -> Result<Cut<'a>, Fault> {
    let (parts, rows) = first_inputs(jobs)?;
    let batch: usize = rows.iter().sum();
    let first = jobs
        .first()
        .and_then(|j| j.inputs.first())
        .ok_or_else(|| Fault::Failed("a batch of no calls".into()))?;
    *buffer = run.rows(first.shape.get(1..).unwrap_or(&[]), batch, &parts)?;
    if batch == 0 || buffer.is_empty() || !buffer.len().is_multiple_of(batch) {
        return Err(Fault::Failed(format!(
            "{} output values for {batch} images",
            buffer.len()
        )));
    }
    let row_len = buffer.len() / batch;
    let cut = split_rows(buffer, &rows, row_len)?;
    Ok(Cut {
        per_job: rows.into_iter().zip(cut).collect(),
        row_len,
    })
}

/// One embedding per image: `output` is `[n, width]` (`image_embeddings`, or an ArcFace's
/// `output`).
pub struct EmbedForward<R: RowsRun> {
    run: R,
    output: &'static str,
}

impl<R: RowsRun> EmbedForward<R> {
    /// The forward pass over `run` that names its tensor `output`.
    pub fn new(run: R, output: &'static str) -> Self {
        Self { run, output }
    }
}

impl<R: RowsRun> Forward for EmbedForward<R> {
    fn forward(&mut self, jobs: &[&InferJob]) -> Result<Vec<Outputs>, Fault> {
        let mut buffer = Vec::new();
        let cut = run_batch(&mut self.run, jobs, &mut buffer)?;
        Ok(cut
            .per_job
            .iter()
            .map(|&(n, rows)| vec![fp32(self.output, vec![dim(n), dim(cut.row_len)], rows)])
            .collect())
    }
}

/// The plate reader: the logits of each slot read as the best class and its probability.
pub struct PlateForward<R: RowsRun> {
    run: R,
    classes: usize,
}

impl<R: RowsRun> PlateForward<R> {
    /// The forward pass over `run`, whose slots have `classes` logits each.
    pub fn new(run: R, classes: usize) -> Self {
        Self { run, classes }
    }
}

impl<R: RowsRun> Forward for PlateForward<R> {
    fn forward(&mut self, jobs: &[&InferJob]) -> Result<Vec<Outputs>, Fault> {
        let mut buffer = Vec::new();
        let cut = run_batch(&mut self.run, jobs, &mut buffer)?;
        let slots = cut.row_len / self.classes.max(1);
        cut.per_job
            .iter()
            .map(|&(n, rows)| {
                let (mut indices, mut scores) = (Vec::new(), Vec::new());
                for image in rows.chunks(cut.row_len) {
                    let one = read(image, self.classes).map_err(|e| fault(&e))?;
                    indices.extend(one.indices);
                    scores.extend(one.scores);
                }
                let shape = vec![dim(n), dim(slots)];
                Ok(vec![
                    int32("indices", shape.clone(), &indices),
                    fp32("scores", shape, &scores),
                ])
            })
            .collect()
    }
}

/// SCRFD: the nine head tensors of the shipped graph, split from the session's cell rows.
pub struct ScrfdForward<R: RowsRun> {
    run: R,
    spec: ScrfdSpec,
    input_hw: (usize, usize),
}

impl<R: RowsRun> ScrfdForward<R> {
    /// The forward pass over `run`, a detector of `spec` at `input_hw`.
    pub fn new(run: R, spec: ScrfdSpec, input_hw: (usize, usize)) -> Self {
        Self {
            run,
            spec,
            input_hw,
        }
    }
}

impl<R: RowsRun> Forward for ScrfdForward<R> {
    fn forward(&mut self, jobs: &[&InferJob]) -> Result<Vec<Outputs>, Fault> {
        let mut buffer = Vec::new();
        let cut = run_batch(&mut self.run, jobs, &mut buffer)?;
        Ok(cut
            .per_job
            .iter()
            .map(|&(n, rows)| {
                let heads = Heads::split(&self.spec, self.input_hw, rows, n);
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
            })
            .collect())
    }
}

/// The OCR detector: each image's probability map, the sixteen phases of a cell put in place.
pub struct OcrDetForward<R: RowsRun> {
    run: R,
}

impl<R: RowsRun> OcrDetForward<R> {
    /// The forward pass over `run`.
    pub fn new(run: R) -> Self {
        Self { run }
    }
}

impl<R: RowsRun> Forward for OcrDetForward<R> {
    fn forward(&mut self, jobs: &[&InferJob]) -> Result<Vec<Outputs>, Fault> {
        let first = jobs.first().and_then(|j| j.inputs.first());
        let (h, w) = match first.map(|i| i.shape.as_slice()) {
            Some([_, 3, h, w]) => (
                usize::try_from(*h).unwrap_or(0),
                usize::try_from(*w).unwrap_or(0),
            ),
            other => {
                return Err(Fault::Failed(format!(
                    "a detector input of shape {other:?}"
                )));
            }
        };
        let mut buffer = Vec::new();
        let cut = run_batch(&mut self.run, jobs, &mut buffer)?;
        Ok(cut
            .per_job
            .iter()
            .map(|&(n, rows)| {
                let map: Vec<f32> = rows
                    .chunks(cut.row_len)
                    .flat_map(|cells| unshuffle_map(cells, (h, w)))
                    .collect();
                vec![fp32("fetch_name_0", vec![dim(n), 1, dim(h), dim(w)], &map)]
            })
            .collect())
    }
}

/// The OCR recogniser: the best class of each time step and its probability.
pub struct OcrRecForward<R: RowsRun> {
    run: R,
    classes: usize,
    padded: usize,
}

impl<R: RowsRun> OcrRecForward<R> {
    /// The forward pass over `run`, whose rows carry `classes` of `padded` columns.
    pub fn new(run: R, (classes, padded): (usize, usize)) -> Self {
        Self {
            run,
            classes,
            padded,
        }
    }
}

impl<R: RowsRun> Forward for OcrRecForward<R> {
    fn forward(&mut self, jobs: &[&InferJob]) -> Result<Vec<Outputs>, Fault> {
        let mut buffer = Vec::new();
        let cut = run_batch(&mut self.run, jobs, &mut buffer)?;
        let steps = cut.row_len / self.padded.max(1);
        Ok(cut
            .per_job
            .iter()
            .map(|&(n, rows)| {
                let (indices, scores) = best_classes(rows, (self.classes, self.padded));
                let indices: Vec<i32> = indices
                    .into_iter()
                    .map(|i| i32::try_from(i).unwrap_or(i32::MAX))
                    .collect();
                let shape = vec![dim(n), dim(steps)];
                vec![
                    int32("indices", shape.clone(), &indices),
                    fp32("scores", shape, &scores),
                ]
            })
            .collect())
    }
}

impl RowsRun for vit_rs::exec::DeviceSession {
    fn rows(
        &mut self,
        trailing: &[i64],
        batch: usize,
        parts: &[DeviceSource],
    ) -> Result<Vec<f32>, Fault> {
        let size = match trailing {
            [3, h, w] if h == w => usize::try_from(*h).unwrap_or(0),
            other => return Err(Fault::Failed(format!("a PE input of shape {other:?}"))),
        };
        self.run_from_device(size, batch, parts)
            .map_err(|e| fault(&e))
    }
}

impl RowsRun for vit_rs::clip::DeviceSession {
    fn rows(
        &mut self,
        _trailing: &[i64],
        batch: usize,
        parts: &[DeviceSource],
    ) -> Result<Vec<f32>, Fault> {
        self.run_image_from_device(batch, parts)
            .map_err(|e| fault(&e))
    }
}

impl RowsRun for vit_rs::cct::exec::DeviceSession {
    fn rows(
        &mut self,
        _trailing: &[i64],
        batch: usize,
        parts: &[DeviceSource],
    ) -> Result<Vec<f32>, Fault> {
        self.run_from_device(batch, parts).map_err(|e| fault(&e))
    }
}

impl RowsRun for faces_rs::exec::DeviceSession {
    fn rows(
        &mut self,
        _trailing: &[i64],
        batch: usize,
        parts: &[DeviceSource],
    ) -> Result<Vec<f32>, Fault> {
        self.run_from_device(batch, parts).map_err(|e| fault(&e))
    }
}

impl RowsRun for ppocr_rs::exec::DeviceSession {
    fn rows(
        &mut self,
        trailing: &[i64],
        batch: usize,
        parts: &[DeviceSource],
    ) -> Result<Vec<f32>, Fault> {
        let dims: Vec<usize> = trailing
            .iter()
            .map(|&d| usize::try_from(d).unwrap_or(0))
            .collect();
        let shape = match dims.as_slice() {
            [3, 48, w] => Shape::rec(*w),
            [3, h, w] => Shape::det(*h, *w),
            other => {
                return Err(Fault::Failed(format!("an OCR input of shape {other:?}")));
            }
        }
        .map_err(|e| fault(&e))?;
        self.run_from_device(shape, batch, parts)
            .map_err(|e| fault(&e))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::wired::test_support::{job_of, rows_of_run};

    #[test]
    fn embeddings_are_cut_per_call_in_call_order() {
        let a = job_of(1, &[2, 3, 2, 2], 100);
        let b = job_of(2, &[1, 3, 2, 2], 200);
        let (run, seen) = rows_of_run(4);
        let mut forward = EmbedForward::new(run, "image_embeddings");
        let out = forward.forward(&[&a, &b]).expect("answers");
        assert_eq!(out[0][0].shape, [2, 4]);
        assert_eq!(out[1][0].shape, [1, 4]);
        assert_eq!(out[0][0].name, "image_embeddings");
        // the run saw one batch of three images, the calls' ranges in order
        assert_eq!(seen.lock().expect("lock").as_slice(), [(3, vec![100, 200])]);
        // call two's row is the third image of the run
        let third = f32::from_le_bytes(out[1][0].data[..4].try_into().expect("4 bytes"));
        assert_eq!(third, 2.0);
    }
}
