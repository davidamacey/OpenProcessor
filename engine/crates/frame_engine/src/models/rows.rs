//! The families whose session answers an output buffer of `f32` rows (the vision towers, the plate
//! reader, the face and text networks): one [`RowsRun`] over the family's device session, one
//! [`Forward`] per way the rows become the model server's tensors.
//!
//! A call carries `n` images; the calls of a batch are copied one after another into the session's
//! input and run as one batch, then the output rows are cut back per call. Every
//! [`Forward`] here only names, shapes and types what the session's rows already hold, so the
//! numbers are the session's: the crates prove them against their references.

use faces_rs::scrfd::{Heads, ScrfdSpec};
use gpu_nn::net::cuda::{DeviceSource, ImageRows};
use gpu_runtime::Fault;
use ppocr_rs::buckets::Shape;
use ppocr_rs::decode::unshuffle_map;
use vit_rs::cct::decode::read;

use super::floors::FloorGuard;
use super::job::{InferJob, Outputs};
use super::wired::{Forward, dim, fault, first_input_hw, first_inputs, fp32, int32, split_rows};
use crate::branches::faces::cells::{self, CellImage};
use crate::branches::faces::scrfd::order_rows;

/// The strides of the SCRFD heads, as the tracked config names its outputs (`score_8` ...).
const STRIDES: [usize; 3] = [8, 16, 32];

/// Each output row's best index and value, `[batch][rows]` each ([`RowsRun::best_rows`]).
pub type BestRows = (Vec<u32>, Vec<f32>);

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

    /// The cells of the output at or above the floor this session was built to gather, for each
    /// of the `batch` images, with that floor; `None` when the session has no compact read (the
    /// caller then reads the rows in full). A session that answers `None` has run nothing.
    ///
    /// # Errors
    ///
    /// The session's failure, as the runtime's [`Fault`].
    fn compact_rows(
        &mut self,
        _trailing: &[i64],
        _batch: usize,
        _parts: &[DeviceSource],
    ) -> Result<Option<(f32, Vec<ImageRows>)>, Fault> {
        Ok(None)
    }

    /// For every output row of the `batch` images, its maximum and the lowest index of it, taken
    /// where the output is (on the card for a device session), so the rows themselves never cross to
    /// the host: `[batch][rows]` indices and values. `None` when the session has no such read. A row
    /// with nothing comparable (every value NaN) answers `(u32::MAX, -inf)`.
    ///
    /// # Errors
    ///
    /// The session's failure, as the runtime's [`Fault`].
    fn best_rows(
        &mut self,
        _trailing: &[i64],
        _batch: usize,
        _parts: &[DeviceSource],
    ) -> Result<Option<BestRows>, Fault> {
        Ok(None)
    }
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

    fn compact_rows(
        &mut self,
        trailing: &[i64],
        batch: usize,
        parts: &[DeviceSource],
    ) -> Result<Option<(f32, Vec<ImageRows>)>, Fault> {
        (**self).compact_rows(trailing, batch, parts)
    }

    fn best_rows(
        &mut self,
        trailing: &[i64],
        batch: usize,
        parts: &[DeviceSource],
    ) -> Result<Option<BestRows>, Fault> {
        (**self).best_rows(trailing, batch, parts)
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

/// SCRFD: the nine head tensors of the shipped graph, split from the session's cell rows, or, for
/// a call that asks for [`cells::NAMES`], the cells at or above the session's floor. The anchor grid
/// is the batch's own input shape, one of the shapes the session was built for.
///
/// A call that asks for cells is always answered: by the session's compact read when it has one and
/// every call of the batch asks for cells, else from the full read as images that hold every cell.
pub struct ScrfdForward<R: RowsRun> {
    run: R,
    spec: ScrfdSpec,
    // lives as long as the session: the engine's floor table forgets the floor when it is dropped
    _offer: Option<FloorGuard>,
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

    /// The compact read of every call of `jobs`, answered per call; `None` when the session has
    /// none.
    fn compact(&mut self, jobs: &[&InferJob]) -> Result<Option<Vec<Outputs>>, Fault> {
        let (parts, rows) = first_inputs(jobs)?;
        let batch: usize = rows.iter().sum();
        let trailing = jobs
            .first()
            .and_then(|j| j.inputs.first())
            .and_then(|i| i.shape.get(1..))
            .unwrap_or(&[]);
        let Some((floor, images)) = self.run.compact_rows(trailing, batch, &parts)? else {
            return Ok(None);
        };
        if images.len() != batch {
            return Err(Fault::Failed(format!(
                "{} images read for {batch}",
                images.len()
            )));
        }
        let mut images = images.into_iter();
        let mut answers = Vec::with_capacity(rows.len());
        for n in rows {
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
        Ok(Some(answers))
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
        if asks.iter().all(|a| *a)
            && let Some(answers) = self.compact(jobs)?
        {
            return Ok(answers);
        }
        let mut buffer = Vec::new();
        let cut = run_batch(&mut self.run, jobs, &mut buffer)?;
        Ok(cut
            .per_job
            .iter()
            .zip(&asks)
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
}

/// The OCR detector: each image's probability map, the sixteen phases of a cell put in place.
pub struct OcrDetForward<R: RowsRun> {
    run: R,
    shuffled: bool,
}

impl<R: RowsRun> OcrDetForward<R> {
    /// The forward pass over `run`, whose rows are the cells of the `rust` executor's kernel.
    pub fn new(run: R) -> Self {
        Self {
            run,
            shuffled: true,
        }
    }

    /// The same over a run whose rows already are the map, a pixel after another (the TensorRT
    /// executor's engine writes the network's own output layout): the cells are not put in place.
    #[must_use]
    pub fn unshuffled(self) -> Self {
        Self {
            shuffled: false,
            ..self
        }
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
                let map: Vec<f32> = if self.shuffled {
                    rows.chunks(cut.row_len)
                        .flat_map(|cells| unshuffle_map(cells, (h, w)))
                        .collect()
                } else {
                    rows.to_vec()
                };
                vec![fp32("fetch_name_0", vec![dim(n), 1, dim(h), dim(w)], &map)]
            })
            .collect())
    }
}

/// The OCR recogniser: the best class of each time step and its probability, taken by the session
/// on the card ([`RowsRun::best_rows`]); the probabilities are never copied back on this path.
pub struct OcrRecForward<R: RowsRun> {
    run: R,
    classes: usize,
}

impl<R: RowsRun> OcrRecForward<R> {
    /// The forward pass over `run`, whose rows carry `classes` real classes (then zero padding).
    pub fn new(run: R, classes: usize) -> Self {
        Self { run, classes }
    }
}

impl<R: RowsRun> Forward for OcrRecForward<R> {
    fn forward(&mut self, jobs: &[&InferJob]) -> Result<Vec<Outputs>, Fault> {
        let (parts, rows) = first_inputs(jobs)?;
        let batch: usize = rows.iter().sum();
        let first = jobs
            .first()
            .and_then(|j| j.inputs.first())
            .ok_or_else(|| Fault::Failed("a batch of no calls".into()))?;
        let trailing = first.shape.get(1..).unwrap_or(&[]);
        let Some((indices, scores)) = self.run.best_rows(trailing, batch, &parts)? else {
            return Err(Fault::Failed(
                "the recogniser's session has no best-class read".into(),
            ));
        };
        if batch == 0
            || indices.is_empty()
            || indices.len() != scores.len()
            || !indices.len().is_multiple_of(batch)
        {
            return Err(Fault::Failed(format!(
                "{} best classes and {} scores for {batch} images",
                indices.len(),
                scores.len()
            )));
        }
        let steps = indices.len() / batch;
        // The rows are probabilities: a padded column (zero) is never above a real one, so the best
        // is a real class unless a row holds nothing comparable (every value NaN, or minus infinity),
        // which answers class 0 at minus infinity, as a first maximum over the real classes does.
        let (indices, scores): (Vec<i32>, Vec<f32>) = indices
            .into_iter()
            .zip(scores)
            .map(|(i, s)| match usize::try_from(i) {
                Ok(c) if c < self.classes => (i32::try_from(i).unwrap_or(i32::MAX), s),
                _ => (0, f32::NEG_INFINITY),
            })
            .unzip();
        let mut at = 0;
        Ok(rows
            .iter()
            .map(|&n| {
                let span = at..at + n * steps;
                at += n * steps;
                let shape = vec![dim(n), dim(steps)];
                vec![
                    int32("indices", shape.clone(), &indices[span.clone()]),
                    fp32("scores", shape, &scores[span]),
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

    fn best_rows(
        &mut self,
        trailing: &[i64],
        batch: usize,
        parts: &[DeviceSource],
    ) -> Result<Option<BestRows>, Fault> {
        let shape = match trailing {
            [3, 48, w] => Shape::rec(usize::try_from(*w).unwrap_or(0)),
            other => {
                return Err(Fault::Failed(format!(
                    "a recogniser input of shape {other:?}"
                )));
            }
        }
        .map_err(|e| fault(&e))?;
        self.best_classes_from_device(shape, batch, parts)
            .map(Some)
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

    /// A detector session over `images` of 64 x 64 inputs (84 cells of 30 floats each): the rows
    /// of image `k` are `k + c / 1000` for cell `c`, and its compact read is `compact`.
    struct Detector {
        compact: Option<(f32, Vec<ImageRows>)>,
        compact_asked: usize,
        rows_asked: usize,
    }

    const CELLS: usize = 8 * 8 + 4 * 4 + 2 * 2;

    fn cell_rows(image: usize) -> Vec<f32> {
        (0..CELLS * 30)
            .map(|v| image as f32 + (v / 30) as f32 / 1000.0)
            .collect()
    }

    impl RowsRun for Detector {
        fn rows(
            &mut self,
            _trailing: &[i64],
            batch: usize,
            _parts: &[DeviceSource],
        ) -> Result<Vec<f32>, Fault> {
            self.rows_asked += 1;
            Ok((0..batch).flat_map(cell_rows).collect())
        }

        fn compact_rows(
            &mut self,
            _trailing: &[i64],
            _batch: usize,
            _parts: &[DeviceSource],
        ) -> Result<Option<(f32, Vec<ImageRows>)>, Fault> {
            self.compact_asked += 1;
            Ok(self.compact.clone())
        }
    }

    fn spec_fn() -> ScrfdSpec {
        let manifest = faces_rs::manifest::Manifest::parse(include_str!(
            "../../../faces_rs/tests/fixtures/tiny_scrfd/model.json"
        ))
        .expect("the tiny detector's manifest");
        ScrfdSpec::from_manifest(&manifest).expect("its spec")
    }

    fn call(id: u64, images: i64, asks_cells: bool) -> InferJob {
        let mut job = job_of(id, &[images, 3, 64, 64], 0x1000 * id);
        job.outputs = if asks_cells {
            cells::NAMES.iter().map(|n| (*n).to_owned()).collect()
        } else {
            ["score_8", "bbox_8", "kps_8"]
                .iter()
                .map(|n| (*n).to_owned())
                .collect()
        };
        job
    }

    fn kept(ids: &[u32]) -> ImageRows {
        let values = ids
            .iter()
            .flat_map(|id| (0..30).map(move |j| *id as f32 + j as f32 / 100.0))
            .collect();
        ImageRows::Kept(gpu_nn::net::cuda::KeptRows {
            ids: ids.to_vec(),
            values,
        })
    }

    fn answer_of(out: &Outputs) -> Vec<CellImage> {
        cells::read(out).expect("a compact answer")
    }

    #[test]
    fn a_call_that_asks_for_cells_gets_the_sessions_compact_read_ordered_and_split_per_call() {
        let whole = cell_rows(2);
        let run = Detector {
            // image 0 has its cells out of order and one cell twice (both anchors' columns)
            compact: Some((
                0.3,
                vec![
                    kept(&[9, 3, 9, 40]),
                    kept(&[]),
                    ImageRows::Whole(whole.clone()),
                ],
            )),
            compact_asked: 0,
            rows_asked: 0,
        };
        let mut forward = ScrfdForward::new(run, spec_fn());
        let (a, b) = (call(1, 2, true), call(2, 1, true));
        let out = forward.forward(&[&a, &b]).expect("answers");
        assert_eq!(out.len(), 2);
        let first = answer_of(&out[0]);
        assert_eq!(first.len(), 2, "two images in call one");
        assert_eq!(
            (first[0].floor, first[0].ids.clone()),
            (0.3, vec![3, 9, 40])
        );
        assert_eq!(first[0].values.len(), 3 * 30);
        assert_eq!(
            first[0].values[..2],
            [3.0, 3.01],
            "cell 3's values come with it"
        );
        assert_eq!((first[1].floor, first[1].ids.len()), (0.3, 0));
        let second = answer_of(&out[1]);
        assert_eq!(second.len(), 1);
        assert_eq!(
            (second[0].floor, second[0].ids.len()),
            (0.0, CELLS),
            "whole"
        );
        assert_eq!(second[0].values, whole);
        assert_eq!((forward.run.compact_asked, forward.run.rows_asked), (1, 0));
    }

    #[test]
    fn a_session_with_no_compact_read_answers_a_call_for_cells_with_every_cell() {
        let run = Detector {
            compact: None,
            compact_asked: 0,
            rows_asked: 0,
        };
        let mut forward = ScrfdForward::new(run, spec_fn());
        let a = call(1, 2, true);
        let out = forward.forward(&[&a]).expect("answers");
        let images = answer_of(&out[0]);
        assert_eq!(images.len(), 2);
        for (k, image) in images.iter().enumerate() {
            assert_eq!(image.floor, 0.0);
            assert_eq!(image.ids, (0..CELLS as u32).collect::<Vec<_>>());
            assert_eq!(image.values, cell_rows(k), "image {k}");
        }
        assert_eq!((forward.run.compact_asked, forward.run.rows_asked), (1, 1));
    }

    #[test]
    fn a_call_for_the_grid_never_touches_the_compact_read() {
        let run = Detector {
            compact: Some((0.3, vec![kept(&[1])])),
            compact_asked: 0,
            rows_asked: 0,
        };
        let mut forward = ScrfdForward::new(run, spec_fn());
        let a = call(1, 1, false);
        let out = forward.forward(&[&a]).expect("answers");
        assert_eq!(out[0].len(), 9, "the nine head tensors");
        assert_eq!(out[0][0].name, "score_8");
        assert_eq!(out[0][0].shape, [1, 64 * 2, 1]);
        assert!(!cells::is_compact(&out[0]));
        assert_eq!((forward.run.compact_asked, forward.run.rows_asked), (0, 1));
    }

    #[test]
    fn a_batch_of_a_call_for_cells_and_a_call_for_the_grid_reads_in_full_and_answers_each_its_own()
    {
        let run = Detector {
            compact: Some((0.3, vec![kept(&[1]), kept(&[2])])),
            compact_asked: 0,
            rows_asked: 0,
        };
        let mut forward = ScrfdForward::new(run, spec_fn());
        let (grid, compact) = (call(1, 1, false), call(2, 1, true));
        let out = forward.forward(&[&grid, &compact]).expect("answers");
        assert_eq!(out[0].len(), 9);
        let images = answer_of(&out[1]);
        assert_eq!(
            images[0].values,
            cell_rows(1),
            "the second image of the read"
        );
        assert_eq!((forward.run.compact_asked, forward.run.rows_asked), (0, 1));
    }

    #[test]
    fn a_compact_read_of_the_wrong_number_of_images_fails_the_call() {
        let run = Detector {
            compact: Some((0.3, vec![kept(&[1])])),
            compact_asked: 0,
            rows_asked: 0,
        };
        let mut forward = ScrfdForward::new(run, spec_fn());
        let a = call(1, 2, true);
        assert!(forward.forward(&[&a]).is_err());
    }

    /// A 640 x 640 image's cells for the host-time measurement: low-noise scores and twelve faces'
    /// worth of cells scoring 0.6 to 0.99, spread over the grid.
    fn synthetic_image(seed: usize) -> Vec<f32> {
        let cells: usize = [8, 16, 32].iter().map(|s| (640 / s) * (640 / s)).sum();
        let mut rows = vec![0f32; cells * 30];
        let mut x = seed as u32 + 1;
        let mut next = move || {
            x = x.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (x >> 8) as f32 / (1u32 << 24) as f32
        };
        for cell in rows.chunks_mut(30) {
            cell[0] = next() * 0.08;
            cell[1] = cell[0] * 0.5;
            cell[2..].fill_with(&mut next);
        }
        for k in 0..12 {
            rows[((k * 677 + seed * 13) % cells) * 30 + k % 2] = 0.6 + 0.03 * k as f32;
        }
        rows
    }

    /// A recogniser session of `steps` rows of `padded` probabilities per image whose best of each
    /// row is class `(image + step) % classes` at `0.5`; it counts the full reads.
    struct Recogniser {
        steps: usize,
        classes: usize,
        padded: usize,
        rows_asked: usize,
    }

    impl RowsRun for Recogniser {
        fn rows(
            &mut self,
            _trailing: &[i64],
            batch: usize,
            _parts: &[DeviceSource],
        ) -> Result<Vec<f32>, Fault> {
            self.rows_asked += 1;
            let mut out = vec![0.0; batch * self.steps * self.padded];
            for (r, row) in out.chunks_mut(self.padded).enumerate() {
                let (image, step) = (r / self.steps, r % self.steps);
                row[..self.classes].fill(0.5 / self.classes as f32);
                row[(image + step) % self.classes] = 0.5;
            }
            Ok(out)
        }

        fn best_rows(
            &mut self,
            _trailing: &[i64],
            batch: usize,
            _parts: &[DeviceSource],
        ) -> Result<Option<BestRows>, Fault> {
            let indices = (0..batch * self.steps)
                .map(|r| ((r / self.steps + r % self.steps) % self.classes) as u32)
                .collect::<Vec<_>>();
            let scores = vec![0.5; indices.len()];
            Ok(Some((indices, scores)))
        }
    }

    fn i32s(out: &Outputs, at: usize) -> Vec<i32> {
        out[at]
            .data
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| i32::from_le_bytes(*b))
            .collect()
    }

    #[test]
    fn the_recogniser_takes_each_steps_best_class_from_the_session_never_its_rows() {
        let run = Recogniser {
            steps: 3,
            classes: 5,
            padded: 8,
            rows_asked: 0,
        };
        let mut forward = OcrRecForward::new(run, 5);
        let (a, b) = (
            job_of(1, &[2, 3, 48, 64], 100),
            job_of(2, &[1, 3, 48, 64], 200),
        );
        let out = forward.forward(&[&a, &b]).expect("answers");
        assert_eq!(
            forward.run.rows_asked, 0,
            "the probabilities were read back"
        );
        assert_eq!(out[0][0].name, "indices");
        assert_eq!(out[0][0].shape, [2, 3]);
        assert_eq!(i32s(&out[0], 0), [0, 1, 2, 1, 2, 3]);
        assert_eq!(out[1][1].name, "scores");
        assert_eq!(out[1][1].shape, [1, 3]);
        assert_eq!(i32s(&out[1], 0), [2, 3, 4]);
    }

    /// A session answering `rows` in full and, when it has them, the kept cells.
    struct One(Vec<f32>, Option<ImageRows>);

    impl RowsRun for One {
        fn rows(
            &mut self,
            _trailing: &[i64],
            _batch: usize,
            _parts: &[DeviceSource],
        ) -> Result<Vec<f32>, Fault> {
            Ok(self.0.clone())
        }

        fn compact_rows(
            &mut self,
            _trailing: &[i64],
            _batch: usize,
            _parts: &[DeviceSource],
        ) -> Result<Option<(f32, Vec<ImageRows>)>, Fault> {
            Ok(self.1.take().map(|k| (0.3, vec![k])))
        }
    }

    /// The cells of `rows` with an anchor at or above 0.3, as the card's read gathers them.
    fn kept_of(rows: &[f32]) -> ImageRows {
        let (mut ids, mut values) = (Vec::new(), Vec::new());
        for (id, cell) in rows.chunks(30).enumerate() {
            if cell[..2].iter().any(|s| *s >= 0.3) {
                ids.push(id as u32);
                values.extend_from_slice(cell);
            }
        }
        ImageRows::Kept(gpu_nn::net::cuda::KeptRows { ids, values })
    }

    /// Microseconds per image of the forward pass and of the settle over `images`, and the faces
    /// found, asking for cells or for the grid.
    fn host_time(images: &[Vec<f32>], compact: bool) -> (f64, f64, usize) {
        use crate::branches::faces::{detector_calls, settle};
        use crate::wire::plan::FaceSpec;
        use std::time::Instant;

        let spec = FaceSpec {
            detector: "scrfd".into(),
            input_size: 640,
            recogniser: "arcface".into(),
            batch: 2,
            score_min: 0.5,
            nms: 0.4,
            max_faces: 128,
            coarse: 0,
            tile_side: 0,
            overlap: 0,
            regions: Vec::new(),
        };
        let calls = detector_calls(&spec, 640, 640).expect("calls");
        let (mut forward_s, mut settle_s, mut faces) = (0.0, 0.0, 0);
        for rows in images {
            let mut job = job_of(1, &[1, 3, 640, 640], 0x1000);
            job.outputs = if compact {
                cells::NAMES.iter().map(|n| (*n).to_owned()).collect()
            } else {
                crate::branches::faces::scrfd::OUTPUT_NAMES
                    .iter()
                    .map(|n| (*n).to_owned())
                    .collect()
            };
            // the session's answer is made outside the timed part
            let kept = compact.then(|| kept_of(rows));
            let mut forward = ScrfdForward::new(One(rows.clone(), kept), spec_fn());
            let t = Instant::now();
            let out = forward.forward(&[&job]).expect("answers");
            forward_s += t.elapsed().as_secs_f64();
            let t = Instant::now();
            let found = settle(&spec, 640, 640, &calls, &out).expect("settle");
            settle_s += t.elapsed().as_secs_f64();
            faces += found.dets.len();
        }
        let n = images.len() as f64;
        (forward_s * 1e6 / n, settle_s * 1e6 / n, faces)
    }

    /// The host's work per 640 x 640 image, before and after the compact read: the forward pass
    /// (the split of the cells into nine tensors and the copy into their bytes) and the settle
    /// (the bytes read back, the decode over the anchors and the suppression), on a synthetic
    /// image. The read from the card is in neither figure, but the copy of the full read's rows
    /// out of the session's block is in the first.
    ///
    /// `cargo test -p frame_engine --release --lib host_time -- --ignored --nocapture`
    #[test]
    #[ignore = "a measurement, run by hand in release mode"]
    fn host_time_of_the_full_read_against_the_compact_read() {
        let images: Vec<Vec<f32>> = (0..300).map(synthetic_image).collect();
        let (f0, s0, n0) = host_time(&images, false);
        let (f1, s1, n1) = host_time(&images, true);
        assert_eq!(n0, n1, "the same faces");
        eprintln!(
            "host time per 640x640 image over {} images (us): full read forward {f0:.0} + settle {s0:.0} = {:.0}; compact read forward {f1:.0} + settle {s1:.0} = {:.0}; faces {n0}",
            images.len(),
            f0 + s0,
            f1 + s1
        );
    }
}
