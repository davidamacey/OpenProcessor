//! The families whose session answers an output buffer of `f32` rows (the vision towers, the plate
//! reader, the face and text networks): one [`RowsRun`] over the family's device session, one
//! [`Forward`] per way the rows become the model server's tensors.
//!
//! A call carries `n` images; the calls of a batch are copied one after another into the session's
//! input and run as one batch, then the output rows are cut back per call. Every
//! [`Forward`] here only names, shapes and types what the session's rows already hold, so the
//! numbers are the session's: the crates prove them against their references.

use gpu_nn::net::cuda::{DeviceSource, ImageRows};
use gpu_runtime::Fault;
use ppocr_rs::decode::unshuffle_map;
use vit_rs::cct::decode::{read, read_probabilities};

use super::job::{InferJob, Outputs};
use super::wired::{
    Forward, Launch, Pending, dim, fault, first_inputs, fp32, fp32_bytes, fp32_of, int32,
    not_queued, split_rows,
};

mod landmarks;
mod scrfd;

pub use landmarks::{
    BlendshapeForward, COLUMNS, EXPRESSIONS, INPUT_BYTES, LANDMARKS, LandmarkForward, PRESENCE,
    Reduction,
};
pub use scrfd::ScrfdForward;

/// Each output row's best index and value, `[batch][rows]` each ([`RowsRun::best_rows`]).
pub type BestRows = (Vec<u32>, Vec<f32>);

/// A compact read's floor and each image's rows ([`RowsRun::compact_rows`]).
pub type CompactRows = (f32, Vec<ImageRows>);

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

    /// [`Self::rows`] split in two: the batch is queued on the card ([`Launch::Queued`]) and
    /// [`Self::finish_rows`] answers it. The default answers at once ([`Launch::Done`]).
    ///
    /// # Errors
    ///
    /// As [`Self::rows`].
    fn launch_rows(
        &mut self,
        trailing: &[i64],
        batch: usize,
        parts: &[DeviceSource],
    ) -> Result<Launch<Vec<f32>>, Fault> {
        self.rows(trailing, batch, parts).map(Launch::Done)
    }

    /// The output buffer of a batch [`Self::launch_rows`] queued.
    ///
    /// # Errors
    ///
    /// The session's failure; [`Fault::Failed`] for a batch this session did not queue (the
    /// default: a session that queues nothing).
    fn finish_rows(&mut self, pending: Pending) -> Result<Vec<f32>, Fault> {
        let _ = pending;
        Err(not_queued())
    }

    /// [`Self::compact_rows`] split in two, as [`Self::launch_rows`]; `None` when the session has
    /// no compact read (nothing was run).
    ///
    /// # Errors
    ///
    /// As [`Self::compact_rows`].
    fn launch_compact(
        &mut self,
        trailing: &[i64],
        batch: usize,
        parts: &[DeviceSource],
    ) -> Result<Option<Launch<CompactRows>>, Fault> {
        Ok(self.compact_rows(trailing, batch, parts)?.map(Launch::Done))
    }

    /// The compact answer of a batch [`Self::launch_compact`] queued.
    ///
    /// # Errors
    ///
    /// As [`Self::finish_rows`].
    fn finish_compact(&mut self, pending: Pending) -> Result<CompactRows, Fault> {
        let _ = pending;
        Err(not_queued())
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

    fn launch_rows(
        &mut self,
        trailing: &[i64],
        batch: usize,
        parts: &[DeviceSource],
    ) -> Result<Launch<Vec<f32>>, Fault> {
        (**self).launch_rows(trailing, batch, parts)
    }

    fn finish_rows(&mut self, pending: Pending) -> Result<Vec<f32>, Fault> {
        (**self).finish_rows(pending)
    }

    fn launch_compact(
        &mut self,
        trailing: &[i64],
        batch: usize,
        parts: &[DeviceSource],
    ) -> Result<Option<Launch<CompactRows>>, Fault> {
        (**self).launch_compact(trailing, batch, parts)
    }

    fn finish_compact(&mut self, pending: Pending) -> Result<CompactRows, Fault> {
        (**self).finish_compact(pending)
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
    let batched = Batched::of(jobs)?;
    *buffer = run.rows(batched.trailing, batched.batch, &batched.parts)?;
    cut(buffer, &batched.rows)
}

/// The calls of a batch as one session batch: their device ranges, rows per call, total rows and
/// the input shape after the batch dimension.
struct Batched<'a> {
    parts: Vec<DeviceSource>,
    rows: Vec<usize>,
    batch: usize,
    trailing: &'a [i64],
}

impl<'a> Batched<'a> {
    fn of(jobs: &[&'a InferJob]) -> Result<Self, Fault> {
        let (parts, rows) = first_inputs(jobs)?;
        let batch: usize = rows.iter().sum();
        let first = jobs
            .first()
            .and_then(|j| j.inputs.first())
            .ok_or_else(|| Fault::Failed("a batch of no calls".into()))?;
        Ok(Self {
            parts,
            rows,
            batch,
            trailing: first.shape.get(1..).unwrap_or(&[]),
        })
    }
}

/// `buffer`, the output of calls of `rows` rows each, cut back per call.
fn cut<'a>(buffer: &'a [f32], rows: &[usize]) -> Result<Cut<'a>, Fault> {
    let batch: usize = rows.iter().sum();
    if batch == 0 || buffer.is_empty() || !buffer.len().is_multiple_of(batch) {
        return Err(Fault::Failed(format!(
            "{} output values for {batch} images",
            buffer.len()
        )));
    }
    let row_len = buffer.len() / batch;
    let pieces = split_rows(buffer, rows, row_len)?;
    Ok(Cut {
        per_job: rows.iter().copied().zip(pieces).collect(),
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
    values: SlotValues,
}

/// What a reader's session answers for each class of a slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SlotValues {
    /// Before the softmax: the rust executor's session.
    Logits,
    /// After it: the TensorRT engine, whose graph ends in the source's own softmax
    /// (`export/trt/sources/plate.py`).
    Probabilities,
}

impl<R: RowsRun> PlateForward<R> {
    /// The forward pass over `run`, whose slots have `classes` `values` each.
    pub fn new(run: R, classes: usize, values: SlotValues) -> Self {
        Self {
            run,
            classes,
            values,
        }
    }
}

impl<R: RowsRun> Forward for PlateForward<R> {
    fn forward(&mut self, jobs: &[&InferJob]) -> Result<Vec<Outputs>, Fault> {
        let mut buffer = Vec::new();
        let cut = run_batch(&mut self.run, jobs, &mut buffer)?;
        let slots = cut.row_len / self.classes.max(1);
        let read = match self.values {
            SlotValues::Logits => read,
            SlotValues::Probabilities => read_probabilities,
        };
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
        let batched = Batched::of(jobs)?;
        let rows = self
            .run
            .rows(batched.trailing, batched.batch, &batched.parts)?;
        let row_len = cut(&rows, &batched.rows)?.row_len;
        let maps: Vec<f32> = if self.shuffled {
            rows.chunks(row_len)
                .flat_map(|cells| unshuffle_map(cells, (h, w)))
                .collect()
        } else {
            rows
        };
        // a map is megabytes: the calls share the one buffer, each its own part of it
        let maps = fp32_bytes(maps);
        let per_image = maps.len() / batched.batch;
        let mut at = 0;
        Ok(batched
            .rows
            .iter()
            .map(|&n| {
                let map = maps.slice(at..at + n * per_image);
                at += n * per_image;
                vec![fp32_of(
                    "fetch_name_0",
                    vec![dim(n), 1, dim(h), dim(w)],
                    map,
                )]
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::branches::faces::cells::{self, CellImage};
    use crate::models::wired::test_support::{job_of, rows_of_run};
    use faces_rs::scrfd::ScrfdSpec;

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

    /// A reader session whose every slot answers `slot`.
    struct Slots(&'static [f32]);

    impl RowsRun for Slots {
        fn rows(
            &mut self,
            _trailing: &[i64],
            batch: usize,
            _parts: &[DeviceSource],
        ) -> Result<Vec<f32>, Fault> {
            Ok(self.0.repeat(batch))
        }
    }

    fn slot_scores(slot: &'static [f32], values: SlotValues) -> Result<Vec<f32>, Fault> {
        let job = job_of(1, &[1, 3, 2, 2], 100);
        let out = PlateForward::new(Slots(slot), slot.len(), values).forward(&[&job])?;
        assert_eq!(out[0][1].name, "scores");
        Ok(out[0][1]
            .data
            .chunks(4)
            .map(|b| f32::from_le_bytes(b.try_into().expect("4 bytes")))
            .collect())
    }

    #[test]
    fn a_readers_softmax_is_taken_once_whichever_executor_ran_it() {
        // the logits of the same three probabilities
        const PROBABILITIES: [f32; 3] = [0.98, 0.01, 0.01];
        const LOGITS: [f32; 3] = [-0.020_202_707, -4.605_170_2, -4.605_170_2];
        let logits = slot_scores(&LOGITS, SlotValues::Logits).expect("a read");
        let own = slot_scores(&PROBABILITIES, SlotValues::Probabilities).expect("a read");
        assert!((logits[0] - 0.98).abs() < 1e-5, "{logits:?}");
        assert_eq!(own, [0.98]);
        assert!(slot_scores(&LOGITS, SlotValues::Probabilities).is_err());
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

    /// A detector session whose output counts up from 0, and the address of the last one.
    #[derive(Default)]
    struct Counting {
        answered_at: usize,
    }

    impl RowsRun for Counting {
        fn rows(
            &mut self,
            trailing: &[i64],
            batch: usize,
            _parts: &[DeviceSource],
        ) -> Result<Vec<f32>, Fault> {
            let pixels = (trailing[1] * trailing[2]) as usize;
            let out: Vec<f32> = (0..batch * pixels).map(|v| v as f32).collect();
            self.answered_at = out.as_ptr() as usize;
            Ok(out)
        }
    }

    #[test]
    fn the_detectors_map_is_the_sessions_own_buffer_shared_by_the_calls_and_read_in_place() {
        use std::borrow::Cow;

        use crate::branches::fp32_values;

        let mut forward = OcrDetForward::new(Counting::default()).unshuffled();
        let (a, b) = (
            job_of(1, &[2, 3, 32, 64], 100),
            job_of(2, &[1, 3, 32, 64], 200),
        );
        let out = forward.forward(&[&a, &b]).expect("answers");
        let (first, second) = (&out[0][0], &out[1][0]);
        assert_eq!(first.shape, [2, 1, 32, 64]);
        assert_eq!(second.shape, [1, 1, 32, 64]);
        let at = forward.run.answered_at;
        assert_eq!(first.data.as_ptr() as usize, at, "the map was copied");
        assert_eq!(
            second.data.as_ptr() as usize,
            at + 2 * 32 * 64 * 4,
            "the second call's map starts behind the first call's two"
        );
        for (answer, from) in [(&out[0], 0), (&out[1], 2 * 32 * 64)] {
            let (_, values) = fp32_values(answer, "fetch_name_0").expect("read");
            assert!(matches!(values, Cow::Borrowed(_)), "the read copied it");
            let want: Vec<f32> = (from..from + values.len()).map(|v| v as f32).collect();
            assert_eq!(values[..], want[..]);
        }
    }

    #[test]
    fn the_cells_of_a_shuffled_map_are_put_in_place_per_image() {
        let mut forward = OcrDetForward::new(Counting::default());
        let (a, b) = (
            job_of(1, &[1, 3, 32, 64], 100),
            job_of(2, &[1, 3, 32, 64], 200),
        );
        let out = forward.forward(&[&a, &b]).expect("answers");
        for (k, answer) in out.iter().enumerate() {
            let cells: Vec<f32> = (0..32 * 64).map(|v| (k * 32 * 64 + v) as f32).collect();
            let want = fp32("m", vec![], &unshuffle_map(&cells, (32, 64)));
            assert_eq!(answer[0].data, want.data, "call {k}");
        }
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

    /// The faces found over `images`, asking for cells or for the grid.
    fn faces_found(images: &[Vec<f32>], compact: bool) -> usize {
        use crate::branches::faces::{detector_calls, settle};
        use crate::wire::plan::FaceSpec;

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
        let mut faces = 0;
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
            let kept = compact.then(|| kept_of(rows));
            let mut forward = ScrfdForward::new(One(rows.clone(), kept), spec_fn());
            let out = forward.forward(&[&job]).expect("answers");
            let found = settle(&spec, 640, 640, &calls, &out).expect("settle");
            faces += found.dets.len();
        }
        faces
    }

    /// The compact read finds the faces of the full read, on 20 synthetic images of 640 x 640.
    #[test]
    fn the_compact_read_finds_the_faces_of_the_full_read() {
        let images: Vec<Vec<f32>> = (0..20).map(synthetic_image).collect();
        let full = faces_found(&images, false);
        let compact = faces_found(&images, true);
        assert_eq!(full, compact, "the same faces");
        assert!(
            full > 0,
            "the synthetic images hold faces: two reads of nothing agree trivially"
        );
    }
}
