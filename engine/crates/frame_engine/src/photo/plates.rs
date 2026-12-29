//! The number plates of one photo (`EnginePlan::plates`), both rounds from the frame the photo still
//! holds: the detector in every search box, then the line reader on every plate worth reading.
//!
//! The boxes are the plan's own, the main detector's rows of some classes, or the whole frame, so the
//! detector's answer is settled before the first of them. Each box is cut and sent as
//! the branch `region` does it, each plate as the `ocr` branch's line reader takes a whole picture;
//! both go out through the late round's staging, within the photo's window. A call a model rejects,
//! or an answer that cannot be read, ends the plates `model_error` with what was found before it; the
//! photo goes on. What was read is a person's data and stands in no log line.

use std::sync::Arc;

use super::Stop;
use super::calls::{Answer, CallId};
use super::clock::{OCR_REC, REGION};
use super::cut::{Cut, plain_boxes, variant_rect};
use super::device::Device;
use super::engine;
use super::late::LateCall;
use super::rounds::Work;
use crate::branches::detect::OUTPUT;
use crate::branches::ocr::slots;
use crate::branches::plates::{
    Detected, PlateRow, PlatesAnswer, SearchBox, keep, search_boxes, text_of, to_read,
};
use crate::branches::region::{self, Found};
use crate::geometry::stored_box_rects;
use crate::wire::branch_status::{BranchState, MODEL_ERROR};
use crate::wire::plan::PlatesSpec;

/// The owner of the detector's calls: what the plan asks of its suppression goes to them.
pub(super) const SEARCH: &str = "plates";
/// The owner of the reader's calls, which have no suppression.
const READ: &str = "plates_read";

/// What a step of the plates gives: `Err` when a model gave nothing usable.
type Step<T> = Result<Result<T, BranchState>, Stop>;

impl<D: Device> Work<'_, D> {
    /// Finds and reads the plates `spec` asks for; `cut` holds the main detector's rows.
    ///
    /// # Errors
    ///
    /// A slice that cannot be staged, a launch job's failure, or a model server that is gone: each
    /// fails the photo.
    pub async fn run_plates(
        &mut self,
        spec: &PlatesSpec,
        cut: Option<&Cut>,
        frame: &Arc<D::Frame>,
    ) -> Result<PlatesAnswer, Stop> {
        let boxes = cut.map_or_else(Vec::new, |c| plain_boxes(None, &c.frame_boxes, self.size));
        let detected = cut.and_then(|cut| {
            Some(Detected {
                classes: cut.main_classes()?,
                scores: &cut.scores,
                boxes: &boxes,
            })
        });
        let areas = match search_boxes(spec, detected) {
            Ok(areas) => areas,
            Err(state) => return Ok(PlatesAnswer::none(state)),
        };
        let mut rows = match self.search_plates(spec, &areas, frame).await? {
            Ok(found) => keep(&areas, &found, &spec.rules),
            Err(state) => return Ok(PlatesAnswer::none(state)),
        };
        let state = match self.read_plates(spec, &mut rows, frame).await? {
            Ok(()) => BranchState::Ok,
            Err(state) => state,
        };
        Ok(PlatesAnswer { rows, state })
    }

    /// The outputs of a call, or why there are none.
    async fn plate_answer<T>(
        &mut self,
        id: CallId,
        read: impl FnOnce(&[gpu_frame::OutputTensor]) -> Result<T, String>,
    ) -> Result<Result<T, String>, Stop> {
        Ok(match self.calls.result(self.clock, id).await? {
            Answer::Outputs(out) => read(&out),
            Answer::Rejected(why) => Err(format!("model call failed: {why}")),
        })
    }

    /// Ends the calls of `owner` still out.
    fn plates_failed(&mut self, owner: &'static str, why: &str) -> BranchState {
        tracing::warn!("{owner}: {why}");
        self.calls.cancel(owner);
        BranchState::Error(MODEL_ERROR)
    }

    /// The detector in every one of `areas`: what it found in each, in 0 to 1 of the box.
    async fn search_plates(
        &mut self,
        spec: &PlatesSpec,
        areas: &[SearchBox],
        frame: &Arc<D::Frame>,
    ) -> Step<Vec<Found>> {
        let boxes: Vec<[f64; 4]> = areas.iter().map(|area| area.bbox).collect();
        let (w, h) = self.size;
        let canvases = stored_box_rects(&boxes, i64::from(w), i64::from(h))
            .into_iter()
            .map(|rect| region::canvas(&spec.detector, rect))
            .collect::<Result<Vec<_>, _>>()
            .map_err(engine)?;
        let calls = canvases.iter().map(|canvas| LateCall {
            call: (
                SEARCH,
                REGION,
                spec.detector.model.as_str(),
                canvas.input.clone(),
                &[OUTPUT],
            ),
            fill: Some(canvas.fill),
            resamples: vec![canvas.resample],
            stage: REGION,
        });
        let sent = self.late_round1(frame, calls.collect()).await?;
        let mut found = Vec::with_capacity(sent.len());
        for ((_, id), canvas) in sent.iter().zip(&canvases) {
            let read = |out: &[_]| region::settle(out, &spec.detector, canvas);
            match self.plate_answer(*id, read).await? {
                Ok(of_box) => found.push(of_box),
                Err(why) => return Ok(Err(self.plates_failed(SEARCH, &why))),
            }
        }
        Ok(Ok(found))
    }

    /// The reader on the plates of `rows` worth reading: each gets its text.
    async fn read_plates(
        &mut self,
        spec: &PlatesSpec,
        rows: &mut [PlateRow],
        frame: &Arc<D::Frame>,
    ) -> Step<()> {
        let places = to_read(rows, self.photo.1, &spec.rules);
        let mut rects = Vec::with_capacity(places.len());
        let mut calls = Vec::with_capacity(places.len());
        for &at in &places {
            let rect = variant_rect(rows[at].bbox, spec.rules.margin, self.size);
            let (input, resample) = slots::read_canvas(&spec.reader, rect).map_err(engine)?;
            rects.push(rect);
            calls.push(LateCall {
                call: (
                    READ,
                    OCR_REC,
                    spec.reader.model.as_str(),
                    input,
                    &slots::READER_OUTPUTS,
                ),
                fill: None,
                resamples: vec![resample],
                stage: OCR_REC,
            });
        }
        let sent = self.late_round1(frame, calls).await?;
        for ((_, id), (&at, rect)) in sent.iter().zip(places.iter().zip(rects)) {
            let read = |out: &[_]| slots::settle_line(out, &spec.reader, rect);
            match self.plate_answer(*id, read).await? {
                Ok(line) => {
                    let text = line.read.and_then(|l| text_of(&l, &spec.rules.text));
                    if let Some((text, score)) = text {
                        (rows[at].text, rows[at].text_score) = (text, score);
                    }
                }
                Err(why) => return Ok(Err(self.plates_failed(READ, &why))),
            }
        }
        Ok(Ok(()))
    }
}
