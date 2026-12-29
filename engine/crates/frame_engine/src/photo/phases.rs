//! The phases of one photo after its round-1 calls went out, in the order `_Rounds.run` of
//! `frame_engine/engine.py` gives them: the settle of the early branches, the conditions and the
//! late round 1, round 2 of the early branches (the renditions start after it), the settle and
//! round 2 of the late ones, then the finish of every branch. The `signals` job is the exception:
//! it needs only the frame, so it starts before the first settle.
//!
//! The detector's branches are always early; `faces` (with `face_embed` and `expressions`) and `ocr`
//! are early or late as the plan's `if_detected` makes them (`late.rs`). A branch is one or the
//! other, so each of their phases runs once, in its place. `expressions` with `given` faces needs no
//! settle: its round 2 follows the early branches'.

use std::sync::Arc;

use super::calls::CallId;
use super::cut::{Cut, OwnBoxes};
use super::derived_flow::{CutsInFlight, rendition_specs};
use super::device::Device;
use super::expressions::ExpressionRound2;
use super::faces::FaceRound2;
use super::quality::SignalsInFlight;
use super::renditions::RenditionsInFlight;
use super::rounds::{Round1, Round2, Work};
use super::text::TextRound2;
use super::{Runs, Stop};
use crate::branches::expressions::{faces_of, given_faces};
use crate::branches::faces::DetCall;
use crate::branches::faces::scrfd::Faces;
use crate::branches::ocr::Settled;
use crate::branches::ocr::ctc::CtcDecoder;
use crate::pipeline::Photo;
use crate::wire::EnginePlan;

/// The id of `owner`'s call among those sent.
pub(super) fn call_of(sent: &[(&str, CallId)], owner: &str) -> Option<CallId> {
    sent.iter().find(|(o, _)| *o == owner).map(|(_, id)| *id)
}

/// The ids of every call of `owner` among those sent, in order.
fn calls_of(sent: &[(&str, CallId)], owner: &str) -> Vec<CallId> {
    sent.iter()
        .filter(|(o, _)| *o == owner)
        .map(|(_, id)| *id)
        .collect()
}

/// What the settle of the conditional branches found: the faces and the text boxes.
#[derive(Default)]
struct Settles {
    faces: Option<Faces>,
    text: Option<Settled>,
}

/// What round 2 of the conditional branches left in flight.
#[derive(Default)]
struct Rounds2 {
    faces: Option<FaceRound2>,
    expressions: Option<ExpressionRound2>,
    text: Option<TextRound2>,
}

/// What the phases after round 1 left in flight, collected by [`Later::finish`]; `I` is the
/// device's region slice.
pub(super) struct Later<I> {
    /// Whether there were rectangles to cut (detected or stored).
    cut: bool,
    round2: Round2,
    faces: Option<FaceRound2>,
    expressions: Option<ExpressionRound2>,
    text: Option<TextRound2>,
    renditions: Option<RenditionsInFlight>,
    signals: Option<SignalsInFlight<I>>,
    cuts: CutsInFlight,
    embed_frame: Option<CallId>,
}

impl<D: Device> Work<'_, D> {
    /// Every phase after round 1 went out, up to the finish. The photo's own hold on `frame`
    /// ends here; jobs still running keep it to their wait.
    ///
    /// # Errors
    ///
    /// A stop of any of those phases.
    pub async fn after_round1<'p>(
        &mut self,
        photo: &'p Photo,
        runs: &Runs,
        mut round1: Round1<'p, D::Input>,
        mut sent: Vec<(&'static str, CallId)>,
        late: &[&'static str],
        frame: Arc<D::Frame>,
    ) -> Result<Later<D::Input>, Stop> {
        let plan = &photo.plan;
        let early = |b: &str| !late.contains(&b);
        let signals = if runs.signals {
            self.start_signals(&frame)?
        } else {
            None
        };
        let pose = self.settle_pose(&round1, &sent).await?;
        let turned = self.settle_obb(&round1, &sent).await?;
        let own = [
            pose.as_ref().map(|p| &p.detections),
            turned.as_ref().map(|o| &o.detections),
        ];
        let cut = self.settle_cut(photo, runs, &round1, &sent, own).await?;
        self.note_plain_boxes(photo, cut.as_ref());
        let settled = self
            .settle_conditional(plan, &mut round1.faces, &sent, early)
            .await?;
        let classes = cut.as_ref().and_then(Cut::main_classes);
        let running = self.check_conditions(plan, late, classes);
        let late_calls = round1
            .late
            .into_iter()
            .filter(|l| running.contains(&l.call.0))
            .collect();
        sent.extend(self.late_round1(&frame, late_calls).await?);
        let round2 = match &cut {
            Some(cut) => self.round2(plan, runs, cut, &frame).await?,
            None => Round2 {
                crop_calls: Vec::new(),
                picked: Vec::new(),
                classify: None,
                blur: None,
                exposure: None,
                jpegs: Vec::new(),
            },
        };
        let first = self.round2_conditional(plan, runs, settled, &frame).await?;
        let given = self.round2_given(plan, runs, &frame).await?;
        let renditions = self.start_renditions(&rendition_specs(photo), &frame)?;
        let cuts = self.start_cuts(&frame)?;
        let settled = self
            .settle_conditional(plan, &mut round1.faces, &sent, |b| !early(b))
            .await?;
        let then = self.round2_conditional(plan, runs, settled, &frame).await?;
        if let Some(spec) = &plan.plates {
            let plates = self.run_plates(spec, cut.as_ref(), &frame).await?;
            self.answers.plates = Some(plates);
        }
        drop(frame);
        Ok(Later {
            cut: cut.is_some(),
            round2,
            faces: first.faces.or(then.faces),
            expressions: first.expressions.or(then.expressions).or(given),
            text: first.text.or(then.text),
            renditions,
            signals,
            cuts,
            embed_frame: call_of(&sent, "embed_frame"),
        })
    }

    /// The rectangles round 2 cuts: the request's stored boxes, or the detector's settle followed by
    /// `own` (the pose model's boxes, then the oriented boxes), or (a plan with no detector) `own`
    /// alone when the plan cuts crops. With none, the crop vectors and classes stop
    /// (`dependency_failed`).
    async fn settle_cut(
        &mut self,
        photo: &Photo,
        runs: &Runs,
        round1: &Round1<'_, D::Input>,
        sent: &[(&'static str, CallId)],
        own: OwnBoxes<'_>,
    ) -> Result<Option<Cut>, Stop> {
        let cut = match &photo.boxes {
            Some(boxes) => Some(Cut::stored(
                boxes,
                self.size,
                runs.embed_crops || runs.crops,
            )?),
            None if runs.detect => self
                .settle_detect(&photo.plan, round1, sent)
                .await?
                .map(|d| Cut::detected(Some(&d), own, self.size)),
            None if runs.embed_crops || runs.classify_crops || runs.crops => {
                own.iter().any(Option::is_some).then(|| {
                    let mut cut = Cut::detected(None, own, self.size);
                    // a plan with no detector answers the sums only beside crop vectors or JPEGs
                    if !(runs.embed_crops || runs.crops) {
                        cut.blur = None;
                    }
                    cut
                })
            }
            None => None,
        };
        if cut.is_none() {
            self.stop_crops_without_boxes(runs);
        }
        Ok(cut)
    }

    /// The settle of the conditional branches `pick` selects, in branch order: the faces, then
    /// the text boxes. A branch that did not run or stopped settles to nothing.
    async fn settle_conditional(
        &mut self,
        plan: &EnginePlan,
        detector: &mut Vec<DetCall>,
        sent: &[(&'static str, CallId)],
        pick: impl Fn(&str) -> bool,
    ) -> Result<Settles, Stop> {
        let mut out = Settles::default();
        if pick("faces") {
            let calls = std::mem::take(detector);
            out.faces = self
                .settle_faces(plan, calls, calls_of(sent, "faces"))
                .await?;
        }
        if pick("ocr") {
            out.text = self.settle_ocr(plan, call_of(sent, "ocr")).await?;
        }
        Ok(out)
    }

    /// Round 2 of what `settled` holds, in branch order: the face warps, then the text lines.
    async fn round2_conditional(
        &mut self,
        plan: &EnginePlan,
        runs: &Runs,
        settled: Settles,
        frame: &Arc<D::Frame>,
    ) -> Result<Rounds2, Stop> {
        let mut out = Rounds2::default();
        if let Some(f) = &settled.faces {
            out.faces = Some(self.round2_faces(plan, runs, f, frame).await?);
            if let (true, true, Some(spec)) = (
                runs.expressions,
                self.answers.running("expressions"),
                &plan.expressions,
            ) {
                let faces = faces_of(f);
                out.expressions = Some(self.round2_expressions(spec, &faces, frame).await?);
            }
        }
        if let Some(t) = settled.text {
            out.text = Some(self.round2_ocr(plan, t, frame).await?);
        }
        Ok(out)
    }
}

impl<D: Device> Work<'_, D> {
    /// Round 2 of `expressions` in `given` mode: the plan's stored faces, mapped from the photo's
    /// pixels to the frame's. `None` in ingest mode or when the branch does not run.
    async fn round2_given(
        &mut self,
        plan: &EnginePlan,
        runs: &Runs,
        frame: &Arc<D::Frame>,
    ) -> Result<Option<ExpressionRound2>, Stop> {
        let Some((spec, given)) = plan
            .expressions
            .as_ref()
            .and_then(|e| e.given.as_ref().map(|g| (e, g)))
            .filter(|_| runs.expressions)
        else {
            return Ok(None);
        };
        let faces = given_faces(given, self.photo, self.size);
        Ok(Some(self.round2_expressions(spec, &faces, frame).await?))
    }
}

impl<I> Later<I> {
    /// Finish in the Python branch order: faces, text, renditions, then the detector's branches;
    /// the signals are collected before the detector's, which mark the branches that ended well.
    ///
    /// # Errors
    ///
    /// A stop of any branch's finish.
    pub async fn finish<D: Device<Input = I>>(
        self,
        work: &mut Work<'_, D>,
        runs: &Runs,
        dictionary: &CtcDecoder,
    ) -> Result<(), Stop> {
        if let Some(r) = self.faces {
            work.finish_faces(runs, r).await?;
        }
        if let Some(r) = self.expressions {
            work.finish_expressions(r).await?;
        }
        if let Some(t) = self.text {
            work.finish_ocr(t, dictionary).await?;
        }
        if let Some(job) = self.renditions {
            work.finish_renditions(job).await?;
        }
        if let Some(job) = self.signals {
            work.finish_signals(job).await?;
        }
        work.finish_cuts(self.cuts).await?;
        work.finish(runs, self.cut, self.round2, self.embed_frame)
            .await
    }
}
