//! The steps of one photo between its admission and its answer, one function per step of the
//! module documentation (`photo/mod.rs`): the round-1 slices, the settle of the detector, round 2
//! in chunks, and the finish. They share one [`Work`]: the photo's clock, calls, answers and
//! cancellation.

use std::collections::BTreeSet;
use std::iter::Peekable;
use std::sync::Arc;
use std::time::Instant;

use gpu_frame::{CancelToken, JobHandle};

use super::calls::{Answer, CallId, PhotoCalls};
use super::clock::{
    BLUR, CLASSIFY_CROPS, CROP_COPY, CROP_JPEG, DETECT, EMBED_CROPS, EMBED_FRAME, EMBED_PE_CROPS,
    EMBED_PE_FRAME, LETTERBOX, OBB, POSE, StageClock,
};
use super::cut::Cut;
use super::derived_flow::DerivedWork;
use super::device::{Device, LaunchJob, Launched, Write};
use super::late::LateCall;
use super::phases::call_of;
use super::{Answers, Runs, Stop, engine, job_failed, settle_job_time};
use crate::branches::crops::CropJpeg;
use crate::branches::{InputSpec, classify, detect, embed, faces, obb, pose};
use crate::fault::GpuFault;
use crate::pipeline::{RequestState, Tensor};
use crate::wire::EnginePlan;
use crate::wire::branch_status::{BranchState, DEPENDENCY_FAILED, MODEL_ERROR};
use crate::wire::plan::ExtraDetectorSpec;

/// A round-1 call to send once its input is written: owner, stage, model, input, output names.
pub(super) type Round1Call<'p> = (
    &'static str,
    &'static str,
    &'p str,
    InputSpec,
    &'static [&'static str],
);

/// What round 1 staged: the writes of the decode job, the calls they feed, the detector canvas
/// and the face detector's calls (their passes, in the order of their round-1 calls).
pub(super) struct Round1<'p, I> {
    pub writes: Vec<Write<I>>,
    pub calls: Vec<Round1Call<'p>>,
    pub canvas: Option<detect::Canvas>,
    /// The pose model's canvas, when the plan runs `pose`.
    pub pose: Option<detect::Canvas>,
    /// The oriented-box model's canvas, when the plan runs `obb`.
    pub obb: Option<detect::Canvas>,
    /// The later detectors' canvases in plan order; one whose letterbox cannot be made is the text
    /// of its failure and sends no call.
    pub more: Vec<Result<detect::Canvas, String>>,
    pub faces: Vec<faces::DetCall>,
    /// The round-1 calls of late branches, sent after the conditions are checked.
    pub late: Vec<LateCall<'p>>,
}

/// What round 2 produced: the crop calls in flight, the detections picked for them, the classifier
/// calls, the blur tensor and the crop JPEG jobs.
pub(super) struct Round2 {
    pub crop_calls: Vec<CallId>,
    pub picked: Vec<bool>,
    pub classify: Option<ClassifyRound>,
    pub blur: Option<Tensor>,
    pub exposure: Option<Tensor>,
    pub jpegs: Vec<JobHandle<Result<CropJpeg, GpuFault>>>,
}

/// What `classify_crops` has in flight: each call with the number of crops it was sent, and which
/// boxes of the crop list were sent.
pub(super) struct ClassifyRound {
    calls: Vec<(CallId, usize)>,
    classified: Vec<bool>,
    top_k: usize,
}

/// Which branch over the boxes a call of squares belongs to.
#[derive(Clone, Copy)]
enum CropUse {
    Embed,
    Classify,
}

impl CropUse {
    /// The branch that owns the call, the stage of its squares' write, the stage of the wait for
    /// its answer and the model output asked for.
    fn names(self) -> (&'static str, &'static str, &'static str, &'static str) {
        match self {
            Self::Embed => ("embed_crops", EMBED_CROPS, EMBED_PE_CROPS, embed::OUTPUT),
            Self::Classify => (
                classify::BRANCH,
                CLASSIFY_CROPS,
                CLASSIFY_CROPS,
                classify::OUTPUT,
            ),
        }
    }
}

/// One call of squares waiting for its slice.
struct CropCall<'p> {
    usage: CropUse,
    model: &'p str,
    chunk: embed::Chunk,
}

/// One photo's shared state while its rounds run.
pub(super) struct Work<'a, D: Device> {
    pub clock: &'a mut StageClock,
    pub calls: PhotoCalls<D>,
    pub answers: Answers,
    pub device: Arc<D>,
    pub request: Arc<RequestState>,
    pub cancel: CancelToken,
    /// The oriented frame size.
    pub size: (u32, u32),
    /// The photo's upright size, the units of the answer's pixel outputs (`photo_pixels`).
    pub photo: (u32, u32),
    /// The derived files this photo writes, when its request carries `derived`.
    pub derived: Option<DerivedWork>,
}

/// The round-1 call of a model that reads the whole photo through its own letterbox (a detector,
/// `pose`, `obb`): the canvas written from the frame by one resample. `answer` is the stage of the
/// wait for the call, `write` the stage of the write.
fn letterbox_entry<'p>(
    owner: &'static str,
    model: &'p str,
    c: &detect::Canvas,
    (answer, write): (&'static str, &'static str),
) -> LateCall<'p> {
    LateCall {
        call: (owner, answer, model, c.input.clone(), &[detect::OUTPUT]),
        fill: Some(c.fill),
        resamples: vec![c.resample],
        stage: write,
    }
}

impl<D: Device> Work<'_, D> {
    /// Round 1: the slices of the inputs that need only the frame, and the writes that fill them.
    pub async fn stage_round1<'p>(
        &mut self,
        plan: &'p EnginePlan,
        runs: &Runs,
        late: &[&'static str],
    ) -> Result<Round1<'p, D::Input>, Stop> {
        let (w, h) = self.size;
        let mut round = Round1 {
            writes: Vec::new(),
            calls: Vec::new(),
            canvas: None,
            pose: None,
            obb: None,
            more: Vec::new(),
            faces: Vec::new(),
            late: Vec::new(),
        };
        let mut entries = Vec::new();
        if let (true, Some(spec)) = (runs.detect, &plan.detector) {
            let c = detect::canvas(spec.input_size, spec.letterbox_fill, w, h).map_err(engine)?;
            let stages = (DETECT, LETTERBOX);
            entries.push(letterbox_entry("detect", spec.model.as_str(), &c, stages));
            round.canvas = Some(c);
            for (i, spec) in plan.more_detectors.iter().enumerate() {
                let owner = detect::later_owner(i).ok_or_else(|| {
                    engine("a plan holds more later detectors than the engine has")
                })?;
                match detect::canvas(spec.input_size, spec.letterbox_fill, w, h) {
                    Ok(c) => {
                        entries.push(letterbox_entry(owner, spec.model.as_str(), &c, stages));
                        round.more.push(Ok(c));
                    }
                    Err(e) => round.more.push(Err(format!("letterbox: {e}"))),
                }
            }
        }
        if let (true, Some(spec)) = (runs.pose, &plan.pose) {
            let c = pose::canvas(spec.input_size, spec.letterbox_fill, w, h).map_err(engine)?;
            entries.push(letterbox_entry(
                "pose",
                spec.model.as_str(),
                &c,
                (POSE, POSE),
            ));
            round.pose = Some(c);
        }
        if let (true, Some(spec)) = (runs.obb, &plan.obb) {
            let c = obb::canvas(spec.input_size, spec.letterbox_fill, w, h).map_err(engine)?;
            entries.push(letterbox_entry("obb", spec.model.as_str(), &c, (OBB, OBB)));
            round.obb = Some(c);
        }
        if let (true, Some(spec)) = (runs.embed_frame, &plan.embed) {
            let (input, r) = embed::frame_square(spec, w, h).map_err(engine)?;
            entries.push(LateCall {
                call: (
                    "embed_frame",
                    EMBED_PE_FRAME,
                    spec.model.as_str(),
                    input,
                    &[embed::OUTPUT],
                ),
                fill: None,
                resamples: vec![r],
                stage: EMBED_FRAME,
            });
        }
        if let (true, Some(spec)) = (runs.faces, &plan.faces) {
            let (calls, detector) = self.face_entries(spec)?;
            entries.extend(calls);
            round.faces = detector;
        }
        if let (true, Some(spec)) = (runs.ocr, &plan.ocr) {
            entries.push(self.ocr_entry(spec)?);
        }
        for entry in entries {
            // a late branch's inputs wait for its condition (`late.rs`)
            if late.contains(&entry.call.0) {
                round.late.push(entry);
                continue;
            }
            let bytes = entry.call.3.bytes();
            let slice = self.calls.stage(self.clock, bytes, entry.stage).await?;
            round.writes.push(Write {
                input: slice,
                fill: entry.fill,
                resamples: entry.resamples,
                stage: entry.stage,
            });
            round.calls.push(entry.call);
        }
        Ok(round)
    }

    /// One launch job, waited for, its time counted from `stage` on: what it wrote.
    ///
    /// # Errors
    ///
    /// The job's failure, which fails the photo.
    pub async fn launch_waited(
        &mut self,
        stage: &'static str,
        job: LaunchJob<D::Frame, D::Input>,
    ) -> Result<Launched<D::Input>, Stop> {
        self.clock.enter(stage);
        let started = Instant::now();
        let launched = self
            .device
            .launch(job, &self.cancel)
            .map_err(|e| Stop::Fail(job_failed(stage, &e)))?
            .wait()
            .await
            .map_err(|e| Stop::Fail(job_failed(stage, &e)))??;
        settle_job_time(self.clock, started.elapsed().as_secs_f64(), launched.stages);
        Ok(Launched {
            stages: Vec::new(),
            ..launched
        })
    }

    /// Send every round-1 call with the slice its decode wrote.
    pub fn send_round1(
        &mut self,
        calls: Vec<Round1Call<'_>>,
        inputs: Vec<D::Input>,
    ) -> Vec<(&'static str, CallId)> {
        calls
            .into_iter()
            .zip(inputs)
            .map(|((owner, stage, model, input, outputs), slice)| {
                let id = self
                    .calls
                    .send(owner, stage, model, input, slice, outputs.to_vec());
                (owner, id)
            })
            .collect()
    }

    /// Settle: every detector's answer as frame rectangles, the main detector's first. A rejected
    /// call of the main detector fails the branch and drops the later calls; a later detector that
    /// fails (a rejected call, an answer that cannot be read, a letterbox that cannot be made) is
    /// named in `detector_errors` and the others are answered.
    pub async fn settle_detect(
        &mut self,
        plan: &EnginePlan,
        round1: &Round1<'_, D::Input>,
        sent: &[(&'static str, CallId)],
    ) -> Result<Option<detect::Detected>, Stop> {
        let (Some(id), Some(c)) = (call_of(sent, "detect"), round1.canvas.as_ref()) else {
            return Ok(None);
        };
        let (w, h) = self.size;
        let main = match self.calls.result(self.clock, id).await? {
            Answer::Outputs(out) => self
                .clock
                .time(DETECT, || detect::settle(&out, &c.letterbox, w, h))
                .map_err(engine)?,
            Answer::Rejected(why) => {
                tracing::warn!("detect: model call failed: {why}");
                self.answers
                    .stop(&mut self.calls, "detect", BranchState::Error(MODEL_ERROR));
                for owner in (0..plan.more_detectors.len()).filter_map(detect::later_owner) {
                    self.calls.cancel(owner);
                }
                return Ok(None);
            }
        };
        let mut later = Vec::with_capacity(plan.more_detectors.len());
        for (i, (spec, canvas)) in plan.more_detectors.iter().zip(&round1.more).enumerate() {
            let result = match (
                canvas,
                detect::later_owner(i).and_then(|o| call_of(sent, o)),
            ) {
                (Ok(canvas), Some(id)) => self.settle_later(spec, canvas, id).await?,
                (Err(why), _) => Err(why.clone()),
                (Ok(_), None) => Err("the call was not sent".into()),
            };
            if let Err(why) = &result {
                tracing::warn!("detect: later detector {} failed: {why}", spec.model);
            }
            later.push(result);
        }
        let found = detect::Detected { main, later };
        self.answers
            .out
            .extend(detect::outputs(&found.main, &found.later));
        Ok(Some(found))
    }

    /// Settle: the pose model's answer as the four `pose_*` tensors and its rows for the crop
    /// list. A call the model server rejects, or an answer that is not a pose model's, ends the
    /// branch `model_error`; the photo goes on.
    pub async fn settle_pose(
        &mut self,
        round1: &Round1<'_, D::Input>,
        sent: &[(&'static str, CallId)],
    ) -> Result<Option<pose::Posed>, Stop> {
        let (Some(id), Some(c)) = (call_of(sent, "pose"), round1.pose.as_ref()) else {
            return Ok(None);
        };
        let (w, h) = self.size;
        let settled = match self.calls.result(self.clock, id).await? {
            Answer::Outputs(out) => self
                .clock
                .time(POSE, || pose::settle(&out, &c.letterbox, w, h)),
            Answer::Rejected(why) => Err(format!("model call failed: {why}")),
        };
        match settled {
            Ok(found) => {
                self.answers.out.extend(pose::outputs(&found, w, h));
                Ok(Some(found))
            }
            Err(why) => {
                tracing::warn!("pose: {why}");
                self.answers
                    .stop(&mut self.calls, "pose", BranchState::Error(MODEL_ERROR));
                Ok(None)
            }
        }
    }

    /// Settle: the oriented-box model's answer as the four `obb_*` tensors and its boxes for the
    /// crop list. A call the model server rejects, or an answer that is not an oriented-box
    /// model's, ends the branch `model_error`; the photo goes on.
    pub async fn settle_obb(
        &mut self,
        round1: &Round1<'_, D::Input>,
        sent: &[(&'static str, CallId)],
    ) -> Result<Option<obb::Oriented>, Stop> {
        let (Some(id), Some(c)) = (call_of(sent, "obb"), round1.obb.as_ref()) else {
            return Ok(None);
        };
        let (w, h) = self.size;
        let settled = match self.calls.result(self.clock, id).await? {
            Answer::Outputs(out) => self
                .clock
                .time(OBB, || obb::settle(&out, &c.letterbox, w, h)),
            Answer::Rejected(why) => Err(format!("model call failed: {why}")),
        };
        match settled {
            Ok(found) => {
                self.answers.out.extend(obb::outputs(&found, w, h));
                Ok(Some(found))
            }
            Err(why) => {
                tracing::warn!("obb: {why}");
                self.answers
                    .stop(&mut self.calls, "obb", BranchState::Error(MODEL_ERROR));
                Ok(None)
            }
        }
    }

    /// One later detector's answer.
    async fn settle_later(
        &mut self,
        spec: &ExtraDetectorSpec,
        canvas: &detect::Canvas,
        id: CallId,
    ) -> Result<detect::LaterResult, Stop> {
        let (w, h) = self.size;
        Ok(match self.calls.result(self.clock, id).await? {
            Answer::Outputs(out) => self
                .clock
                .time(DETECT, || detect::settle(&out, &canvas.letterbox, w, h))
                .map_err(|e| format!("{}: {e}", spec.model)),
            Answer::Rejected(why) => Err(format!("{}: {why}", spec.model)),
        })
    }

    /// Round 2: the squares of the crop vectors and classes and the blur sums on the launch pool,
    /// crop JPEGs on the finish pool, all cut from `cut` (the detector's rectangles or the stored
    /// boxes).
    pub async fn round2(
        &mut self,
        plan: &EnginePlan,
        runs: &Runs,
        cut: &Cut,
        frame: &Arc<D::Frame>,
    ) -> Result<Round2, Stop> {
        let (w, h) = self.size;
        let mut out = Round2 {
            crop_calls: Vec::new(),
            picked: Vec::new(),
            classify: None,
            blur: None,
            exposure: None,
            jpegs: Vec::new(),
        };
        let waiting = self.crop_calls(plan, cut, &mut out)?;
        let mut waiting = waiting.into_iter().peekable();
        let mut pending_blur = cut.blur.as_ref().map(|(summed, _)| summed.clone());
        let mut jpegs_started = false;
        while waiting.peek().is_some() || pending_blur.is_some() {
            let (batch, staged) = self.stage_batch(&mut waiting).await?;
            let first = pending_blur.is_some();
            let job = LaunchJob {
                frame: Arc::clone(frame),
                writes: staged,
                warps: Vec::new(),
                blur: pending_blur.take().unwrap_or_default(),
                blur_stage: BLUR,
                exposure: first,
                signals: None,
                request: Arc::clone(&self.request),
            };
            let write = batch.first().map(|c| c.usage.names().1);
            self.clock.enter(write.unwrap_or(BLUR));
            let failed = write.unwrap_or(EMBED_CROPS);
            let started = Instant::now();
            let launched = self
                .device
                .launch(job, &self.cancel)
                .map_err(|e| Stop::Fail(job_failed(failed, &e)))?
                .wait()
                .await
                .map_err(|e| Stop::Fail(job_failed(failed, &e)))??;
            settle_job_time(self.clock, started.elapsed().as_secs_f64(), launched.stages);
            if let (true, Some((_, clamped))) = (first, &cut.blur) {
                out.blur = Some(detect::blur_sums(w, h, clamped, &launched.blur).map_err(engine)?);
                out.exposure =
                    Some(detect::box_exposure(w, h, clamped, &launched.exposure).map_err(engine)?);
            }
            self.send_crop_calls(batch, launched.inputs, &mut out);
            if !jpegs_started {
                out.jpegs = self.start_jpegs(runs, &cut.rects, frame)?;
                jpegs_started = true;
            }
        }
        // stored boxes with no crop squares launch nothing: their JPEGs start here
        if !jpegs_started {
            out.jpegs = self.start_jpegs(runs, &cut.rects, frame)?;
        }
        self.run_region(plan, cut, frame).await?;
        Ok(out)
    }

    /// The calls of squares the running branches over the boxes make, the crop vectors' first;
    /// which boxes each sends is noted in `out`.
    fn crop_calls<'p>(
        &self,
        plan: &'p EnginePlan,
        cut: &Cut,
        out: &mut Round2,
    ) -> Result<Vec<CropCall<'p>>, Stop> {
        let mut waiting = Vec::new();
        if let (true, Some(spec)) = (self.answers.running("embed_crops"), &plan.crop_embed) {
            let wanted: Vec<Option<&BTreeSet<u32>>> = std::iter::once(plan.embed_classes.as_ref())
                .chain(plan.more_detectors.iter().map(|d| d.embed_classes.as_ref()))
                .collect();
            let planned = embed::crop_plan(
                spec,
                &wanted,
                &cut.rects,
                cut.classes.as_deref(),
                &cut.sources,
            )
            .map_err(engine)?;
            out.picked = planned.picked;
            waiting.extend(planned.chunks.into_iter().map(|chunk| CropCall {
                usage: CropUse::Embed,
                model: spec.model.as_str(),
                chunk,
            }));
        }
        if let (true, Some(spec)) = (self.answers.running(classify::BRANCH), &plan.crop_classify) {
            let planned = classify::crop_plan(spec, &cut.rects).map_err(engine)?;
            waiting.extend(planned.chunks.into_iter().map(|chunk| CropCall {
                usage: CropUse::Classify,
                model: spec.model.as_str(),
                chunk,
            }));
            out.classify = Some(ClassifyRound {
                calls: Vec::new(),
                classified: planned.picked,
                top_k: usize::try_from(spec.top_k).unwrap_or(1),
            });
        }
        Ok(waiting)
    }

    /// Send each call with the slice the launch job wrote its squares into.
    fn send_crop_calls(
        &mut self,
        batch: Vec<CropCall<'_>>,
        inputs: Vec<D::Input>,
        out: &mut Round2,
    ) {
        for (call, slice) in batch.into_iter().zip(inputs) {
            let (owner, _, stage, output) = call.usage.names();
            let crops = call.chunk.resamples.len();
            let id = self.calls.send(
                owner,
                stage,
                call.model,
                call.chunk.input,
                slice,
                vec![output],
            );
            match (call.usage, out.classify.as_mut()) {
                (CropUse::Classify, Some(round)) => round.calls.push((id, crops)),
                _ => out.crop_calls.push(id),
            }
        }
    }

    /// One crop JPEG per rectangle on the finish pool, when the plan asks for them.
    fn start_jpegs(
        &self,
        runs: &Runs,
        rects: &[[i64; 4]],
        frame: &Arc<D::Frame>,
    ) -> Result<Vec<JobHandle<Result<CropJpeg, GpuFault>>>, Stop> {
        if !runs.crops {
            return Ok(Vec::new());
        }
        rects
            .iter()
            .map(|rect| {
                self.device
                    .crop_jpeg(Arc::clone(frame), *rect, &self.cancel)
                    .map_err(|e| Stop::Fail(job_failed(CROP_COPY, &e)))
            })
            .collect()
    }

    /// The calls that fit the photo's window now (at least one when any is left), and the writes
    /// of their slices.
    async fn stage_batch<'p>(
        &mut self,
        waiting: &mut Peekable<std::vec::IntoIter<CropCall<'p>>>,
    ) -> Result<(Vec<CropCall<'p>>, Vec<Write<D::Input>>), Stop> {
        let mut batch = Vec::new();
        let mut staged = Vec::new();
        while let Some(next) = waiting.peek() {
            let (bytes, more) = (next.chunk.input.bytes(), !batch.is_empty());
            let stage = next.usage.names().1;
            let Some(slice) = self
                .calls
                .stage_next(self.clock, bytes, stage, more)
                .await?
            else {
                break;
            };
            if let Some(call) = waiting.next() {
                staged.push(Write {
                    input: slice,
                    fill: Some(call.chunk.fill),
                    resamples: call.chunk.resamples.clone(),
                    stage,
                });
                batch.push(call);
            }
        }
        Ok((batch, staged))
    }

    /// Finish: collect what is in flight, then mark the branches that ended well.
    pub async fn finish(
        &mut self,
        runs: &Runs,
        detected: bool,
        round2: Round2,
        embed_frame: Option<CallId>,
    ) -> Result<(), Stop> {
        if let Some(sums) = round2.blur {
            self.answers.out.push(("blur_sums", sums));
        }
        if let Some(counts) = round2.exposure {
            self.answers.out.push(("box_exposure", counts));
        }
        if let Some(id) = embed_frame {
            self.finish_embed_frame(id).await?;
        }
        if detected && self.answers.running("embed_crops") && runs.embed_crops {
            self.finish_embed_crops(round2.crop_calls, &round2.picked)
                .await?;
        }
        if let Some(round) = round2.classify {
            self.finish_classify(round).await?;
        }
        if detected && runs.crops {
            self.finish_crops(round2.jpegs).await?;
        }
        self.answers.mark_built(runs);
        Ok(())
    }

    /// Finish: the frame encoder's vector, or the branch failed.
    async fn finish_embed_frame(&mut self, id: CallId) -> Result<(), Stop> {
        match self.calls.result(self.clock, id).await? {
            Answer::Outputs(out) => {
                self.answers.out.push((
                    "whole_embedding",
                    embed::whole_embedding(&out).map_err(engine)?,
                ));
            }
            Answer::Rejected(why) => {
                tracing::warn!("embed_frame: model call failed: {why}");
                self.answers.stop(
                    &mut self.calls,
                    "embed_frame",
                    BranchState::Error(MODEL_ERROR),
                );
            }
        }
        Ok(())
    }

    /// Finish: the crop vectors of every chunk, or the branch failed at the first rejected call.
    async fn finish_embed_crops(
        &mut self,
        crop_calls: Vec<CallId>,
        picked: &[bool],
    ) -> Result<(), Stop> {
        let mut vectors = Vec::with_capacity(crop_calls.len());
        for id in crop_calls {
            match self.calls.result(self.clock, id).await? {
                Answer::Outputs(out) => vectors.push(out),
                Answer::Rejected(why) => {
                    tracing::warn!("embed_crops: model call failed: {why}");
                    self.answers.stop(
                        &mut self.calls,
                        "embed_crops",
                        BranchState::Error(MODEL_ERROR),
                    );
                    break;
                }
            }
        }
        if self.answers.running("embed_crops") {
            self.answers
                .out
                .extend(embed::crop_outputs(picked, &vectors).map_err(engine)?);
        }
        Ok(())
    }

    /// Finish: the classes of every call, or the branch failed: at the first rejected call, or on
    /// answers that are not a classifier's.
    async fn finish_classify(&mut self, round: ClassifyRound) -> Result<(), Stop> {
        let mut answers = Vec::with_capacity(round.calls.len());
        for (id, crops) in round.calls {
            match self.calls.result(self.clock, id).await? {
                Answer::Outputs(out) => answers.push((crops, out)),
                Answer::Rejected(why) => {
                    self.stop_classify(&format!("model call failed: {why}"));
                    return Ok(());
                }
            }
        }
        match classify::outputs(&round.classified, round.top_k, &answers) {
            Ok(outputs) => self.answers.out.extend(outputs),
            Err(why) => self.stop_classify(&why),
        }
        Ok(())
    }

    fn stop_classify(&mut self, why: &str) {
        tracing::warn!("classify_crops: {why}");
        self.answers.stop(
            &mut self.calls,
            classify::BRANCH,
            BranchState::Error(MODEL_ERROR),
        );
    }

    /// Finish: wait for the crop JPEGs and add their copy and encode seconds to the clock.
    async fn finish_crops(
        &mut self,
        jpegs: Vec<JobHandle<Result<CropJpeg, GpuFault>>>,
    ) -> Result<(), Stop> {
        let (mut copy, mut encode) = (0.0, 0.0);
        let mut data = Vec::with_capacity(jpegs.len());
        for job in jpegs {
            let crop = job
                .wait()
                .await
                .map_err(|e| Stop::Fail(job_failed(CROP_JPEG, &e)))??;
            copy += crop.copy_seconds;
            encode += crop.encode_seconds;
            data.push(crop.data);
        }
        self.clock.add(CROP_COPY, copy);
        if !data.is_empty() {
            self.clock.add(CROP_JPEG, encode);
        }
        if self.derived.is_some() {
            return self.write_crops(data).await;
        }
        self.answers.out.push(("crop_jpegs", Tensor::Bytes(data)));
        Ok(())
    }

    /// There are no boxes to cut: the branches of the plan that need them end
    /// `dependency_failed`.
    pub fn stop_crops_without_boxes(&mut self, runs: &Runs) {
        for (branch, wanted) in [
            ("embed_crops", runs.embed_crops),
            (classify::BRANCH, runs.classify_crops),
        ] {
            if wanted {
                self.answers.stop(
                    &mut self.calls,
                    branch,
                    BranchState::Error(DEPENDENCY_FAILED),
                );
            }
        }
    }
}
