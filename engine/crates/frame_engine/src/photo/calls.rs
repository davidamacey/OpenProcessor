//! The model calls of one photo (`PhotoCalls` of `frame_engine/branches/base.py`): its slices of
//! the region, its calls in flight, its window.
//!
//! The window bounds the region bytes one photo holds while it has calls in flight
//! (`OP_FRAME_ENGINE_INPUT_MIB / OP_FRAME_ENGINE_WORKERS`): staging a slice that would pass it
//! first collects the photo's oldest call (its answer is kept for [`PhotoCalls::result`]). A slice
//! is always given when no call is in flight, so the bound is `max(window, one call)`.
//!
//! A slice needs one contiguous block of the region, which bytes within the window do not
//! promise, and a call's slice goes back only when the call is collected. So a photo never waits
//! on itself: when the region has no block now it collects its own calls, oldest first, before any
//! wait; a chunk staged beside others is sent with them first ([`PhotoCalls::stage_next`]). Only a
//! region held by others is waited on (a bounded wait, then an overload). A slice that finds no
//! block while the photo alone holds the region can never be given at this region size: it
//! answers `over_budget` at once, as a photo above the frame budget does.
//!
//! Each call runs as its own task owning its slice; the slice goes back to the region when the
//! call ended, answered, failed or cancelled (dropping the task cancels the call's HTTP/2 stream:
//! `ModelCalls::infer`). A call that failed is counted by model, code and reason as the Python
//! transport counts it; one that may mean the server is gone asks for a health probe.

use std::collections::VecDeque;
use std::sync::Arc;
use std::time::Duration;

use gpu_frame::input_arena::free_list::aligned;
use gpu_frame::{CallError, CallSuppression, CallTurn, OutputTensor, SlabState, SliceError};
use tokio::task::JoinHandle;
use tokio::time::Instant;

use super::Stop;
use super::clock::StageClock;
use super::device::{CallInput, Device, ModelCall, ValuesSpec};
use super::plates;
use crate::admission::Overload;
use crate::branches::InputSpec;
use crate::branches::detect;
use crate::metrics::{ByModelCall, Metrics};
use crate::pipeline::{PipelineError, call_failure};
use crate::wire::EnginePlan;
use crate::wire::plan::SuppressionSpec;

/// A call's answer as the branches see it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Answer {
    /// The call's output tensors.
    Outputs(Vec<OutputTensor>),
    /// The server answered the call with an error: its branch fails (`model_error`), the photo
    /// goes on.
    Rejected(String),
}

/// A call's number in its photo.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CallId(usize);

/// A running call; dropping it aborts the task, which drops the call and its slice.
struct Running<I>(JoinHandle<(Result<Vec<OutputTensor>, CallError>, I)>);

impl<I> Drop for Running<I> {
    fn drop(&mut self) {
        self.0.abort();
    }
}

enum Slot<I> {
    Open {
        running: Running<I>,
        bytes: usize,
        owner: &'static str,
        stage: &'static str,
        model: String,
    },
    Done(Answer),
    Cancelled,
}

/// The model calls of one photo: the slices they hold, the ones in flight and the window of region bytes they may hold together.
pub struct PhotoCalls<D: Device> {
    device: Arc<D>,
    metrics: Arc<Metrics>,
    window: usize,
    slab_wait: Duration,
    deadline: Instant,
    /// Bytes of the slices this photo holds: staged, or read by a call not yet collected.
    held: usize,
    /// The same slices rounded up to the region's alignment, as the region counts them in use.
    held_region: usize,
    open: VecDeque<usize>,
    slots: Vec<Slot<D::Input>>,
    /// What the plan asks each detector's suppression to use, by the owner of its calls.
    suppression: Vec<(&'static str, CallSuppression)>,
    /// Whose photo it is and how urgent; every call carries it.
    turn: CallTurn,
}

/// `bytes` as the region counts them in use: rounded up to its alignment (a slice it gave never
/// overflows the rounding).
fn region_bytes(bytes: usize) -> usize {
    aligned(bytes).unwrap_or(bytes)
}

/// The Python transport's code names (`StatusCode.UNAVAILABLE`) for tonic's (`Unavailable`).
fn status_code(tonic: &str) -> String {
    let mut out = String::from("StatusCode.");
    for (i, c) in tonic.chars().enumerate() {
        if c.is_ascii_uppercase() && i > 0 {
            out.push('_');
        }
        out.push(c.to_ascii_uppercase());
    }
    out
}

impl<D: Device> PhotoCalls<D> {
    /// The calls of one photo; `window` is the region bytes it may hold at once.
    pub fn new(
        device: Arc<D>,
        metrics: Arc<Metrics>,
        window: usize,
        slab_wait: Duration,
        deadline: Instant,
    ) -> Self {
        Self {
            device,
            metrics,
            window,
            slab_wait,
            deadline,
            held: 0,
            held_region: 0,
            open: VecDeque::new(),
            slots: Vec::new(),
            suppression: Vec::new(),
            turn: CallTurn::default(),
        }
    }

    /// These calls with what each owner's detector is asked ([`asked_by`]): the call of an owner
    /// listed here carries it.
    #[must_use]
    pub fn asking(mut self, suppression: Vec<(&'static str, CallSuppression)>) -> Self {
        self.suppression = suppression;
        self
    }

    /// These calls queued as `turn` says: the photo's owner and class.
    #[must_use]
    pub fn turned(mut self, turn: CallTurn) -> Self {
        self.turn = turn;
        self
    }

    /// Whether `bytes` more may be staged now: always when no call is in flight, else within
    /// the window.
    fn fits(&self, bytes: usize) -> bool {
        self.open.is_empty() || self.within_window(bytes)
    }

    /// Whether `bytes` more stay within the window beside what the photo holds. A slice staged
    /// but not yet sent counts as a call in flight would: chunks are batched into one launch only
    /// while this holds, so each chunk is staged where the Python engine, which sends a chunk
    /// before it stages the next, would stage it.
    fn within_window(&self, bytes: usize) -> bool {
        self.held + bytes <= self.window
    }

    /// A slice for one call's input; the waits for room count in `stage`.
    ///
    /// # Errors
    ///
    /// The slice cannot be given at this region size (`Stop::Status("over_budget")`: larger than
    /// the whole region, or no block for it while the photo alone holds the region), others hold
    /// the region for `slab_wait` (a `slab` overload), or an earlier call that was collected for
    /// room failed.
    pub async fn stage(
        &mut self,
        clock: &mut StageClock,
        bytes: usize,
        stage: &'static str,
    ) -> Result<D::Input, Stop> {
        clock.enter(stage);
        let start = std::time::Instant::now();
        let taken = self.take(bytes, stage).await;
        clock.add(stage, start.elapsed().as_secs_f64());
        let slice = taken?;
        self.hold(bytes);
        Ok(slice)
    }

    /// A slice for the next input of a chunk that goes out in one launch: the first (`staged`
    /// false) as [`PhotoCalls::stage`]; a later one only when it is within the window and the
    /// region has a block for it now, else `None`, and the chunk staged so far is sent first.
    ///
    /// # Errors
    ///
    /// As [`PhotoCalls::stage`], for the first input only.
    pub async fn stage_next(
        &mut self,
        clock: &mut StageClock,
        bytes: usize,
        stage: &'static str,
        staged: bool,
    ) -> Result<Option<D::Input>, Stop> {
        if !staged {
            return self.stage(clock, bytes, stage).await.map(Some);
        }
        if !self.within_window(bytes) {
            return Ok(None);
        }
        clock.enter(stage);
        let start = std::time::Instant::now();
        let taken = self.device.slice_now(bytes);
        clock.add(stage, start.elapsed().as_secs_f64());
        let slice = taken.ok();
        if slice.is_some() {
            self.hold(bytes);
        }
        Ok(slice)
    }

    /// The slice of `bytes`: within the window, then from the region at once, collecting the
    /// photo's own calls while it has no block; the wait on the region comes last.
    async fn take(&mut self, bytes: usize, stage: &'static str) -> Result<D::Input, Stop> {
        while !self.fits(bytes) {
            let Some(&oldest) = self.open.front() else {
                break;
            };
            self.settle(oldest).await?;
        }
        loop {
            let refused = match self.device.slice_now(bytes) {
                Ok(slice) => return Ok(slice),
                Err(refused) => refused,
            };
            if let SliceError::TooLarge { .. } = refused.error {
                return Err(Stop::Status("over_budget"));
            }
            if let Some(&oldest) = self.open.front() {
                self.settle(oldest).await?;
                continue;
            }
            if refused.state.in_use <= self.held_region {
                self.log_refusal(
                    "over_budget: the photo alone holds the region",
                    bytes,
                    stage,
                    &refused.state,
                );
                return Err(Stop::Status("over_budget"));
            }
            break;
        }
        match self.device.slice(bytes, self.slab_wait).await {
            Ok(slice) => Ok(slice),
            Err(SliceError::TooLarge { .. }) => Err(Stop::Status("over_budget")),
            Err(overload @ SliceError::Overload { .. }) => {
                // a block freed after the wait's bound is taken; else the refusal names the holders
                let refused = match self.device.slice_now(bytes) {
                    Ok(slice) => return Ok(slice),
                    Err(refused) => refused,
                };
                self.log_refusal("slab overload", bytes, stage, &refused.state);
                Err(Stop::Fail(PipelineError::Overload(Overload::of_limit(
                    "slab",
                    overload.to_string(),
                ))))
            }
        }
    }

    /// One line naming what held the region when a slice was refused: this photo's bytes and
    /// calls beside the region's use and its free blocks.
    fn log_refusal(&self, what: &str, need: usize, stage: &str, region: &SlabState) {
        tracing::warn!(
            "{what}: {need} bytes for {stage}; the photo holds {} bytes ({} in the region) with {} \
             calls open; the region has {} of {} bytes in use, free blocks {:?}",
            self.held,
            self.held_region,
            self.open.len(),
            region.in_use,
            region.size,
            region.free_blocks
        );
    }

    fn hold(&mut self, bytes: usize) {
        self.held += bytes;
        self.held_region += region_bytes(bytes);
    }

    fn release(&mut self, bytes: usize) {
        self.held = self.held.saturating_sub(bytes);
        self.held_region = self.held_region.saturating_sub(region_bytes(bytes));
    }

    /// Gives back a slice of `bytes` that [`Self::stage`] took and no call reads.
    pub fn give_back(&mut self, slice: D::Input, bytes: usize) {
        drop(slice);
        self.release(bytes);
    }

    /// Send one call reading `slice` (written, its stream waited for) without waiting for it.
    pub fn send(
        &mut self,
        owner: &'static str,
        stage: &'static str,
        model: &str,
        input: InputSpec,
        slice: D::Input,
        outputs: Vec<&'static str>,
    ) -> CallId {
        let input = CallInput::Pixels(input);
        self.send_input(owner, stage, model, input, slice, outputs)
    }

    /// Send one call reading the values [`Device::upload`] wrote into `slice`, as [`Self::send`].
    pub fn send_values(
        &mut self,
        owner: &'static str,
        stage: &'static str,
        model: &str,
        input: ValuesSpec,
        slice: D::Input,
        outputs: Vec<&'static str>,
    ) -> CallId {
        let input = CallInput::Values(input);
        self.send_input(owner, stage, model, input, slice, outputs)
    }

    fn send_input(
        &mut self,
        owner: &'static str,
        stage: &'static str,
        model: &str,
        input: CallInput,
        slice: D::Input,
        outputs: Vec<&'static str>,
    ) -> CallId {
        let bytes = input.bytes();
        let suppression = self
            .suppression
            .iter()
            .find(|(asked, _)| *asked == owner)
            .map_or(CallSuppression::NONE, |(_, s)| *s);
        let call = ModelCall {
            model: model.to_owned(),
            input,
            slice,
            outputs,
            deadline: self.deadline,
            suppression,
            turn: self.turn,
        };
        let running = Running(tokio::spawn(Arc::clone(&self.device).infer(call)));
        self.slots.push(Slot::Open {
            running,
            bytes,
            owner,
            stage,
            model: model.to_owned(),
        });
        self.open.push_back(self.slots.len() - 1);
        CallId(self.slots.len() - 1)
    }

    /// The call's answer, waited for in its stage. A server that is gone, a deadline or a region
    /// it cannot find fail the photo (`UNAVAILABLE`, retried by the API).
    ///
    /// # Errors
    ///
    /// The call itself failed in a way that fails the photo, or the id was never sent or was cancelled (an engine fault).
    pub async fn result(&mut self, clock: &mut StageClock, id: CallId) -> Result<Answer, Stop> {
        if let Some(Slot::Open { stage, .. }) = self.slots.get(id.0) {
            let stage = *stage;
            let start = std::time::Instant::now();
            clock.enter(stage);
            let settled = self.settle(id.0).await;
            clock.add(stage, start.elapsed().as_secs_f64());
            settled?;
        }
        match self.slots.get(id.0) {
            Some(Slot::Done(answer)) => Ok(answer.clone()),
            _ => Err(Stop::Fail(PipelineError::Engine(
                "the result of a call never sent or cancelled".into(),
            ))),
        }
    }

    async fn settle(&mut self, k: usize) -> Result<(), Stop> {
        self.open.retain(|&o| o != k);
        let slot = std::mem::replace(&mut self.slots[k], Slot::Cancelled);
        let Slot::Open {
            mut running,
            bytes,
            model,
            ..
        } = slot
        else {
            self.slots[k] = slot;
            return Ok(());
        };
        let joined = (&mut running.0).await;
        self.release(bytes);
        let outcome = match joined {
            Ok((outcome, slice)) => {
                // the server is done with the slice: answered or failed
                drop(slice);
                outcome
            }
            Err(e) => {
                return Err(Stop::Fail(PipelineError::Engine(format!(
                    "{model}: the call's task ended: {e}"
                ))));
            }
        };
        match outcome {
            Ok(outputs) => {
                self.slots[k] = Slot::Done(Answer::Outputs(outputs));
                Ok(())
            }
            Err(e) => {
                let (code, reason) = match &e {
                    CallError::Model { code, .. } => (status_code(code), "rejected"),
                    CallError::Deadline => ("StatusCode.DEADLINE_EXCEEDED".into(), "deadline"),
                    CallError::Unavailable(_) => ("StatusCode.UNAVAILABLE".into(), "unavailable"),
                    CallError::Overload { .. } => {
                        ("StatusCode.RESOURCE_EXHAUSTED".into(), "overload")
                    }
                };
                self.metrics
                    .model_call_errors
                    .get_or_create(&ByModelCall {
                        model: model.clone(),
                        code,
                        reason: reason.into(),
                    })
                    .inc();
                self.device.call_failed(&e);
                match e {
                    CallError::Model { .. } => {
                        self.slots[k] = Slot::Done(Answer::Rejected(format!("{model}: {e}")));
                        Ok(())
                    }
                    // a busy model is retryable and the server is alive: `RESOURCE_EXHAUSTED`,
                    // as every other overload of the engine
                    CallError::Overload { .. } => Err(Stop::Fail(call_failure(&model, e))),
                    _ => Err(Stop::Fail(PipelineError::ModelServerUnavailable(format!(
                        "{model}: {e}"
                    )))),
                }
            }
        }
    }

    /// Give up `owner`'s calls in flight (its branch failed) and their slices.
    pub fn cancel(&mut self, owner: &'static str) {
        let mine: Vec<usize> = self
            .open
            .iter()
            .copied()
            .filter(|&k| matches!(&self.slots[k], Slot::Open { owner: o, .. } if *o == owner))
            .collect();
        for k in mine {
            self.open.retain(|&o| o != k);
            if let Slot::Open { bytes, .. } = std::mem::replace(&mut self.slots[k], Slot::Cancelled)
            {
                self.release(bytes);
            }
        }
    }

    /// Bytes this photo holds of the region.
    pub fn held(&self) -> usize {
        self.held
    }

    /// Calls in flight.
    pub fn in_flight(&self) -> usize {
        self.open.len()
    }
}

fn asked(spec: &SuppressionSpec) -> CallSuppression {
    CallSuppression {
        conf: spec.conf.map(|v| v as f32),
        iou: spec.iou.map(|v| v as f32),
        agnostic: spec.agnostic,
        max_det: spec.max_det,
    }
}

/// What `plan` asks each detector's suppression to use, by the owner of the detector's calls: the
/// main detector (`detect`), each later one ([`detect::later_owner`]), the region detector, the
/// pose model (`pose`), the oriented-box model (`obb`) and the plate detector (`plates`).
/// A detector the plan asks nothing of is not listed.
pub fn asked_by(plan: &EnginePlan) -> Vec<(&'static str, CallSuppression)> {
    let mut out = Vec::new();
    if let Some(s) = plan.detector.as_ref().and_then(|d| d.suppression.as_ref()) {
        out.push(("detect", asked(s)));
    }
    for (i, d) in plan.more_detectors.iter().enumerate() {
        if let (Some(owner), Some(s)) = (detect::later_owner(i), d.suppression.as_ref()) {
            out.push((owner, asked(s)));
        }
    }
    if let Some(s) = plan
        .region_detector
        .as_ref()
        .and_then(|d| d.suppression.as_ref())
    {
        out.push(("region", asked(s)));
    }
    if let Some(s) = plan.pose.as_ref().and_then(|p| p.suppression.as_ref()) {
        out.push(("pose", asked(s)));
    }
    if let Some(s) = plan.obb.as_ref().and_then(|p| p.suppression.as_ref()) {
        out.push(("obb", asked(s)));
    }
    if let Some(s) = plan
        .plates
        .as_ref()
        .and_then(|p| p.detector.suppression.as_ref())
    {
        out.push((plates::SEARCH, asked(s)));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::{asked_by, status_code};
    use crate::branches::plates::tests::spec as plates_spec;
    use crate::wire::parse_plan;
    use crate::wire::plan::{PlateSearch, SuppressionSpec};
    use gpu_frame::CallSuppression;

    const MAIN_AND_LATER: &str = r#"{"version": 1, "branches": ["detect", "embed_frame", "embed_crops"],
        "detector": {"model": "det", "input_size": 640, "letterbox_fill": 114,
                     "suppression": {"iou": 0.4, "agnostic": true}},
        "crops": "inline",
        "more_detectors": [{"model": "b", "input_size": 640, "letterbox_fill": 114},
                           {"model": "c", "input_size": 640, "letterbox_fill": 114,
                            "suppression": {"conf": 0.5, "max_det": 7}}],
        "embed": {"model": "pe", "size": 336},
        "crop_embed": {"model": "pe_crop", "size": 224, "batch": 32}}"#;

    #[test]
    fn the_plate_detector_is_asked_of_its_own_suppression() {
        let mut plan = parse_plan(MAIN_AND_LATER.as_bytes(), false, false).expect("plan");
        let before = asked_by(&plan);
        let mut plates = plates_spec(PlateSearch::WholeFrame, None);
        plan.plates = Some(plates.clone());
        assert_eq!(asked_by(&plan), before);
        plates.detector.suppression = Some(SuppressionSpec {
            conf: Some(0.5),
            max_det: Some(3),
            ..SuppressionSpec::default()
        });
        plan.plates = Some(plates);
        let asked = asked_by(&plan);
        assert_eq!(asked[..before.len()], before);
        let [(owner, asked)] = &asked[before.len()..] else {
            panic!("one more detector: {asked:?}");
        };
        assert_eq!(
            (*owner, asked.conf, asked.max_det),
            ("plates", Some(0.5), Some(3))
        );
    }

    #[test]
    fn a_plans_suppression_is_asked_of_the_calls_of_its_detector_alone() {
        let plan = parse_plan(MAIN_AND_LATER.as_bytes(), false, false).expect("a plan");
        assert_eq!(
            asked_by(&plan),
            [
                (
                    "detect",
                    CallSuppression {
                        iou: Some(0.4),
                        agnostic: Some(true),
                        ..CallSuppression::NONE
                    }
                ),
                (
                    "detect_2",
                    CallSuppression {
                        conf: Some(0.5),
                        max_det: Some(7),
                        ..CallSuppression::NONE
                    }
                ),
            ],
            "the later detector that asks nothing is not listed"
        );
    }

    #[test]
    fn the_pose_models_suppression_is_asked_of_its_own_calls() {
        let plan = parse_plan(
            br#"{"version": 1, "branches": ["detect", "pose"],
                 "detector": {"model": "det", "input_size": 640, "letterbox_fill": 114},
                 "pose": {"model": "pose", "input_size": 640, "letterbox_fill": 114,
                          "suppression": {"conf": 0.3, "max_det": 20}}}"#,
            false,
            false,
        )
        .expect("a plan");
        assert_eq!(
            asked_by(&plan),
            [(
                "pose",
                CallSuppression {
                    conf: Some(0.3),
                    max_det: Some(20),
                    ..CallSuppression::NONE
                }
            )],
            "the detector that asks nothing is not listed"
        );
    }

    #[test]
    fn codes_are_named_as_the_python_transport_labels_them() {
        assert_eq!(status_code("Internal"), "StatusCode.INTERNAL");
        assert_eq!(
            status_code("InvalidArgument"),
            "StatusCode.INVALID_ARGUMENT"
        );
        assert_eq!(
            status_code("ResourceExhausted"),
            "StatusCode.RESOURCE_EXHAUSTED"
        );
    }
}
