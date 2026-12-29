//! One photo through the engine (`FrameEngine._process`, `_Rounds` and the branches of
//! `frame_engine/engine.py`, plan 17 section 2.2), as an async control task on the network
//! runtime that hands each piece of work to the thread that owns it:
//!
//! 1. Route by header (`decode`): the markers, then the end-of-image walk, before any bytes are
//!    reserved (`source`). The GPU route takes a JPEG nvJPEG decodes; every other readable image
//!    takes the host route (`crate::host`, probed here, decoded on the lane); what neither takes
//!    answers its status (`corrupt`, `huge`, `decoder`). A need above the whole budget is
//!    `over_budget`.
//!    A photo whose reserve is above the whole budget holds all of it (the reserve is clamped), so
//!    no other photo is in flight beside it: a device-memory refusal of such a photo cannot be cured
//!    by waiting, and answers `over_budget` (permanent), not the retryable `gpu_memory`.
//! 2. Reserve the frame (`budget`): a worker slot and the frame's bytes, first come first served (a
//!    person's photo passes the bulk photos that wait), bounded by `OP_FRAME_ENGINE_BUDGET_WAIT_SECONDS` and by what the request's deadline leaves
//!    beside the photo's own run (`RequestClock::admission_wait`), then an overload.
//! 3. Round 1: the slices of the inputs that need only the frame (`letterbox`, the pose and
//!    oriented-box models' letterboxes, `embed_frame`, the face detector's passes, the text
//!    detector's input), except those of the branches the plan makes late (`late`), then one
//!    job on a decode lane: nvJPEG and the orientation (or the host decode and its upload), the
//!    size check, the colour step's gather, the fills and resamples into those slices, one wait
//!    for the lane's stream. The reserve then falls to the
//!    frame and the widest scratch the later steps need (a photo that holds the whole budget keeps
//!    it). Every round-1 call goes out. In a plan of the task layer that asks for the photo's square, its
//!    slice is one more of the lane's writes, read back to the host now (`square`).
//! 4. Settle: the detector's boxes as frame rectangles, then the pose model's rows (the four
//!    `pose_*` tensors, its boxes joining the crop list after the detector's) and the oriented-box
//!    model's (the four `obb_*` tensors, its upright bounds joining after those), or the request's
//!    stored boxes in their place (`cut`); the faces (anchor decode and NMS) and the text boxes (the DB post-process),
//!    both on the finish pool, unless they are late.
//! 5. The late round: each late branch's condition against the detector's classes; those that
//!    hold write their round-1 inputs from the frame by launch jobs and send their calls.
//! 6. Round 2 of the early branches: the crop squares of the crop vectors and of `classify_crops`
//!    in chunks of each plan batch, staged within the photo's window (collecting its own oldest call when the next chunk would pass
//!    it), written with the blur sums by one job on the launch pool, their calls out and the crop
//!    JPEGs started on the finish pool; the face warps and the text-line warps into recogniser
//!    batches (`faces`, `text`). Then the renditions go to the launch pool (`renditions`), then
//!    the late branches' settle and round 2 (`phases`). Last from the frame, only in a plan of
//!    the task layer that asks for them, the number plates (`plates`).
//! 7. Finish: collect (faces, text, renditions, then the detector's branches), outputs in the
//!    wire's order.
//!
//! A model error fails its branch (`model_error`) and what needs it (`dependency_failed`), and the
//! photo goes on; a model server that is gone, a deadline or a lost region fail the photo
//! (`UNAVAILABLE`). A failed allocation anywhere answers `gpu_memory`; a lost context fails the
//! photo and every later one. Cancellation: the request's token is checked by every pool before a
//! job starts, so a photo whose caller left releases its slices, frame and budget instead of
//! starting work; dropping this future cancels its calls.

pub mod budget;
pub mod calls;
pub mod clock;
pub mod cut;
pub mod derived_files;
mod derived_flow;
pub mod device;
mod expressions;
mod faces;
pub mod late;
mod phases;
pub mod photo_pixels;
mod plates;
mod quality;
pub mod read;
mod region;
mod renditions;
mod rounds;
pub mod source;
mod square;
mod text;

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::{Duration, Instant};

use bytes::Bytes;
use gpu_frame::{CancelToken, TurnClass};

use self::budget::{HostDecodeBudget, HostPermit, HostRefusal, HostShare};
use self::calls::PhotoCalls;
use self::clock::{BUDGET, DECODE, QUEUE, StageClock};
use self::derived_files::{DerivedRequest, DerivedStore};
use self::derived_flow::{DerivedWork, rendition_specs};
use self::device::{DecodeJob, Decoded, Device, Write};
use self::rounds::Work;
use self::source::{Origin, Source};
use crate::admission::{AdmissionWait, FrameBudget};
use crate::branches::ocr::{self, ctc::CtcDecoder};
use crate::branches::plates::PlatesAnswer;
use crate::branches::square::{HOST_BYTES, SIDE};
use crate::branches::{BUILT, derivatives, signals};
use crate::colour::{Colour, ColourError, ColourStep, Table, Upload};
use crate::fault::{GpuFault, job_failed, note_memory_failure};
use crate::jpeg_header::route;
use crate::metrics::{ByContainer, ByImage, ByOutcome, Metrics};
use crate::pipeline::{ImageInput, Photo, PhotoAnswer, PipelineError, Tensor};
use crate::wire::EnginePlan;
use crate::wire::branch_status::{
    BranchState, DEPENDENCY_FAILED, IMAGE_FAILED, UNSUPPORTED_BRANCH,
};
use crate::wire::plan::Crops;

/// Why a photo stops before its branches finish: a photo status, or a failure of the request.
#[derive(Debug)]
pub enum Stop {
    /// A photo status that answers the photo (for example `over_budget` or `huge`) with every branch failed.
    Status(&'static str),
    /// A device allocation was refused: the photo answers `gpu_memory`; the text says what was
    /// asked and which limit refused it.
    Memory(String),
    /// The request itself fails with this error.
    Fail(PipelineError),
}

impl From<GpuFault> for Stop {
    fn from(f: GpuFault) -> Self {
        match f {
            GpuFault::OutOfMemory(detail) => Self::Memory(detail),
            GpuFault::ContextLost(m) => Self::Fail(PipelineError::ContextLost(m)),
            GpuFault::Failed(m) => Self::Fail(PipelineError::Engine(m)),
        }
    }
}

fn engine(m: impl std::fmt::Display) -> Stop {
    Stop::Fail(PipelineError::Engine(m.to_string()))
}

const MIB: u64 = 1 << 20;

/// What the engine logs when a host decode needs more than the whole host decode budget: the need
/// and the setting that holds it, so an operator knows what to raise.
fn never_fits_text(need: u64, budget: u64) -> String {
    format!(
        "host decode needs {} MiB, OP_FRAME_ENGINE_HOST_DECODE_MIB is {} MiB",
        need.div_ceil(MIB),
        budget / MIB
    )
}

/// What the flow reads from the settings.
#[derive(Debug, Clone)]
pub struct PhotoSettings {
    /// Smallest image, in megapixels, that goes to the GPU decoder; smaller ones decode on the host.
    pub min_megapixels: f64,
    /// Largest frame, in megapixels, the flow holds: a larger photo is decoded once, reduced, to
    /// fit (only one past the ceiling of `crate::scale` answers `huge`).
    pub max_megapixels: f64,
    /// The decoder libraries left switched on by `OP_UPLOAD_ACCEPTED_EXTENSIONS`; content read by
    /// another one answers `decoder`.
    pub decoders: Vec<String>,
    /// `OP_FRAME_ENGINE_BUDGET_MIB` in bytes: a photo needing more answers `over_budget`.
    pub budget_bytes: u64,
    /// The longest a photo waits for its budgets, `OP_FRAME_ENGINE_BUDGET_WAIT_SECONDS`; one near
    /// its request's deadline waits less.
    pub budget_wait: Duration,
    /// How long a photo waits for room in the input region, `OP_FRAME_ENGINE_SLAB_WAIT_SECONDS`.
    pub slab_wait: Duration,
    /// Region bytes one photo may hold with calls in flight.
    pub window: usize,
    /// The read-only roots a photo named by a key is read from.
    pub keyed: Arc<read::KeyedRoots>,
}

/// The photo flow over a device and a frame budget.
pub struct PhotoFlow<D, B> {
    /// The card the jobs run on.
    pub device: Arc<D>,
    /// The decoded-frame budget a photo reserves from before decoding.
    pub budget: B,
    /// The host memory budget a host-route photo reserves from before its decoder allocates.
    pub host: HostDecodeBudget,
    /// The limits the flow works to.
    pub settings: PhotoSettings,
    /// Where the flow's stage and outcome series are written.
    pub metrics: Arc<Metrics>,
    /// The colour step's profile kinds and tables, shared by every photo.
    pub colour: ColourStep,
    /// The recogniser's dictionary, read at start.
    pub dictionary: Arc<CtcDecoder>,
    /// Where derived files are written; none when the engine has no store, which refuses every
    /// request that carries `derived`.
    pub derived: Option<Arc<DerivedStore>>,
}

/// The answer of a photo that decoded nothing: every reported branch `image_failed`, unbuilt ones
/// `unsupported_branch` (`FrameEngine._failed`).
pub fn refused(plan: &EnginePlan, status: &str) -> PhotoAnswer {
    let mut branches = unsupported(plan);
    for name in plan.reported() {
        branches
            .entry(name)
            .or_insert(BranchState::Error(IMAGE_FAILED));
    }
    PhotoAnswer {
        status: status.to_owned(),
        decode_route: "none".into(),
        branches,
        outputs: Vec::new(),
        plates: None,
        square: None,
    }
}

fn unsupported(plan: &EnginePlan) -> BTreeMap<String, BranchState> {
    plan.reported()
        .into_iter()
        .filter(|b| !BUILT.contains(&b.as_str()))
        .map(|b| (b, BranchState::Error(UNSUPPORTED_BRANCH)))
        .collect()
}

/// The built branches the plan runs.
#[derive(Debug, Clone, Copy)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "one flag per branch of the plan; each is read on its own"
)]
struct Runs {
    detect: bool,
    pose: bool,
    obb: bool,
    region: bool,
    embed_frame: bool,
    embed_crops: bool,
    classify_crops: bool,
    crops: bool,
    faces: bool,
    face_embed: bool,
    expressions: bool,
    ocr: bool,
    derivatives: bool,
    signals: bool,
    square: bool,
}

/// The branches whose inputs the decode lane writes (`Work::stage_round1`), unless the plan makes
/// them late.
const ROUND_1: [&str; 7] = [
    "detect",
    "pose",
    "obb",
    "embed_frame",
    "faces",
    "ocr",
    clock::SQUARE,
];

impl Runs {
    fn of(plan: &EnginePlan, derived: Option<&DerivedRequest>) -> Self {
        Self {
            detect: plan.runs("detect") && plan.detector.is_some(),
            pose: plan.runs("pose") && plan.pose.is_some(),
            obb: plan.runs("obb") && plan.obb.is_some(),
            region: plan.runs("region") && plan.region_detector.is_some(),
            embed_frame: plan.runs("embed_frame") && plan.embed.is_some(),
            embed_crops: plan.runs("embed_crops") && plan.crop_embed.is_some(),
            classify_crops: plan.runs("classify_crops") && plan.crop_classify.is_some(),
            crops: derived.map_or(plan.crops == Crops::Inline, |d| d.crops),
            faces: plan.runs("faces") && plan.faces.is_some(),
            face_embed: plan.runs("face_embed") && plan.faces.is_some(),
            expressions: plan.runs("expressions") && plan.expressions.is_some(),
            ocr: plan.runs("ocr") && plan.ocr.is_some(),
            derivatives: !plan.derivatives.is_empty(),
            signals: plan.runs("signals"),
            square: plan.square.is_some(),
        }
    }

    /// The outputs the round-1 and round-2 resamples of a `w x h` frame write, for the scratch they
    /// reserve: the branch that writes each and its width.
    fn written(&self, plan: &EnginePlan, (w, h): (u32, u32)) -> Vec<(&'static str, u32)> {
        let mut out = Vec::new();
        if let (true, Some(d)) = (self.detect, &plan.detector) {
            out.push(("detect", d.input_size));
            out.extend(plan.more_detectors.iter().map(|m| ("detect", m.input_size)));
        }
        if let (true, Some(r)) = (self.region, &plan.region_detector) {
            out.push(("region", r.input_size));
        }
        if let (true, Some(p)) = (self.pose, &plan.pose) {
            out.push(("pose", p.input_size));
        }
        if let (true, Some(o)) = (self.obb, &plan.obb) {
            out.push(("obb", o.input_size));
        }
        if let (true, Some(e)) = (self.embed_frame, &plan.embed) {
            out.push(("embed_frame", e.size));
        }
        if let (true, Some(c)) = (self.embed_crops, &plan.crop_embed) {
            out.push(("embed_crops", c.size));
        }
        if let (true, Some(c)) = (self.classify_crops, &plan.crop_classify) {
            out.push(("classify_crops", c.size));
        }
        if let (true, Some(f)) = (self.faces, &plan.faces) {
            out.push(("faces", f.input_size));
        }
        if let (true, Some(o)) = (self.ocr, &plan.ocr) {
            // a line reader's input takes the place of the detector's (`Work::ocr_entry`)
            if let Some(reader) = &o.line_reader {
                out.push(("ocr", reader.width));
            } else if let Ok((input, _)) = ocr::det_canvas(o, w, h) {
                out.push(("ocr", u32::try_from(input.shape[3]).unwrap_or(u32::MAX)));
            }
        }
        if self.signals
            && let Ok(picture) = signals::plan(w, h)
            && picture.resample.is_some()
        {
            out.push(("signals", picture.size.0));
        }
        if let Some(p) = &plan.plates {
            // no branch of round 1: both are written after the decode
            out.extend(
                [p.detector.input_size, p.reader.width].map(|width| (plates::SEARCH, width)),
            );
        }
        if self.square {
            out.push((clock::SQUARE, SIDE));
        }
        out
    }

    /// The width of every output of [`Self::written`].
    fn widths(&self, plan: &EnginePlan, size: (u32, u32)) -> Vec<u32> {
        self.written(plan, size)
            .into_iter()
            .map(|(_, w)| w)
            .collect()
    }

    /// The widths of the outputs still to be written from a `w x h` frame when its decode is over:
    /// those of every branch but the ones round 1 writes on the lane, then the renditions and the
    /// placeholder of a request with `derived`. A branch not known to be done on the lane counts as
    /// later: scratch charged for too long only delays the next photo, scratch charged to nobody
    /// refuses one.
    fn widths_after_decode(&self, photo: &Photo, (w, h): (u32, u32)) -> Vec<u32> {
        let late = late::late(&photo.plan, &BUILT);
        let mut out: Vec<u32> = self
            .written(&photo.plan, (w, h))
            .into_iter()
            .filter(|(branch, _)| !ROUND_1.contains(branch) || late.contains(branch))
            .map(|(_, width)| width)
            .collect();
        let mut sides = derivatives::sides(&rendition_specs(photo));
        if photo.derived.is_some() {
            sides.push(derivatives::PLACEHOLDER_SIDE);
        }
        out.extend(budget::rendition_widths(w, h, &sides));
        out
    }
}

/// The photo's branch states and outputs as they settle.
struct Answers {
    states: BTreeMap<String, BranchState>,
    /// The names `branch_status` carries ([`EnginePlan::reported`]).
    reported: Vec<String>,
    stopped: Vec<&'static str>,
    out: Vec<(&'static str, Tensor)>,
    plates: Option<PlatesAnswer>,
}

impl Answers {
    /// Branch `name` ends with `state`; what needs it ends `dependency_failed` (`_Rounds._stop`).
    /// A dependent the plan does not run gets no entry.
    fn stop<D: Device>(
        &mut self,
        calls: &mut PhotoCalls<D>,
        name: &'static str,
        state: BranchState,
    ) {
        for (branch, st) in std::iter::once((name, state)).chain(
            late::dependents(name)
                .into_iter()
                .map(|d| (d, BranchState::Error(DEPENDENCY_FAILED))),
        ) {
            if self.stopped.contains(&branch) {
                continue;
            }
            self.stopped.push(branch);
            calls.cancel(branch);
            if self.reported.iter().any(|r| r == branch) {
                self.states.insert(branch.to_owned(), st);
            }
        }
    }

    fn running(&self, name: &str) -> bool {
        !self.stopped.contains(&name)
    }

    /// Every built branch the plan runs that did not stop ends `ok`.
    fn mark_built(&mut self, runs: &Runs) {
        for name in BUILT {
            let built = match name {
                "detect" => runs.detect,
                "pose" => runs.pose,
                "obb" => runs.obb,
                "embed_frame" => runs.embed_frame,
                "embed_crops" => runs.embed_crops,
                "classify_crops" => runs.classify_crops,
                "faces" => runs.faces,
                "face_embed" => runs.face_embed,
                "expressions" => runs.expressions,
                "ocr" => runs.ocr,
                "derivatives" => runs.derivatives,
                "signals" => runs.signals,
                _ => false,
            };
            if built && self.running(name) {
                self.states.insert(name.to_owned(), BranchState::Ok);
            }
        }
    }
}

/// What admission reserved for one photo, handed to its decode.
struct Reserved<P> {
    /// The worker slot and the frame's bytes.
    frame: P,
    /// What the lane holds of the host budget: the memory of a host-route decode.
    host: Option<Box<dyn Send + Sync>>,
    /// What the photo holds of it for its square, beside the lane.
    square: Option<HostShare>,
    /// The bytes `frame` falls to once the decode is over; `None` keeps all of it.
    keep: Option<u64>,
}

impl<D: Device, B: FrameBudget> PhotoFlow<D, B> {
    /// The answer for one admitted photo.
    ///
    /// # Errors
    ///
    /// The request fails as a whole: an overload, a lost CUDA context, an unreachable model server or an engine fault. A photo that is merely refused is an `Ok` answer with its status.
    pub async fn process(&self, photo: Photo) -> Result<PhotoAnswer, PipelineError> {
        let mut clock = StageClock::new(Arc::clone(&photo.request), Arc::clone(&self.metrics));
        clock.add(QUEUE, photo.request.arrived().elapsed().as_secs_f64());
        let plan = photo.plan.clone();
        let request = Arc::clone(&photo.request);
        let mut size = (0, 0);
        let mut whole_budget = false;
        let answer = match self
            .run(&mut clock, photo, &mut size, &mut whole_budget)
            .await
        {
            Ok(answer) => answer,
            Err(Stop::Status(status)) => refused(&plan, status),
            Err(Stop::Memory(detail)) => {
                note_memory_failure("the photo's work", size, &detail);
                refused(&plan, "gpu_memory")
            }
            Err(Stop::Fail(e)) => return Err(e),
        };
        let answer = if whole_budget && answer.status == "gpu_memory" {
            refused(&plan, "over_budget")
        } else {
            answer
        };
        self.metrics
            .outcomes
            .get_or_create(&ByImage {
                status: answer.status.clone(),
                decode_route: answer.decode_route.clone(),
            })
            .inc();
        if answer.status == "ok" {
            self.metrics
                .publish_plan(&plan.counted(), request.arrived().elapsed().as_secs_f64());
        }
        Ok(answer)
    }

    /// The route and the reservations of one photo: its source, the permit of the host memory its
    /// decode needs (a host-route photo) and the permit that holds its frame budget, or the status
    /// that refuses it. One deadline covers every wait, the host permit first: host memory held
    /// while waiting for the card is cheaper than the card held idle while waiting for memory. The
    /// order is the same for every photo: host gate, host budget, frame gate, frame budget (a photo
    /// that does not give way skips the gates). A photo that waits for one of them holds only earlier
    /// ones, and one that holds the last never asks for more, so no two photos wait for each other.
    ///
    /// A photo whose reserve is above the whole budget keeps all of it to its end: it runs alone, which
    /// is what makes a memory refusal of it permanent (`process`).
    async fn admit(
        &self,
        clock: &mut StageClock,
        photo: &Photo,
        image: &Bytes,
        runs: &Runs,
    ) -> Result<(Source, Reserved<B::Permit>), Stop> {
        let s = &self.settings;
        let source = clock
            .time(DECODE, || {
                let decided = route(image, s.min_megapixels, s.max_megapixels);
                source::decide(
                    image,
                    decided,
                    s.max_megapixels,
                    &s.decoders,
                    &derivatives::sides(&rendition_specs(photo)),
                    |size| runs.widths(&photo.plan, size),
                )
            })
            .map_err(Stop::Status)?;
        // known from the header: a picture that no square is taken of costs no decode
        let (width, height) = source.photo_size;
        if photo
            .plan
            .square
            .is_some_and(|most| width.max(height) > most)
        {
            return Err(Stop::Status("huge"));
        }
        if source.need > s.budget_bytes {
            return Err(Stop::Status("over_budget"));
        }
        let reserve = source.reserve.min(s.budget_bytes);
        let keep = (source.reserve <= s.budget_bytes).then(|| {
            let widths = runs.widths_after_decode(photo, source.size);
            budget::after_decode_bytes(source.size, &widths)
        });
        let wait = photo
            .request
            .clock
            .admission_wait(s.budget_wait, Instant::now());
        let class = photo.request.turn().class;
        let square = if runs.square { HOST_BYTES } else { 0 };
        let need = match source.origin {
            Origin::Host { .. } => Some(source.host_need.max(square)),
            Origin::Gpu { .. } => runs.square.then_some(square),
        };
        let host = match need {
            Some(need) => Some(self.admit_host(clock, need, wait, class).await?),
            None => None,
        };
        let permit = clock
            .wait(BUDGET, self.budget.admit(reserve, wait, class))
            .await;
        let waited = if permit.is_ok() {
            "admitted"
        } else {
            "timeout"
        };
        self.metrics
            .budget_waits
            .get_or_create(&ByOutcome {
                outcome: waited.into(),
            })
            .inc();
        let frame = permit.map_err(|o| Stop::Fail(PipelineError::Overload(o)))?;
        let (host, square): (Option<Box<dyn Send + Sync>>, _) = match host {
            Some(permit) if runs.square => {
                let share = HostShare::new(permit);
                (Some(Box::new(share.for_decode(square))), Some(share))
            }
            Some(permit) => (Some(Box::new(permit)), None),
            None => (None, None),
        };
        let reserved = Reserved {
            frame,
            host,
            square,
            keep,
        };
        Ok((source, reserved))
    }

    /// The host decode memory of one photo: `over_budget` when it needs more than the whole budget
    /// (logged with the setting to raise), the budget's retryable overload when the wait runs out.
    async fn admit_host(
        &self,
        clock: &mut StageClock,
        need: u64,
        wait: AdmissionWait,
        class: TurnClass,
    ) -> Result<HostPermit, Stop> {
        match clock.wait(BUDGET, self.host.admit(need, wait, class)).await {
            Ok(permit) => Ok(permit),
            Err(HostRefusal::NeverFits) => {
                tracing::warn!("{}", never_fits_text(need, self.host.total_bytes()));
                Err(Stop::Status("over_budget"))
            }
            Err(HostRefusal::Overload(o)) => Err(Stop::Fail(PipelineError::Overload(o))),
        }
    }

    /// The photo's encoded bytes: the request's own, or the file its key names, read on the
    /// finish pool (never on the network runtime; the pool's threads bound the files open at
    /// once) and checked against the claim. A refusal answers the photo with its status.
    async fn load(&self, clock: &mut StageClock, photo: &Photo) -> Result<Bytes, Stop> {
        let file = match &photo.image {
            ImageInput::Bytes(bytes) => return Ok(bytes.clone()),
            ImageInput::File(file) => file.clone(),
        };
        let roots = Arc::clone(&self.settings.keyed);
        let store = self.derived.as_ref().map(|d| &d.durable);
        if let Some(bucket) = roots.bucket_store(&file, store) {
            // one GET on the runtime; the finish pool never waits on the network
            return match clock.wait(DECODE, roots.read_stored(bucket, &file)).await {
                Ok(bytes) => Ok(bytes),
                Err(refusal) => {
                    tracing::warn!("{}: {}", refusal.status, refusal.detail);
                    Err(Stop::Status(refusal.status))
                }
            };
        }
        let handle = self
            .device
            .host(move || roots.read(&file), photo.request.cancel_token())
            .map_err(|e| Stop::Fail(job_failed(DECODE, &e)))?;
        match clock.wait(DECODE, handle.wait()).await {
            Ok(Ok(Ok(bytes))) => Ok(bytes),
            Ok(Ok(Err(refusal))) => {
                tracing::warn!("{}: {}", refusal.status, refusal.detail);
                Err(Stop::Status(refusal.status))
            }
            Ok(Err(fault)) => Err(fault.into()),
            Err(e) => Err(Stop::Fail(job_failed(DECODE, &e))),
        }
    }

    /// The decode job on a lane: the frame and the slices of the round-1 writes.
    async fn decode(
        &self,
        work: &mut Work<'_, D>,
        source: &Source,
        reserved: Reserved<B::Permit>,
        writes: Vec<Write<D::Input>>,
        colour: Option<Table>,
    ) -> Result<(Arc<D::Frame>, Vec<D::Input>), Stop> {
        let job = DecodeJob {
            image: source.image.clone(),
            origin: source.origin,
            size: work.size,
            writes,
            colour,
            hold: Box::new(reserved.frame),
            keep: reserved.keep,
            host_hold: reserved.host,
            request: Arc::clone(&work.request),
        };
        work.clock.enter(DECODE);
        let started = Instant::now();
        let handle = self
            .device
            .decode(job, &work.cancel)
            .map_err(|e| Stop::Fail(job_failed(DECODE, &e)))?;
        let decoded = handle
            .wait()
            .await
            .map_err(|e| Stop::Fail(job_failed(DECODE, &e)))?;
        let lane_wait = started.elapsed().as_secs_f64();
        match decoded? {
            Decoded::Refused { status, stages } => {
                settle_job_time(work.clock, lane_wait, stages);
                Err(Stop::Status(status))
            }
            Decoded::Frame {
                frame,
                inputs,
                stages,
            } => {
                settle_job_time(work.clock, lane_wait, stages);
                Ok((frame, inputs))
            }
        }
    }

    async fn run(
        &self,
        clock: &mut StageClock,
        photo: Photo,
        seen: &mut (u32, u32),
        whole_budget: &mut bool,
    ) -> Result<PhotoAnswer, Stop> {
        let s = &self.settings;
        if self.device.lost() {
            return Err(Stop::Fail(PipelineError::ContextLost(
                "the CUDA context of this engine is lost; it is restarting".into(),
            )));
        }
        let plan = &photo.plan;
        let runs = Runs::of(plan, photo.derived.as_ref());
        let image = self.load(clock, &photo).await?;
        let (source, mut reserved) = self.admit(clock, &photo, &image, &runs).await?;
        let size = source.size;
        *seen = size;
        *whole_budget = source.reserve > s.budget_bytes;
        let request = Arc::clone(&photo.request);
        let calls = PhotoCalls::new(
            Arc::clone(&self.device),
            Arc::clone(&self.metrics),
            s.window,
            s.slab_wait,
            tokio::time::Instant::from_std(request.clock.deadline),
        )
        .asking(calls::asked_by(plan))
        .turned(request.turn());
        let mut work = Work {
            clock,
            calls,
            answers: Answers {
                states: unsupported(plan),
                reported: plan.reported(),
                stopped: Vec::new(),
                out: Vec::new(),
                plates: None,
            },
            device: Arc::clone(&self.device),
            cancel: request.cancel_token().clone(),
            request,
            size,
            photo: source.photo_size,
            derived: self.derived_work(&photo)?,
        };

        let colour = self.colour_of(&source).await?;
        let late = late::late(plan, &BUILT);
        let mut round1 = work.stage_round1(plan, &runs, &late).await?;
        let table = match &colour {
            Colour::Convert(t) => Some(Arc::clone(t)),
            Colour::Srgb | Colour::Ignored => None,
        };
        let mut writes = std::mem::take(&mut round1.writes);
        let share = reserved.square.take();
        if share.is_some() {
            writes.push(work.stage_square().await?);
        }
        let (frame, mut inputs) = self
            .decode(&mut work, &source, reserved, writes, table)
            .await?;
        if let Some(container) = source.reduced {
            self.metrics
                .reduced_decodes
                .get_or_create(&ByContainer {
                    container: container.into(),
                })
                .inc();
        }
        self.metrics
            .colour
            .get_or_create(&ByOutcome {
                outcome: colour.label().into(),
            })
            .inc();
        // the last of the writes; the slices before it are the calls'
        let written = share.and_then(|share| Some((inputs.pop()?, share)));
        let calls = std::mem::take(&mut round1.calls);
        let sent = work.send_round1(calls, inputs);
        let square = match written {
            Some((slice, share)) => Some(work.read_square(slice, share).await?),
            None => None,
        };
        let later = work
            .after_round1(&photo, &runs, round1, sent, &late, frame)
            .await?;
        later.finish(&mut work, &runs, &self.dictionary).await?;
        let mut outputs = ordered(
            plan,
            (source.photo_size, size),
            source.frame,
            work.answers.out,
        );
        outputs.extend(work.derived.into_iter().flat_map(DerivedWork::into_outputs));
        Ok(PhotoAnswer {
            status: "ok".into(),
            decode_route: source.decode_route,
            branches: work.answers.states,
            outputs,
            plates: work.answers.plates,
            square,
        })
    }
}

impl<D: Device, B: FrameBudget> PhotoFlow<D, B> {
    /// What the colour step does with the photo: its table built once per profile on the finish
    /// pool (the job's handle is kept by a task of its own, since a dropped handle tells the pool
    /// the job is unwanted), waited for here without holding any pool thread.
    async fn colour_of(&self, source: &Source) -> Result<Colour, Stop> {
        let device = Arc::clone(&self.device);
        let upload: Upload = Arc::new(move |host: &[u8]| device.colour_table(host));
        let device = Arc::clone(&self.device);
        let spawn = move |job: Box<dyn FnOnce() + Send>| {
            let handle = device
                .host(job, &CancelToken::new())
                .map_err(|e| GpuFault::Failed(format!("colour table build: {e}")))?;
            tokio::spawn(async move { drop(handle.wait().await) });
            Ok(())
        };
        self.colour
            .lookup(source.icc.as_deref(), source.components, &spawn, &upload)
            .await
            .map_err(|e| match e {
                ColourError::Overload(o) => Stop::Fail(PipelineError::Overload(o)),
                ColourError::Fault(f) => f.into(),
            })
    }
}

/// A job's own stages, and the rest of the wait (the queue for a free thread) in the first.
fn settle_job_time(clock: &mut StageClock, waited: f64, stages: Vec<(&'static str, f64)>) {
    let inside: f64 = stages.iter().map(|(_, s)| s).sum();
    let first = stages.first().map_or(DECODE, |(s, _)| *s);
    clock.add(first, (waited - inside).max(0.0));
    clock.merge(stages);
}

/// `size` (the photo's, upright) and `frame` (the orientation the pixels were made in), then the
/// plan's outputs in the wire module's order, those the photo has, with the pixel-unit ones mapped
/// from the frame's pixels to the photo's (`photo_pixels`).
fn ordered(
    plan: &EnginePlan,
    (photo, frame_size): ((u32, u32), (u32, u32)),
    frame: u32,
    mut out: Vec<(&'static str, Tensor)>,
) -> Vec<(String, Tensor)> {
    photo_pixels::to_photo(&mut out, photo, frame_size);
    let (w, h) = photo;
    let size = Tensor::Int32 {
        shape: vec![2],
        data: vec![
            i32::try_from(w).unwrap_or(i32::MAX),
            i32::try_from(h).unwrap_or(i32::MAX),
        ],
    };
    let frame = Tensor::Int32 {
        shape: vec![1],
        data: vec![i32::try_from(frame).unwrap_or(1)],
    };
    let mut ordered = vec![("size".to_owned(), size), ("frame".to_owned(), frame)];
    for name in plan.expected_outputs() {
        if let Some(k) = out.iter().position(|(n, _)| *n == name) {
            let (_, t) = out.swap_remove(k);
            ordered.push((name.to_owned(), t));
        }
    }
    ordered
}

#[cfg(test)]
mod fake;
#[cfg(test)]
mod tests;
