//! The analysis of one video on two threads (plan 06b sections 2 and 4): the decode side
//! ([`DecodeStage`]) and the track side ([`TrackStage`]), joined by a bounded channel of tickets
//! and the ring of shown frames ([`Ring`]).
//!
//! ```text
//! T_dec: decoded frame -> slot of the ring (crop, rotate) -> object detector (letterbox) and faces
//!        (SCRFD) submitted together -> still -> ticket
//! T_trk: ticket -> answers settled -> SORT tracker (visual on the slot) -> boxes with target ids
//! ```
//!
//! The object detector's letterbox resamples with `OBJECT_FILTER`, the resize it was trained
//! with; the photo path's canvas otherwise.
//!
//! The detectors run on every `interval + 1`-th frame (the C++ engine's `interval=1`); the frames
//! between carry the tracker's prediction. With the correlation-filter visual tracker on (the
//! shipped configuration's `visualTrackerType`) every frame gets a slot and each target is
//! localized in it, detector frame or not; without it only the detector frames do, and their slot
//! goes back as soon as the calls and the still were queued. The branches are the photo path's
//! own: the letterbox and the settle of [`crate::branches::detect`] for the detector, the
//! whole-frame pass, the anchor decode and the NMS of [`crate::branches::faces`] for SCRFD, so a
//! video frame and a photo of the same pixels meet the same models the same way. Faces are tracked
//! as a class of their own beside the objects (face path F of the video engine).
//!
//! Each shown frame is ticketed inside the decoder's display callback; the track side takes the
//! tickets in display order and faults on a gap, so the tracker sees the frames in the order a
//! single thread would, whatever order the models answer in. The card is behind [`FrontCard`] and
//! [`TrackCard`]; the rules are tested against stubs with no card, and `card.rs` is the real one.

use std::sync::Arc;
use std::time::{Duration, Instant};

use crossbeam_channel::{Receiver, RecvTimeoutError, SendTimeoutError, Sender};
use gpu_track::appearance::Feature;
use gpu_track::classes::{ClassStepError, ClassTrackers};
use gpu_track::dcf::Dcf;
use gpu_track::profile::{Profile, Resolution};
use gpu_track::sort::{Detection, FrameResult};
use gpu_track::visual::NoVisual;
use gpu_video::VideoError;
use gpu_video::session::{DecodedFrame, FrameSink, ReadsDone};

use super::encoders::{Crops, GroupEncoder, Subject, TrackEncoders};
use super::metrics::{DecodeTotals, StageClock, StageName};
use super::proto::AnalyseRequest;
use super::ring::{
    HostContract, Lease, Progress, Release, Releaser, Ring, RingCloser, RingError, SlotMemory,
};
use super::sampling::{
    FrameObs, FrameSize, Geometry, Source, StillOutcome, StillSchedule, frame_geometry,
};
use super::service::{AnalyseError, Observation};
use super::settings::DetectorInputs;
use super::stage::{
    Answered, Answers, BASE_SLOTS, Bounds, DecodeStage, ENCODER_STALL, EndOfStream, Flow, Halt,
    Hold, Next, POLL, Ran, Shown, StageError, StagePair, Ticket, TrackStage, cause_of,
    decoder_estimate, lookahead, retry_busy, ring_target, surface_bytes, ticket_cap, wait_answers,
};
use super::stills;
use crate::branches::embed;
use crate::branches::{detect, faces};
use crate::wire::plan::FaceSpec;

/// The object detector.
#[derive(Debug, Clone, PartialEq)]
pub struct ObjectModel {
    /// The model's name.
    pub name: String,
    /// Side of its square input.
    pub input_size: u32,
    /// Letterbox padding value, 0 to 255.
    pub fill: u32,
    /// Detections under this score are dropped (the C++ engine's `pre-cluster-threshold`).
    pub threshold: f32,
}

/// The face detector: the photo plan's settings for it, with the one whole-frame pass.
#[derive(Debug, Clone, PartialEq)]
pub struct FaceModel {
    /// The plan's face settings (the recogniser fields are not read).
    pub spec: FaceSpec,
}

/// What one video's analysis runs on: the settings every video shares and the object detector the
/// video chose (`None`: it runs no object detector).
#[derive(Debug, Clone)]
pub struct AnalyserConfig {
    /// The object detector of this video, if it runs one.
    pub objects: Option<ObjectModel>,
    /// The face detector.
    pub faces: FaceModel,
    /// The object detector's class names in index order (empty with no object detector).
    pub labels: Vec<String>,
    /// Frames the object detector skips between two runs.
    pub interval: u32,
    /// Frames the face detector skips between two runs (the faces' own interval, plan 05 section
    /// 3.5); equal to `interval` runs both detectors on the same frames.
    pub faces_interval: u32,
    /// The tracker profile (plan 14 section 4.6): the class groups, each with its tracker file. A
    /// group whose file selects the correlation-filter tracker (`visualTrackerType`) looks at every
    /// frame, so every frame is then converted, not only those a detector runs on.
    pub profile: Arc<Profile>,
    /// The appearance encoder of each group of the profile that has one, checked against the served
    /// models (plan 14 section 4.3).
    pub encoders: Arc<TrackEncoders>,
    /// The input shapes of the two detectors (plan 06a F1).
    pub inputs: DetectorInputs,
}

impl AnalyserConfig {
    /// The tracker class id of a face box: one past the object classes.
    pub(super) fn face_class(&self) -> i32 {
        i32::try_from(self.labels.len()).unwrap_or(i32::MAX)
    }
}

/// What both halves of a video need to start.
pub struct StageSetup {
    /// The settings every analyser shares.
    pub config: Arc<AnalyserConfig>,
    /// The request.
    pub request: AnalyseRequest,
    /// The container's frame size (the shown size before the codec's crop).
    pub container: FrameSize,
    /// The run's stop.
    pub halt: Halt,
    /// How long the stages wait.
    pub bounds: Bounds,
    /// The videos running on the card now (the admission's count), read before every detector
    /// frame for the look-ahead.
    pub active_videos: ActiveVideos,
}

/// Reads the videos running on the card now.
pub type ActiveVideos = Arc<dyn Fn() -> u32 + Send + Sync>;

/// The decode side over a card.
struct DecodeHalf<F: FrontCard> {
    front: F,
    config: Arc<AnalyserConfig>,
    want_faces: bool,
    /// Which frames' slots outlive their frame's calls: every frame of a video that can reach a
    /// group with a correlation filter, the detector frames of one that can reach a group with an
    /// appearance encoder.
    hold: Hold,
    container: FrameSize,
    rotation: i32,
    schedule: StillSchedule,
    ring: Ring<F::Memory>,
    tickets: Sender<Flow<F::Memory>>,
    progress: Arc<Progress>,
    halt: Halt,
    stall: Duration,
    active_videos: ActiveVideos,
    memory: Arc<F::Memory>,
    busy: Duration,
    /// The decoder's surfaces as charged: the admission estimate, then the decoder's own count.
    decoder: Charged<<F::Memory as SlotMemory>::Charge>,
    /// Detector cadence: frames numbered from the first shown one.
    frame_no: u64,
    pending_errors: u32,
    last_error: Option<VideoError>,
    /// The first error of the sink, answered by every later callback of the call.
    latched: Option<String>,
    clock: StageClock,
    detector_frames: u64,
}

/// The track side over a card.
struct TrackHalf<T: TrackCard> {
    card: T,
    config: Arc<AnalyserConfig>,
    trackers: ClassTrackers,
    /// Which group takes each class of this video's detector, and the faces.
    resolution: Resolution,
    /// One entry per group of the profile: that group's correlation filter, when its file has one.
    visuals: Vec<Option<Dcf<T::Backend>>>,
    tickets: Receiver<Flow<T::Memory>>,
    releaser: Releaser<T::Memory>,
    progress: Arc<Progress>,
    halt: Halt,
    answer_bound: Duration,
    next_seq: u64,
    clock: StageClock,
    /// Whether the video's zero-vector warning was given.
    warned_zero: bool,
    /// What the video remembers of the track vectors the crop encoder makes.
    crops: CropVectors,
}

/// Charges and the bytes they hold together.
struct Charged<C> {
    charges: Vec<C>,
    bytes: usize,
}

/// Both halves of a video over its card sides, admitted by bytes (plan 06b section 4.4): the
/// ring's [`BASE_SLOTS`] slots at the container's shown size and the decoder's estimated surfaces
/// ([`decoder_estimate`]) are taken from the card's cap, retried while it is busy; the ticket
/// channel holds the largest ring target ([`ticket_cap`]).
///
/// # Errors
///
/// [`StageError::Fault`] at once when the base slots and the estimate pass the cap itself (the
/// video can never fit), or when the visual tracker has no backend; [`StageError::Busy`] when the
/// cap stays refused for the admission's busy bound; [`StageError::Halted`] when the run halts
/// meanwhile.
pub fn stages<F, T>(front: F, mut track: T, setup: StageSetup) -> Result<StagePair, StageError>
where
    F: FrontCard,
    T: TrackCard<Memory = F::Memory>,
{
    let StageSetup {
        config,
        request,
        container,
        halt,
        bounds,
        active_videos,
    } = setup;
    let progress = Arc::new(Progress::default());
    let shown = frame_geometry(
        (0, 0, container.width, container.height),
        container,
        request.rotation_deg,
    )
    .shown;
    let memory = front.memory();
    let estimate = decoder_estimate(container);
    let base = BASE_SLOTS * memory.slot_bytes(shown);
    if base.saturating_add(estimate) > memory.limit() {
        return Err(StageError::Fault(format!(
            "a video of {}x{} never fits the card: {base} bytes of shown frames and {estimate} of \
             decoder surfaces against a cap of {}",
            container.width,
            container.height,
            memory.limit()
        )));
    }
    let (charge, (ring, releaser)) = retry_busy(bounds.busy, &halt, || {
        let charge = memory.charge(estimate)?;
        let ring = Ring::new(
            Arc::clone(&memory),
            BASE_SLOTS,
            shown,
            Arc::clone(&progress),
        )?;
        Ok((charge, ring))
    })?;
    let (tx, rx) = crossbeam_channel::bounded(ticket_cap(config.interval));
    // a video with no detector converts a frame only for a still that is due on it
    let detects = config.objects.is_some() || request.want_faces;
    let groups::Opened {
        trackers,
        resolution,
        visuals,
        reach,
    } = groups::open(&config, request.want_faces, &mut track)?;
    let decode = DecodeHalf {
        front,
        config: Arc::clone(&config),
        want_faces: request.want_faces,
        hold: groups::hold_of(&reach, &visuals, &config.encoders),
        container,
        rotation: request.rotation_deg,
        schedule: if detects {
            StillSchedule::new(request.sample_every_s, request.max_stills)
        } else {
            StillSchedule::at_any_frame(request.sample_every_s, request.max_stills)
        },
        ring,
        tickets: tx,
        progress: Arc::clone(&progress),
        halt: halt.clone(),
        stall: if config.encoders.any() {
            bounds.stall + ENCODER_STALL
        } else {
            bounds.stall
        },
        active_videos,
        memory,
        busy: bounds.busy,
        decoder: Charged {
            charges: vec![charge],
            bytes: estimate,
        },
        frame_no: 0,
        pending_errors: 0,
        last_error: None,
        latched: None,
        clock: StageClock::default(),
        detector_frames: 0,
    };
    let track = TrackHalf {
        card: track,
        trackers,
        resolution,
        crops: CropVectors::new(&config),
        config,
        visuals,
        tickets: rx,
        releaser,
        progress,
        halt,
        answer_bound: bounds.answers,
        next_seq: 0,
        clock: StageClock::default(),
        warned_zero: false,
    };
    Ok(StagePair {
        decode: Box::new(decode),
        track: Box::new(track),
    })
}

impl<F: FrontCard> DecodeHalf<F> {
    /// One shown frame, inside the display callback: its slot, its calls, its still, its ticket.
    /// `reads` receives the completion of the convert as soon as it is queued, so the caller has
    /// it when a later step fails.
    fn ticket(
        &mut self,
        frame: &DecodedFrame,
        reads: &mut Option<Box<dyn ReadsDone>>,
    ) -> Result<(), StageError> {
        self.true_up(frame)?;
        if frame.pts_us < 0 {
            return Ok(()); // before the presentation start: decoded to feed the reorder buffer
        }
        self.halt.check()?;
        let t_s = frame.pts_us as f64 / 1e6;
        let d = frame.display;
        let geometry = frame_geometry(
            (d.left, d.top, d.right, d.bottom),
            self.container,
            self.rotation,
        );
        let ran = Ran {
            objects: self.config.objects.is_some()
                && self
                    .frame_no
                    .is_multiple_of(u64::from(self.config.interval) + 1),
            faces: self.want_faces
                && self
                    .frame_no
                    .is_multiple_of(u64::from(self.config.faces_interval) + 1),
        };
        if ran.any() {
            self.detector_frames += 1;
            let w = lookahead((self.active_videos)());
            self.ring
                .set_target(ring_target(w, self.config.interval, self.hold));
        }
        let seq = self.frame_no;
        self.frame_no += 1;
        let shown = Shown {
            seq,
            t_s,
            geometry,
            ran,
            decode_errors: self.clock.take_lost(&mut self.pending_errors),
        };
        // a video with no detector converts a frame only for a still that is due on it
        let still_due = !ran.any() && self.schedule.due(t_s, false);
        let mut slot = if ran.any() || self.hold == Hold::EveryFrame || still_due {
            let started = Instant::now();
            let slot = self.slot(frame, &geometry, reads)?;
            self.clock.add(StageName::Convert, started.elapsed());
            Some(slot)
        } else {
            None
        };
        let answers = match (&slot, ran.any()) {
            (Some(from), true) => {
                let started = Instant::now();
                let answers = self.submit(from, geometry.shown, ran)?;
                self.clock.add(StageName::Inputs, started.elapsed());
                Some(answers)
            }
            _ => None,
        };
        let (still, jpeg) = match slot.as_mut() {
            Some(from) => self.still(from, t_s, ran.any()),
            None => (StillOutcome::None, Vec::new()),
        };
        if !self.keeps(ran)
            && let Some(from) = slot.take()
        {
            // the resamples and the still read it on streams the next convert orders after
            from.release();
        }
        self.send(Flow::Frame(Ticket {
            shown,
            slot,
            answers,
            still,
            jpeg,
        }))
    }

    /// Whether the slot of a frame the detectors in `ran` ran on goes to the track side.
    fn keeps(&self, ran: Ran) -> bool {
        match self.hold {
            Hold::Nothing => false,
            Hold::DetectorFrames => ran.any(),
            Hold::EveryFrame => true,
        }
    }

    /// The decoder's charge made true to the surfaces it reports at `frame` (plan 06b section
    /// 3.4): a reduction is given back at once, a top-up (the difference) is retried while the
    /// card is busy, the charge held meanwhile.
    fn true_up(&mut self, frame: &DecodedFrame) -> Result<(), StageError> {
        let bytes = frame.decode_surfaces as usize
            * surface_bytes(frame.format, frame.coded_width, frame.coded_height);
        let held = self.decoder.bytes;
        if bytes == 0 || bytes == held {
            return Ok(());
        }
        let memory = &self.memory;
        if bytes < held {
            self.decoder.charges.clear();
            self.decoder.bytes = 0;
            let charge = retry_busy(self.busy, &self.halt, || memory.charge(bytes))?;
            self.decoder.charges.push(charge);
        } else {
            let more = retry_busy(self.busy, &self.halt, || memory.charge(bytes - held))?;
            self.decoder.charges.push(more);
        }
        self.decoder.bytes = bytes;
        Ok(())
    }

    /// A slot holding the shown frame of `frame`.
    fn slot(
        &mut self,
        frame: &DecodedFrame,
        geometry: &Geometry,
        reads: &mut Option<Box<dyn ReadsDone>>,
    ) -> Result<Lease<F::Memory>, StageError> {
        let mut writing = self
            .ring
            .take(geometry.shown, self.stall, &self.halt)
            .map_err(|e| match e {
                RingError::Halted | RingError::Closed => StageError::Halted,
                RingError::Busy(what) => StageError::Busy(what),
                RingError::Stalled(_) => StageError::Fault("the track stage stalled".into()),
                RingError::Device(why) => StageError::Fault(format!("the card: {why}")),
            })?;
        *reads = self
            .front
            .convert(frame, geometry, writing.buf_mut())
            .map_err(|e| StageError::Fault(e.0))?;
        Ok(writing.shown())
    }

    /// The detector calls of a frame, submitted together: the object detector's letterbox, then
    /// the face detector's passes.
    fn submit(
        &mut self,
        from: &Lease<F::Memory>,
        shown: FrameSize,
        ran: Ran,
    ) -> Result<Answers, StageError> {
        let objects = match (ran.objects, &self.config.objects) {
            (true, Some(model)) => Some((
                model,
                object_canvas(model, self.config.inputs.objects, shown)
                    .map_err(|e| StageError::Fault(e.0))?,
            )),
            _ => None,
        };
        let spec = &self.config.faces.spec;
        let face_calls = ran
            .faces
            .then(|| face_calls(spec, self.config.inputs.faces, shown))
            .transpose()
            .map_err(StageError::Fault)?;
        // cells only when the detector offers a floor the threshold is at or above (the photo
        // path's rule, photo/faces.rs): a lower threshold reads every anchor, as does no floor
        let face_outputs: &'static [&'static str] = match self.front.detector_floor(&spec.detector)
        {
            Some(floor) if floor <= spec.score_min as f32 => &faces::cells::NAMES,
            _ => &faces::scrfd::OUTPUT_NAMES,
        };
        let mut calls = Vec::new();
        if let Some((model, canvas)) = &objects {
            calls.push(DeviceCall {
                model: &model.name,
                input: &canvas.input,
                fill: canvas.fill,
                resamples: std::slice::from_ref(&canvas.resample),
                outputs: &[detect::OUTPUT],
            });
        }
        for call in face_calls.iter().flatten() {
            calls.push(DeviceCall {
                model: &spec.detector,
                input: &call.input,
                fill: 0,
                resamples: &call.resamples,
                outputs: face_outputs,
            });
        }
        let mut answers = self.front.submit(from, &calls, &self.halt)?.into_iter();
        let mut next = || {
            answers
                .next()
                .ok_or_else(|| StageError::Fault("the card gave fewer answers than calls".into()))
        };
        let objects = objects
            .map(|(_, canvas)| Ok((next()?, canvas)))
            .transpose()?;
        let faces = face_calls
            .map(|calls| {
                let answers = calls.iter().map(|_| next()).collect::<Result<_, _>>()?;
                Ok::<_, StageError>((answers, calls))
            })
            .transpose()?;
        Ok(Answers { objects, faces })
    }

    /// The still of a frame at `t_s` when one is due (only frames a detector ran on qualify, any
    /// frame of a video that runs none): encoded from the frame's slot, and the schedule told the
    /// outcome at once.
    fn still(
        &mut self,
        slot: &mut Lease<F::Memory>,
        t_s: f64,
        run: bool,
    ) -> (StillOutcome, Vec<u8>) {
        if !self.schedule.due(t_s, run) {
            return (StillOutcome::None, Vec::new());
        }
        let started = Instant::now();
        let encoded = self.front.encode_still(slot, &self.halt);
        self.clock.add(StageName::Still, started.elapsed());
        self.clock.blocking();
        if let Err(e) = &encoded {
            tracing::warn!(t_s, error = %e, "the still of a due frame was skipped");
        }
        let settled = stills::settle(encoded);
        slot.add_reader(Release::HostComplete(HostContract::StillEncodeReturned));
        match settled.0 {
            StillOutcome::Encoded => self.schedule.taken(t_s),
            StillOutcome::Skipped | StillOutcome::None => self.schedule.skipped(t_s),
        }
        settled
    }

    /// Hands `flow` to the track side: waits while the channel is full, polling the halt, until
    /// the track side has not finished a ticket for the stall bound.
    fn send(&mut self, flow: Flow<F::Memory>) -> Result<(), StageError> {
        let started = Instant::now();
        let sent = self.send_polled(flow);
        self.clock.add(StageName::Submit, started.elapsed());
        sent
    }

    fn send_polled(&self, flow: Flow<F::Memory>) -> Result<(), StageError> {
        let mut flow = flow;
        let mut watched = (self.progress.get(), Instant::now());
        loop {
            match self.tickets.send_timeout(flow, POLL) {
                Ok(()) => return Ok(()),
                Err(SendTimeoutError::Disconnected(_)) => return Err(StageError::Halted),
                Err(SendTimeoutError::Timeout(back)) => flow = back,
            }
            self.halt.check()?;
            let now = self.progress.get();
            if now != watched.0 {
                watched = (now, Instant::now());
            } else if watched.1.elapsed() >= self.stall {
                return Err(StageError::Fault("the track stage stalled".into()));
            }
        }
    }
}

impl<F: FrontCard> FrameSink for DecodeHalf<F> {
    fn decode_errors(&mut self, count: u32) {
        self.pending_errors += count;
    }

    fn frame(&mut self, frame: &DecodedFrame) -> Result<Option<Box<dyn ReadsDone>>, VideoError> {
        if let Some(why) = &self.latched {
            return Err(VideoError::Sink(why.clone()));
        }
        let mut reads = None;
        match self.ticket(frame, &mut reads) {
            Ok(()) => Ok(reads),
            Err(e) => {
                // the decoder unmaps the surface as this returns: the convert queued before the
                // failure must be over first
                if let Some(reads) = &reads
                    && let Err(wait) = reads.wait()
                {
                    tracing::error!("a frame's convert could not be waited for: {wait}");
                }
                if let Some(cause) = cause_of(&e) {
                    self.halt.stop(cause);
                }
                let why = e.to_string();
                self.latched = Some(why.clone());
                Err(VideoError::Sink(why))
            }
        }
    }
}

impl<F: FrontCard> DecodeStage for DecodeHalf<F> {
    fn lose(&mut self, error: VideoError) {
        self.pending_errors += 1;
        self.last_error = Some(error);
    }

    fn frames_shown(&self) -> u64 {
        self.frame_no
    }

    fn end(&mut self) -> Result<(), StageError> {
        let end = EndOfStream {
            trailing_errors: self.clock.take_lost(&mut self.pending_errors),
            last_error: self.last_error.take(),
        };
        self.send(Flow::End(end))
    }

    fn closer(&self) -> RingCloser {
        self.ring.closer()
    }

    fn clock(&mut self) -> &mut StageClock {
        &mut self.clock
    }

    fn totals(&self) -> DecodeTotals {
        DecodeTotals {
            clock: self.clock.clone(),
            frames: self.frame_no,
            detector_frames: self.detector_frames,
            ring: self.ring.stats(),
        }
    }
}

impl<T: TrackCard> TrackHalf<T> {
    /// The next message of the decode side, polling the halt.
    fn receive(&self) -> Result<Flow<T::Memory>, StageError> {
        loop {
            match self.tickets.recv_timeout(POLL) {
                Ok(flow) => return Ok(flow),
                Err(RecvTimeoutError::Timeout) => self.halt.check()?,
                Err(RecvTimeoutError::Disconnected) => {
                    self.halt.check()?;
                    return Err(StageError::Fault(
                        "the decode stage ended without the end of the stream".into(),
                    ));
                }
            }
        }
    }

    /// One frame's ticket to its boxes: the answers settled, the tracker stepped, the slot back.
    fn track(&mut self, ticket: Ticket<T::Memory>) -> Result<Next, StageError> {
        let Ticket {
            shown,
            mut slot,
            answers,
            still,
            jpeg,
        } = ticket;
        if shown.seq != self.next_seq {
            return Err(StageError::Fault(format!(
                "frame {} came where frame {} was due",
                shown.seq, self.next_seq
            )));
        }
        self.next_seq += 1;
        let size = shown.geometry.shown;
        let settled = match answers {
            Some(answers) => {
                let started = Instant::now();
                let answered = answers.wait_all(self.answer_bound, &self.halt)?;
                let settled = self
                    .settle(&answered, size)
                    .map_err(|e| StageError::Fault(e.0))?;
                self.clock.add(StageName::Answers, started.elapsed());
                self.clock.blocking();
                settled
            }
            None => Settled::default(),
        };
        // the crops of this frame's detections go to their groups' encoders, from the held slot,
        // before the tracker steps: its association reads the features
        let started = Instant::now();
        let features = self.features(slot.as_mut(), &settled)?;
        if features.iter().any(Option::is_some) {
            self.clock.add(StageName::Answers, started.elapsed());
            self.clock.blocking();
        }
        let (found, cuts) = (settled.found, settled.cuts);
        let started = Instant::now();
        let mut result = self
            .step(slot.as_mut(), &found, features, shown.ran)
            .map_err(|e| StageError::Fault(e.0))?;
        self.clock.add(StageName::Track, started.elapsed());
        if self.visuals.iter().any(Option::is_some) {
            self.clock.blocking();
        }
        // the crop encoder's vectors of the targets the step reported, from the slot still held
        let started = Instant::now();
        let track_vectors =
            self.crop_vectors(slot.as_mut(), &found, &cuts, &result, size, shown.ran)?;
        if !track_vectors.is_empty() {
            self.clock.add(StageName::Answers, started.elapsed());
            self.clock.blocking();
        }
        if let Some(slot) = slot {
            slot.release();
        }
        self.progress.bump();
        let (appearance, ended_appearance) = (
            std::mem::take(&mut result.features),
            std::mem::take(&mut result.ended_appearance),
        );
        let obs = self.observation(&found, result, size, shown.ran.any());
        Ok(Next::Frame {
            obs: FrameObs {
                t_s: shown.t_s,
                size,
                inferred: obs.inferred,
                objects: obs.objects,
                terminated: obs.terminated,
                features: appearance,
                ended_appearance,
                track_vectors,
                decode_errors: shown.decode_errors,
            },
            still,
            jpeg,
        })
    }
}

impl<T: TrackCard> TrackStage for TrackHalf<T> {
    fn next(&mut self) -> Result<Next, StageError> {
        let started = Instant::now();
        let flow = self.receive();
        self.clock.add(StageName::Wait, started.elapsed());
        match flow? {
            Flow::Frame(ticket) => self.track(ticket),
            Flow::End(end) => Ok(Next::End(end)),
        }
    }

    fn closer(&self) -> RingCloser {
        self.releaser.closer()
    }

    fn clock(&mut self) -> &mut StageClock {
        &mut self.clock
    }
}

impl<T: TrackCard> TrackHalf<T> {
    /// The detections of a frame's answers, in frame pixels: the objects, then the faces, each with
    /// the rectangle and landmarks its appearance crop is cut from.
    fn settle(&self, answered: &Answered, shown: FrameSize) -> Result<Settled, AnalyseError> {
        let mut settled = Settled::default();
        if let Some((outputs, canvas)) = &answered.objects {
            let model = self.config.objects.as_ref().ok_or_else(|| {
                AnalyseError("an object detector answered for a video that runs none".into())
            })?;
            let boxes = detect::settle(outputs, &canvas.letterbox, shown.width, shown.height)
                .map_err(AnalyseError)?;
            let classes = self.config.labels.len();
            for (i, (b, (&score, &class))) in boxes
                .frame_boxes()
                .into_iter()
                .zip(boxes.scores.iter().zip(&boxes.classes))
                .enumerate()
            {
                if score < model.threshold || !usize::try_from(class).is_ok_and(|c| c < classes) {
                    continue;
                }
                if let Some(d) = detection(b, class, score, shown) {
                    settled.push(
                        d,
                        Cutout {
                            rect: boxes.rects[i],
                            landmarks: None,
                        },
                    );
                }
            }
        }
        if let Some((outputs, calls)) = &answered.faces {
            let spec = &self.config.faces.spec;
            let faces = faces::settle(spec, shown.width, shown.height, calls, outputs)
                .map_err(AnalyseError)?;
            let class = self.config.face_class();
            for ((b, &score), landmarks) in faces
                .dets
                .boxes
                .iter()
                .zip(&faces.dets.scores)
                .zip(&faces.dets.landmarks)
            {
                if let Some(d) = detection(b.map(f64::from), class, score, shown) {
                    settled.push(
                        d,
                        Cutout {
                            rect: face_rect(b, shown),
                            landmarks: Some(*landmarks),
                        },
                    );
                }
            }
        }
        Ok(settled)
    }

    /// One step of every group on the resident frame: each group with a correlation filter
    /// localizes its targets on this frame and learns from the boxes the step settles on, the
    /// others work on the boxes alone. `found` is empty on a frame no detector ran on.
    fn step(
        &mut self,
        from: Option<&mut Lease<T::Memory>>,
        found: &[Detection],
        features: Vec<Option<Feature>>,
        ran: Ran,
    ) -> Result<FrameResult, AnalyseError> {
        let face_class = self.config.face_class();
        let detected = ran.objects || ran.faces;
        let ran_class = |class: i32| {
            if class == face_class {
                ran.faces
            } else {
                ran.objects
            }
        };
        if self.visuals.iter().all(Option::is_none) {
            if !detected {
                return Ok(self.trackers.step_predict_only());
            }
            let mut none: Vec<Option<NoVisual>> = self.visuals.iter().map(|_| None).collect();
            return self
                .trackers
                .step_with(found, features, ran_class, &mut none)
                .map_err(|e| class_fault(&e));
        }
        let from =
            from.ok_or_else(|| AnalyseError("the visual tracker has no frame to read".into()))?;
        self.card.await_convert(from)?;
        let (trackers, visuals) = (&mut self.trackers, &mut self.visuals);
        let result = self.card.step_with(from, |frame| {
            let mut views: Vec<_> = visuals
                .iter_mut()
                .map(|visual| visual.as_mut().map(|dcf| dcf.frame(frame)))
                .collect();
            if detected {
                trackers.step_with(found, features, ran_class, &mut views)
            } else {
                trackers.step_predict_only_with(&mut views)
            }
        });
        let released = self.release_visuals(from);
        match (result, released) {
            (Ok(result), Ok(())) => Ok(result),
            (Ok(_), Err(released)) => Err(released),
            // the step's own error is the cause; the release's is only logged
            (Err(step), Ok(())) => Err(class_fault(&step)),
            (Err(step), Err(released)) => {
                tracing::error!("the step's release failed too: {released}");
                Err(class_fault(&step))
            }
        }
    }

    /// Hands the fence of each group's reads of the slot to the slot, so its next writer waits for
    /// them on the card.
    fn release_visuals(&self, from: &mut Lease<T::Memory>) -> Result<(), AnalyseError> {
        let mut failed = None;
        for dcf in self.visuals.iter().flatten() {
            match self.card.release_of_step(dcf.backend()) {
                Ok(release) => from.add_reader(release),
                Err(e) => {
                    failed.get_or_insert(e);
                }
            }
        }
        failed.map_or(Ok(()), Err)
    }

    /// The boxes of a frame: each reported target (at the box of the detection it was matched to
    /// on a frame the detectors ran, else at the tracker's), and, on such a frame, every detection
    /// no target took as a box with no track, so a still shows what the detectors found even where
    /// the tracker has not yet confirmed it (the C++ engine's `nvtracker` passed these through).
    fn observation(
        &self,
        found: &[Detection],
        result: FrameResult,
        shown: FrameSize,
        inferred: bool,
    ) -> Observation {
        let face_class = self.config.face_class();
        let source_of = |class_id: i32| {
            if class_id == face_class {
                Source::Faces
            } else {
                Source::Objects
            }
        };
        let mut taken = vec![false; found.len()];
        let mut objects = Vec::new();
        for r in &result.reports {
            let matched = r.detection.and_then(|i| {
                if let Some(t) = taken.get_mut(i) {
                    *t = true;
                }
                found.get(i)
            });
            let (bbox, confidence) =
                matched.map_or((r.bbox, r.confidence), |d| (d.bbox, d.confidence));
            if bbox.width > 0.0 && bbox.height > 0.0 {
                objects.push(obs(
                    Some(r.id),
                    r.class_id,
                    clamp_box(bbox, shown),
                    confidence,
                    source_of(r.class_id),
                ));
            }
        }
        for (d, _) in found.iter().zip(&taken).filter(|(_, t)| !**t) {
            objects.push(obs(
                None,
                d.class_id,
                d.bbox,
                d.confidence,
                source_of(d.class_id),
            ));
        }
        Observation {
            inferred,
            objects,
            terminated: result.terminated,
        }
    }
}

fn fault(e: impl std::fmt::Display) -> AnalyseError {
    AnalyseError(e.to_string())
}

fn class_fault<E: std::fmt::Display>(e: &ClassStepError<E>) -> AnalyseError {
    match e {
        ClassStepError::Input(input) => fault(input),
        ClassStepError::Visual { group, error } => fault(format!("group `{group}`: {error}")),
    }
}

mod appearance;
mod boxes;
mod cards;
mod crop_vectors;
mod groups;
mod inputs;

use appearance::{Cutout, Settled};
use boxes::{clamp_box, detection, face_rect, obs};
pub use cards::{DeviceCall, EmbedCall, FrontCard, TrackCard};
use crop_vectors::CropVectors;
pub use groups::visual_params;
pub use inputs::{face_calls, object_canvas};

#[cfg(test)]
mod tests;
