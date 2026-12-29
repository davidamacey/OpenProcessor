//! The decode side of a video ([`DecodeHalf`]): the decoder's sink. Each shown frame gets its slot,
//! its detector calls, its still and its ticket inside the decoder's display callback; a picture
//! nothing reads gets its ticket alone, before the decoder maps it ([`FrameSink::wants`]).

use std::sync::Arc;
use std::time::{Duration, Instant};

use crossbeam_channel::{SendTimeoutError, Sender};
use gpu_video::VideoError;
use gpu_video::session::{DecodedFrame, FrameSink, Picture, ReadsDone};

use super::{ActiveVideos, AnalyserConfig, DeviceCall, FrontCard, face_calls, object_canvas};
use crate::branches::{detect, faces};
use crate::video::clip::ClipFrames;
use crate::video::metrics::{DecodeTotals, StageClock, StageName};
use crate::video::ring::{
    HostContract, Lease, Progress, Release, Ring, RingCloser, RingError, SlotMemory,
};
use crate::video::sampling::{FrameSize, Geometry, StillOutcome, StillSchedule, frame_geometry};
use crate::video::stage::{
    Answers, DECODER_SURFACES_ESTIMATE, DecodeStage, EndOfStream, Flow, Halt, Hold, POLL, Ran,
    Shown, StageError, Ticket, cause_of, lookahead, retry_busy, ring_target, surface_bytes,
};
use crate::video::stills;

/// Which frames get a still.
pub(super) enum Stills {
    /// By a rate, as the product's videos take them.
    Rate(StillSchedule),
    /// The frames of a clip that were picked before the run, which analyses no others outside their range.
    Picked(Arc<ClipFrames>),
}

impl Stills {
    /// Whether the run looks at the frame at `at_us`.
    fn holds(&self, at_us: i64) -> bool {
        match self {
            Self::Rate(_) => true,
            Self::Picked(frames) => frames.holds(at_us),
        }
    }

    /// Whether the frame is answered whatever the detectors' cadence: they run on it then, so every box
    /// it is answered with is a detection.
    fn picks(&self, at_us: i64) -> bool {
        match self {
            Self::Rate(_) => false,
            Self::Picked(frames) => frames.picks(at_us),
        }
    }

    /// Whether a still is due on the frame at `at_us`, which the detectors ran on or not (`run`).
    fn due(&self, at_us: i64, run: bool) -> bool {
        match self {
            Self::Rate(schedule) => schedule.due(seconds(at_us), run),
            Self::Picked(frames) => frames.picks(at_us),
        }
    }

    /// What became of the still that was due at `at_us`.
    fn settled(&mut self, at_us: i64, still: StillOutcome) {
        let Self::Rate(schedule) = self else { return };
        match still {
            StillOutcome::Encoded => schedule.taken(seconds(at_us)),
            StillOutcome::Skipped | StillOutcome::None => schedule.skipped(seconds(at_us)),
        }
    }
}

/// The decode side over a card.
pub(super) struct DecodeHalf<F: FrontCard> {
    pub(super) front: F,
    pub(super) config: Arc<AnalyserConfig>,
    pub(super) want_faces: bool,
    /// Which frames' slots outlive their frame's calls: every frame of a video that can reach a
    /// group with a correlation filter, the detector frames of one that can reach a group with an
    /// appearance encoder.
    pub(super) hold: Hold,
    pub(super) container: FrameSize,
    pub(super) rotation: i32,
    pub(super) stills: Stills,
    pub(super) ring: Ring<F::Memory>,
    pub(super) tickets: Sender<Flow<F::Memory>>,
    pub(super) progress: Arc<Progress>,
    pub(super) halt: Halt,
    pub(super) stall: Duration,
    pub(super) active_videos: ActiveVideos,
    pub(super) memory: Arc<F::Memory>,
    pub(super) busy: Duration,
    /// The decoder's surfaces as charged: the admission estimate, then the decoder's own count.
    pub(super) decoder: Charged<<F::Memory as SlotMemory>::Charge>,
    /// Detector cadence: frames numbered from the first shown one.
    pub(super) frame_no: u64,
    pub(super) pending_errors: u32,
    pub(super) last_error: Option<VideoError>,
    /// The first error of the sink, answered by every later callback of the call.
    pub(super) latched: Option<String>,
    pub(super) clock: StageClock,
    pub(super) detector_frames: u64,
}

/// Charges against the card's cap, each with its bytes, and the bytes they hold together.
pub(super) struct Charged<C> {
    charges: Vec<(C, usize)>,
    bytes: usize,
}

impl<C> Charged<C> {
    /// The admission's `estimate`, taken through `charge` as one charge per surface it stands for,
    /// so surfaces can be given back without giving back the rest.
    ///
    /// # Errors
    ///
    /// The first refusal of `charge`; nothing is held then.
    pub(super) fn admitted(
        estimate: usize,
        charge: impl Fn(usize) -> Result<C, RingError>,
    ) -> Result<Self, RingError> {
        let each = estimate / DECODER_SURFACES_ESTIMATE;
        let charges = (0..DECODER_SURFACES_ESTIMATE)
            .map(|_| charge(each).map(|charge| (charge, each)))
            .collect::<Result<Vec<_>, RingError>>()?;
        Ok(Self {
            charges,
            bytes: DECODER_SURFACES_ESTIMATE * each,
        })
    }

    /// The bytes held.
    pub(super) fn bytes(&self) -> usize {
        self.bytes
    }

    /// One more charge, of `bytes`.
    fn add(&mut self, charge: C, bytes: usize) {
        self.charges.push((charge, bytes));
        self.bytes += bytes;
    }

    /// Down to `bytes`, never under it on the way, so no other video can take what this one still
    /// needs: whole charges are given back, then the last one is exchanged for a smaller one that
    /// is charged first. When the card has no room for both, the larger one is kept.
    pub(super) fn shrink_to(
        &mut self,
        bytes: usize,
        charge: impl Fn(usize) -> Result<C, RingError>,
    ) {
        while let Some(&(_, last)) = self.charges.last()
            && self.bytes - last >= bytes
        {
            self.charges.pop();
            self.bytes -= last;
        }
        let Some(&(_, last)) = self.charges.last() else {
            return;
        };
        let without = self.bytes - last;
        let rest = bytes - without; // the loop left less than `bytes` without the last charge
        if rest < last
            && let Ok(smaller) = charge(rest)
        {
            self.charges.pop();
            self.bytes = without;
            self.add(smaller, rest);
        }
    }
}

/// A presentation time in seconds.
fn seconds(at_us: i64) -> f64 {
    at_us as f64 / 1e6
}

impl<F: FrontCard> DecodeHalf<F> {
    /// One picture before its pixels are asked for: the decoder's charge made true, and a picture
    /// nothing reads ticketed at once with no slot. `false`: the picture is done with. A picture is
    /// read by a detector due on it, by the visual tracker (every frame), or by a due still; the
    /// track side takes every shown frame's ticket all the same, so the trackers step on each.
    fn pass(&mut self, picture: &Picture) -> Result<bool, StageError> {
        self.true_up(picture)?;
        if picture.pts_us < 0 {
            return Ok(false); // before the presentation start: decoded to feed the reorder buffer
        }
        if !self.stills.holds(picture.pts_us) {
            return Ok(false); // outside the range of a clip: decoded for the frames in it
        }
        self.halt.check()?;
        // a video with no detector reads a frame only for a still that is due on it
        let at_us = picture.pts_us;
        if self.cadence(at_us).any()
            || self.hold == Hold::EveryFrame
            || self.stills.due(at_us, false)
        {
            return Ok(true);
        }
        let shown = self.number(picture);
        self.send(Flow::Frame(Ticket {
            shown,
            slot: None,
            answers: None,
            still: StillOutcome::None,
            jpeg: Vec::new(),
        }))?;
        Ok(false)
    }

    /// The detectors due on the next shown frame, which is at `at_us`.
    fn cadence(&self, at_us: i64) -> Ran {
        let picked = self.stills.picks(at_us);
        let due = |interval: u32| picked || self.frame_no.is_multiple_of(u64::from(interval) + 1);
        Ran {
            objects: self.config.objects.is_some() && due(self.config.interval),
            faces: self.want_faces && due(self.config.faces_interval),
        }
    }

    /// The next shown frame: its number, its geometry and the detectors due on it.
    fn number(&mut self, picture: &Picture) -> Shown {
        let ran = self.cadence(picture.pts_us);
        let seq = self.frame_no;
        self.frame_no += 1;
        let d = picture.display;
        Shown {
            seq,
            t_s: seconds(picture.pts_us),
            geometry: frame_geometry(
                (d.left, d.top, d.right, d.bottom),
                self.container,
                self.rotation,
            ),
            ran,
            decode_errors: self.clock.take_lost(&mut self.pending_errors),
        }
    }

    /// One shown frame, inside the display callback: its slot, its calls, its still, its ticket.
    /// `reads` receives the completion of the convert as soon as it is queued, so the caller has
    /// it when a later step fails.
    fn ticket(
        &mut self,
        frame: &DecodedFrame,
        reads: &mut Option<Box<dyn ReadsDone>>,
    ) -> Result<(), StageError> {
        let picture = frame.picture();
        if !self.pass(&picture)? {
            return Ok(());
        }
        let shown = self.number(&picture);
        let ran = shown.ran;
        if ran.any() {
            self.detector_frames += 1;
            let w = lookahead((self.active_videos)());
            self.ring
                .set_target(ring_target(w, self.config.interval, self.hold));
        }
        let started = Instant::now();
        let mut slot = self.slot(frame, &shown.geometry, reads)?;
        self.clock.add(StageName::Convert, started.elapsed());
        let answers = if ran.any() {
            let started = Instant::now();
            let answers = self.submit(&slot, shown.geometry.shown, ran)?;
            self.clock.add(StageName::Inputs, started.elapsed());
            Some(answers)
        } else {
            None
        };
        let (still, jpeg) = self.still(&mut slot, picture.pts_us, ran.any());
        let slot = if self.keeps(ran) {
            Some(slot)
        } else {
            // the resamples and the still read it on streams the next convert orders after
            slot.release();
            None
        };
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

    /// The decoder's charge made true to the surfaces it reports at `picture` (plan 06b section
    /// 3.4): a reduction is given back at once and never waits ([`Charged::shrink_to`]), a top-up
    /// (the difference) is retried while the card is busy, the charge held meanwhile.
    fn true_up(&mut self, picture: &Picture) -> Result<(), StageError> {
        let bytes = picture.decode_surfaces as usize
            * surface_bytes(picture.format, picture.coded_width, picture.coded_height);
        let held = self.decoder.bytes();
        if bytes == 0 || bytes == held {
            return Ok(());
        }
        let memory = &self.memory;
        if bytes < held {
            self.decoder.shrink_to(bytes, |n| memory.charge(n));
        } else {
            let more = retry_busy(self.busy, &self.halt, || memory.charge(bytes - held))?;
            self.decoder.add(more, bytes - held);
        }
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

    /// The still of a frame at `at_us` when one is due (only frames a detector ran on qualify, any
    /// frame of a video that runs none): encoded from the frame's slot, and the schedule told the
    /// outcome at once.
    fn still(
        &mut self,
        slot: &mut Lease<F::Memory>,
        at_us: i64,
        run: bool,
    ) -> (StillOutcome, Vec<u8>) {
        if !self.stills.due(at_us, run) {
            return (StillOutcome::None, Vec::new());
        }
        let started = Instant::now();
        let encoded = self.front.encode_still(slot, &self.halt);
        self.clock.add(StageName::Still, started.elapsed());
        self.clock.blocking();
        if let Err(e) = &encoded {
            tracing::warn!(t_s = seconds(at_us), error = %e, "the still of a due frame was skipped");
        }
        let settled = stills::settle(encoded);
        slot.add_reader(Release::HostComplete(HostContract::StillEncodeReturned));
        self.stills.settled(at_us, settled.0);
        settled
    }

    /// The first error of the sink, once there was one.
    fn check_latched(&self) -> Result<(), VideoError> {
        match &self.latched {
            Some(why) => Err(VideoError::Sink(why.clone())),
            None => Ok(()),
        }
    }

    /// Stops the run for `error` and keeps it for every later callback.
    fn latch(&mut self, error: &StageError) -> VideoError {
        if let Some(cause) = cause_of(error) {
            self.halt.stop(cause);
        }
        let why = error.to_string();
        self.latched = Some(why.clone());
        VideoError::Sink(why)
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

    fn wants(&mut self, picture: &Picture) -> Result<bool, VideoError> {
        self.check_latched()?;
        self.pass(picture).map_err(|e| self.latch(&e))
    }

    fn frame(&mut self, frame: &DecodedFrame) -> Result<Option<Box<dyn ReadsDone>>, VideoError> {
        self.check_latched()?;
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
                Err(self.latch(&e))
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
