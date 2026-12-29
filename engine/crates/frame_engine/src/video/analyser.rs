//! The analysis of one video on two threads (plan 06b sections 2 and 4): the decode side (`decode`,
//! a [`DecodeStage`](super::stage::DecodeStage)) and the track side (`track`, a
//! [`TrackStage`](super::stage::TrackStage)), joined by a bounded channel of tickets and the ring of
//! shown frames ([`Ring`]). This file holds the settings of a video and [`stages`], which admits it
//! and makes the two sides.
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

use gpu_track::profile::Profile;

use super::clip::ClipFrames;
use super::encoders::TrackEncoders;
use super::metrics::StageClock;
use super::proto::AnalyseRequest;
use super::ring::{Progress, Ring, SlotMemory};
use super::sampling::{FrameSize, StillSchedule, frame_geometry};
use super::service::AnalyseError;
use super::settings::DetectorInputs;
use super::stage::{
    BASE_SLOTS, Bounds, ENCODER_STALL, Halt, StageError, StagePair, decoder_estimate, retry_busy,
    ticket_cap,
};
use crate::wire::plan::FaceSpec;

mod appearance;
mod boxes;
mod cards;
mod crop_vectors;
mod decode;
mod groups;
mod inputs;
mod track;

pub use cards::{DeviceCall, EmbedCall, FrontCard, TrackCard};
use crop_vectors::CropVectors;
use decode::{Charged, DecodeHalf, Stills};
pub use groups::visual_params;
pub use inputs::{face_calls, object_canvas};
use track::TrackHalf;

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
pub fn stages<F, T>(front: F, track: T, setup: StageSetup) -> Result<StagePair, StageError>
where
    F: FrontCard,
    T: TrackCard<Memory = F::Memory>,
{
    // a video with no detector converts a frame only for a still that is due on it
    let request = &setup.request;
    let (every_s, most) = (request.sample_every_s, request.max_stills);
    let schedule = if setup.config.objects.is_some() || request.want_faces {
        StillSchedule::new(every_s, most)
    } else {
        StillSchedule::at_any_frame(every_s, most)
    };
    halves(front, track, setup, Stills::Rate(schedule))
}

/// As [`stages`], for a clip whose `frames` were picked: a still of each, whatever the request says
/// of a rate.
///
/// # Errors
///
/// As [`stages`].
pub fn clip_stages<F, T>(
    front: F,
    track: T,
    setup: StageSetup,
    frames: Arc<ClipFrames>,
) -> Result<StagePair, StageError>
where
    F: FrontCard,
    T: TrackCard<Memory = F::Memory>,
{
    halves(front, track, setup, Stills::Picked(frames))
}

fn halves<F, T>(
    front: F,
    mut track: T,
    setup: StageSetup,
    stills: Stills,
) -> Result<StagePair, StageError>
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
    let (decoder, (ring, releaser)) = retry_busy(bounds.busy, &halt, || {
        let decoder = Charged::admitted(estimate, |bytes| memory.charge(bytes))?;
        let ring = Ring::new(
            Arc::clone(&memory),
            BASE_SLOTS,
            shown,
            Arc::clone(&progress),
        )?;
        Ok((decoder, ring))
    })?;
    let (tx, rx) = crossbeam_channel::bounded(ticket_cap(config.interval));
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
        stills,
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
        decoder,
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

fn fault(e: impl std::fmt::Display) -> AnalyseError {
    AnalyseError(e.to_string())
}

#[cfg(test)]
mod tests;
