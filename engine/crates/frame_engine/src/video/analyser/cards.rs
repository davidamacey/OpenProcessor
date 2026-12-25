//! The two seams of the card behind a video's analysis: [`FrontCard`] (the decode side's card:
//! convert, inputs, calls, still) and [`TrackCard`] (the track side's), and the [`DeviceCall`]
//! the front submits. The rules in `analyser.rs` are tested against stubs of these; `card.rs` is
//! the real card.

use std::sync::Arc;

use gpu_track::dcf::{DcfParams, VisualBackend};
use gpu_video::session::{DecodedFrame, ReadsDone};

use super::AnalyseError;
use crate::branches::InputSpec;
use crate::kernels::Resample;
use crate::video::encoders::CropCall;
use crate::video::ring::{Lease, Release, SlotMemory};
use crate::video::sampling::Geometry;
use crate::video::stage::{Answer, Halt, StageError};

/// One model call on the resident frame: the input is written from the frame (one canvas per
/// batch element: the resample's window, the fill around it) and the named outputs come back.
#[derive(Debug)]
pub struct DeviceCall<'a> {
    /// The model's name.
    pub model: &'a str,
    /// The input tensor.
    pub input: &'a InputSpec,
    /// The value of every byte of the input no resample writes (the canvas's padding).
    pub fill: u8,
    /// The resamples of the frame into the input: one per batch element, each its canvas.
    pub resamples: &'a [Resample],
    /// The outputs to return.
    pub outputs: &'static [&'static str],
}

/// One appearance-encoder call on the resident frame: the model and the crops its input is written
/// from.
#[derive(Debug)]
pub struct EmbedCall<'a> {
    /// The encoder model's name.
    pub model: &'a str,
    /// The outputs to return.
    pub outputs: &'static [&'static str],
    /// The call's input and how it is written from the frame.
    pub call: &'a CropCall,
}

/// The card on the decode side.
pub trait FrontCard: Send + 'static {
    /// The memory of the video's ring.
    type Memory: SlotMemory;

    /// The memory the video's ring allocates its slots from.
    fn memory(&self) -> Arc<Self::Memory>;

    /// Inside the display callback: queues the shown frame of `frame` (the crop of `geometry`,
    /// turned) into the slot `into` and returns without waiting for the card. The returned
    /// completion says when the card finished reading `frame`, which is when the decoder may
    /// unmap its surface; `None` is a convert that reads nothing past this call. Work queued on
    /// the front's own stream is ordered after the convert by the stream; a reader on another
    /// stream orders itself after it ([`FrontCard::encode_still`],
    /// [`TrackCard::await_convert`]).
    ///
    /// # Errors
    ///
    /// [`AnalyseError`] for a fault of the card; nothing queued still reads `frame` then.
    fn convert(
        &mut self,
        frame: &DecodedFrame,
        geometry: &Geometry,
        into: &mut <Self::Memory as SlotMemory>::Buf,
    ) -> Result<Option<Box<dyn ReadsDone>>, AnalyseError>;

    /// Writes every call's input from the shown frame `from` and submits the calls together;
    /// never waits for an answer. The answers come back in the order of `calls`. An input slot
    /// the card has no room for is waited for within [`BUSY_BOUND`](crate::video::stage::BUSY_BOUND),
    /// looking at `halt`.
    ///
    /// # Errors
    ///
    /// [`StageError::Busy`] when no input slot came free, [`StageError::Halted`] when the run
    /// halted meanwhile, [`StageError::Fault`] when the card fails before a call goes out.
    fn submit(
        &mut self,
        from: &Lease<Self::Memory>,
        calls: &[DeviceCall<'_>],
        halt: &Halt,
    ) -> Result<Vec<Answer>, StageError>;

    /// The lowest score a compact read of the face detector `model` may drop, when it is loaded
    /// with one (the photo path's [`crate::photo::device::Device::detector_floor`]); `None` reads
    /// every anchor.
    fn detector_floor(&self, _model: &str) -> Option<f32> {
        None
    }

    /// The JPEG of the shown frame `from`; host-complete on return (the encoder's stream was
    /// waited for). An encoder the card has none free of is waited for, looking at `halt`.
    ///
    /// # Errors
    ///
    /// [`AnalyseError`] when the encode fails, no encoder came free or the run halted: the still
    /// is skipped.
    fn encode_still(
        &mut self,
        from: &Lease<Self::Memory>,
        halt: &Halt,
    ) -> Result<Vec<u8>, AnalyseError>;
}

/// The card on the track side.
pub trait TrackCard: Send + 'static {
    /// The memory of the video's ring (the decode side's).
    type Memory: SlotMemory;
    /// The visual tracker's backend.
    type Backend: VisualBackend<Error: std::fmt::Display> + Send;

    /// A visual tracker backend for one video with `params`.
    ///
    /// # Errors
    ///
    /// [`AnalyseError`] when the card cannot give one.
    fn backend(&mut self, params: DcfParams) -> Result<Self::Backend, AnalyseError>;

    /// Orders what `backend` queues from now on after the convert that wrote `slot`, for a tracker
    /// that reads the slot on a stream the convert is not queued on. The convert's completion is
    /// an event; the backend's stream waits for it on the card and the host waits for nothing.
    /// Called for each backend of a step, before the step.
    ///
    /// # Errors
    ///
    /// [`AnalyseError`] when the wait cannot be queued: the tracker must not read the slot.
    fn await_convert(
        &self,
        slot: &Lease<Self::Memory>,
        backend: &Self::Backend,
    ) -> Result<(), AnalyseError>;

    /// Writes every call's input from the held slot `from` and submits the calls together through
    /// the shared model queues, as the decode side's detector calls go; never waits for an answer.
    /// The answers come back in the order of `calls`. The reads of the slot are given to it as a
    /// release by event ([`Lease::add_reader`](crate::video::ring::Lease::add_reader)), so the
    /// slot's next writer waits for them on the card and the host waits for nothing.
    ///
    /// # Errors
    ///
    /// [`StageError::Busy`] when no input slot came free, [`StageError::Halted`] when the run
    /// halted meanwhile, [`StageError::Fault`] when the card fails before a call goes out.
    fn embed(
        &mut self,
        from: &mut Lease<Self::Memory>,
        calls: &[EmbedCall<'_>],
        halt: &Halt,
    ) -> Result<Vec<Answer>, StageError>;

    /// Runs `step` on the visual tracker's view of the held slot `slot`: the lease keeps the slot
    /// allocated and unwritten for the length of the step.
    fn step_with<R>(
        &self,
        slot: &Lease<Self::Memory>,
        step: impl FnOnce(&<Self::Backend as VisualBackend>::Frame) -> R,
    ) -> R;

    /// How the tracker's reads of the slot just stepped end (plan 06b section 3.3): the fence of
    /// everything the backend queued on its stream so far, recorded after the step returned, so
    /// the slot's next writer waits on the card and the host waits for nothing (plan 14 section
    /// 4.9). A backend whose calls complete before they return answers with a fence that is
    /// complete already.
    ///
    /// The card's fence is a new event per step: one create, one record and, once the slot is
    /// written again, one destroy, about 1 to 2 microseconds in all; a pool of events is possible
    /// if the video round counts show that it matters.
    ///
    /// # Errors
    ///
    /// [`AnalyseError`] when the fence cannot be recorded; the backend's work has then been waited
    /// for, so the slot is free to go back.
    fn release_of_step(
        &self,
        backend: &Self::Backend,
    ) -> Result<Release<<Self::Memory as SlotMemory>::Fence>, AnalyseError>;
}
