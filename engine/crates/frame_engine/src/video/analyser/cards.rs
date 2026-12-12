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
    type Backend: VisualBackend<Error: std::fmt::Display> + HostCompleteStep + Send;

    /// A visual tracker backend for one video with `params`.
    ///
    /// # Errors
    ///
    /// [`AnalyseError`] when the card cannot give one.
    fn backend(&mut self, params: DcfParams) -> Result<Self::Backend, AnalyseError>;

    /// Returns once the convert that wrote `slot` is complete on the card, for a tracker that
    /// reads the slot on a stream the convert is not queued on. The convert's completion is an
    /// event; the wait is the host's, on the track thread, and costs nothing once the event is
    /// over (the detectors' answers, which come back first on a detector frame, depend on it).
    ///
    /// # Errors
    ///
    /// [`AnalyseError`] when the wait fails: the tracker must not read the slot.
    fn await_convert(&self, slot: &Lease<Self::Memory>) -> Result<(), AnalyseError>;

    /// Runs `step` on the visual tracker's view of the held slot `slot`: the lease keeps the slot
    /// allocated and unwritten for the length of the step.
    fn step_with<R>(
        &self,
        slot: &Lease<Self::Memory>,
        step: impl FnOnce(&<Self::Backend as VisualBackend>::Frame) -> R,
    ) -> R;

    /// How the tracker's reads of the slot just stepped end (plan 06b section 3.3).
    fn release_of_step(&self) -> Release<<Self::Memory as SlotMemory>::Fence>;
}
/// A visual tracker backend whose every call waits for its own stream before it returns, so its
/// reads of a frame are over when a step returns: the correlation filter's card backend (lane A2's
/// `finish`; lane E1 replaces the wait by an event fence) and its host backend.
pub trait HostCompleteStep {}

impl HostCompleteStep for gpu_track::dcf::device::GpuBackend {}
impl HostCompleteStep for gpu_track::dcf::CpuBackend {}
