//! The seam between one photo's flow and the card: what the flow hands to the pools (a decode
//! with its round-1 writes, a launch of round-2 writes and blur sums, a crop JPEG), the region
//! slices model inputs live in, the upload of values the host made into a slice (the second model
//! of a branch reading what the host made of the first's answer), the read-back of a slice the host is
//! to have, and the model call. The GPU pipeline (`engine.rs`) fills it with
//! `gpu_frame`; the photo tests fill it with host threads and a host slab, so the flow (stages,
//! bounds, cancellation, failures) runs without a card.
//!
//! Ownership is the plan's (section 2.3): a slice goes into the job that writes it and comes back
//! after that job's stream was waited for; the frame is held by the photo and borrowed by jobs
//! through an `Arc`, each job waiting for its own stream before it lets go; the frame budget's
//! permit travels with the frame, falls to what the later rounds need once the lane has waited for
//! its stream, and is released with the frame.

use std::future::Future;
use std::sync::Arc;
use std::time::Duration;

use bytes::Bytes;
use gpu_frame::{
    CallError, CallSuppression, CallTurn, CancelToken, InferCall, InputTensor, JobError, JobHandle,
    OutputTensor, Refused, SliceError,
};
use tokio::time::Instant;

use crate::admission::FrameHold;
use crate::branches::InputSpec;
use crate::branches::crops::CropJpeg;
use crate::branches::derivatives::{Rendered, RenditionJob};
use crate::branches::faces::warp::FaceWarps;
use crate::branches::ocr::LineWarp;
use crate::branches::signals::{Picture, Signals};
use crate::fault::GpuFault;
use crate::kernels::Resample;
use crate::photo::source::Origin;
use crate::pipeline::RequestState;

/// Seconds per stage measured inside a job, added to the photo's clock.
pub type Stages = Vec<(&'static str, f64)>;

/// What a job writes into one region slice: all of it filled first (the canvas, the squares'
/// margins), then each resample, timed as `stage`.
#[derive(Debug)]
pub struct Write<I> {
    /// The region slice this write fills.
    pub input: I,
    /// Byte value that first fills the whole slice, or `None` to leave it as it is.
    pub fill: Option<u8>,
    /// The resamples written into the slice, in order.
    pub resamples: Vec<Resample>,
    /// Stage the write's seconds are counted under.
    pub stage: &'static str,
}

/// A decode on a lane: nvJPEG, the orientation, the size check, then the round-1 writes and one
/// wait for the lane's stream.
pub struct DecodeJob<I> {
    /// What the decoder reads, a slice of the request message (`Source::image`).
    pub image: Bytes,
    /// nvJPEG with its EXIF orientation, or the host decode.
    pub origin: Origin,
    /// The oriented size the header promised; a decode of another size is refused.
    pub size: (u32, u32),
    /// The round-1 writes done after the decode, one per input slice.
    pub writes: Vec<Write<I>>,
    /// The colour table gathered over the oriented frame before the writes, for a photo whose
    /// profile converts (`colour.py`); held to the job's stream wait.
    pub colour: Option<crate::colour::Table>,
    /// Held as long as the frame (the frame budget's permit).
    pub hold: Box<dyn FrameHold>,
    /// The bytes `hold` falls to once the lane's stream was waited for, when the decode's own copies
    /// and scratch are gone; `None` keeps all of it.
    pub keep: Option<u64>,
    /// The host decode budget's permit of a host-route photo, dropped by the lane once the decoded
    /// frame is on the card and the host copy is gone: the host bytes are free from then on.
    pub host_hold: Option<Box<dyn Send + Sync>>,
    /// The request the job belongs to, for its stage and cancel state.
    pub request: Arc<RequestState>,
}

/// What a decode gave.
pub enum Decoded<F, I> {
    /// The oriented frame and the written slices, in the order of the writes.
    Frame {
        /// The oriented frame on the card, shared by the later rounds.
        frame: Arc<F>,
        /// The slices that were written, in the order of the writes.
        inputs: Vec<I>,
        /// Seconds per stage measured inside the job.
        stages: Stages,
    },
    /// No frame: `decoder` or `gpu_memory`; the slices were dropped after the stream wait.
    Refused {
        /// The photo status that refuses the image, `decoder` or `gpu_memory`.
        status: &'static str,
        /// Seconds per stage measured before the refusal.
        stages: Stages,
    },
}

/// Round-2 kernels on the launch pool: the writes, the warps, then the blur sums of `blur`, one
/// wait.
pub struct LaunchJob<F, I> {
    /// The frame the kernels read.
    pub frame: Arc<F>,
    /// The round-2 writes, one per input slice.
    pub writes: Vec<Write<I>>,
    /// The round-2 warps, one per input slice.
    pub warps: Vec<Warp<I>>,
    /// Rectangles `x1, y1, x2, y2` in frame pixels whose Laplacian sums are taken; may be empty.
    pub blur: Vec<[i64; 4]>,
    /// Stage the blur sums' seconds are counted under (`blur`, `face_blur`).
    pub blur_stage: &'static str,
    /// Also count the dark and bright grey values of the `blur` rectangles (`box_exposure`).
    pub exposure: bool,
    /// The picture whose `quality_sums` the job also answers (the `signals` branch), or `None`.
    pub signals: Option<Picture>,
    /// The request the job belongs to, for its stage and cancel state.
    pub request: Arc<RequestState>,
}

/// What a launch gave: the written slices in order and one sum pair per blur rectangle.
pub struct Launched<I> {
    /// The slices that were written, in the order of the writes.
    pub inputs: Vec<I>,
    /// The slices the warps wrote, in the order of the warps.
    pub warped: Vec<I>,
    /// `(sum, sum of squares)` of the Laplacian for each blur rectangle, in the order sent.
    pub blur: Vec<[i64; 2]>,
    /// `(dark, bright)` grey counts for each blur rectangle, in the order sent; empty unless the
    /// job asked for them.
    pub exposure: Vec<[i64; 2]>,
    /// The sums and colour counts of the job's `signals` picture, when it had one.
    pub signals: Option<Signals>,
    /// Seconds per stage measured inside the job.
    pub stages: Stages,
}

/// Which warp kernel writes a slice, with its parameters: one variant per kernel, matched by
/// name at the launch (no catch-all arm), so a kernel the launch stage does not know fails to
/// compile.
#[derive(Debug, Clone, PartialEq)]
pub enum WarpKind {
    /// `faces_warp.cu`: aligned face crops for the recogniser.
    Faces(FaceWarps),
    /// `ocr_warp.cu`: text lines for the recogniser.
    Text(LineWarp),
}

/// What a warp kernel writes into one region slice (the whole slice), timed as `stage`.
#[derive(Debug)]
pub struct Warp<I> {
    /// The region slice the warp fills.
    pub input: I,
    /// The kernel and its parameters.
    pub kind: WarpKind,
    /// Stage the warp's seconds are counted under.
    pub stage: &'static str,
}

/// One variant cut of a request's `derived.cuts`: the context rectangle of the frame and the bounds
/// its long side is scaled into.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CutSpec {
    /// Frame rectangle `x1, y1, x2, y2` (the last two exclusive), padding included.
    pub rect: [i64; 4],
    /// Enlarge the cut until its long side is this; 0 for no bound.
    pub min_side: u32,
    /// Shrink the cut until its long side is this; 0 for no bound.
    pub max_side: u32,
}

/// The input of a call that reads values the host made: `[batch, bytes per item]` uint8, the
/// little-endian words of the model's `f32` values (`models/blendshape_v2/config.pbtxt`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ValuesSpec {
    /// The model's input tensor name.
    pub name: &'static str,
    /// `[batch, bytes per item]`.
    pub shape: [i64; 2],
}

impl ValuesSpec {
    /// Its bytes (uint8, so the element count).
    pub fn bytes(&self) -> usize {
        self.shape
            .iter()
            .map(|d| usize::try_from(*d).unwrap_or(0))
            .product()
    }
}

/// What a model call reads: pixels the kernels wrote from the frame, or values the host made.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CallInput {
    /// A uint8 CHW batch written from the frame.
    Pixels(InputSpec),
    /// Bytes the host made, written by [`Device::upload`].
    Values(ValuesSpec),
}

impl CallInput {
    /// The model's input tensor name.
    pub fn name(&self) -> &'static str {
        match self {
            Self::Pixels(s) => s.name,
            Self::Values(s) => s.name,
        }
    }

    /// The input's dimensions, batch first.
    pub fn dims(&self) -> &[i64] {
        match self {
            Self::Pixels(s) => &s.shape,
            Self::Values(s) => &s.shape,
        }
    }

    /// Its bytes.
    pub fn bytes(&self) -> usize {
        match self {
            Self::Pixels(s) => s.bytes(),
            Self::Values(s) => s.bytes(),
        }
    }
}

/// Host bytes written into one region slice (the whole of it), on the finish pool, one wait.
pub struct Upload<I> {
    /// The slice the bytes go into; exactly their length.
    pub slice: I,
    /// The bytes.
    pub bytes: Vec<u8>,
}

/// One model call reading one slice; the slice comes back with the answer.
pub struct ModelCall<I> {
    /// Name of the model on the server.
    pub model: String,
    /// The input tensor's name and shape.
    pub input: CallInput,
    /// The region slice holding the input; the call owns it until the answer returns it.
    pub slice: I,
    /// Names of the output tensors to read back.
    pub outputs: Vec<&'static str>,
    /// The request's deadline; the call's own bound is the smaller of it and the per-call timeout.
    pub deadline: Instant,
    /// What the call asks a detector's suppression to use ([`CallSuppression::NONE`] for the
    /// model's own).
    pub suppression: CallSuppression,
    /// Whose call it is and how urgent: the photo's.
    pub turn: CallTurn,
}

impl<I> ModelCall<I> {
    /// This call as the models take it, reading `inputs` (its slice).
    pub fn as_infer<'a>(&'a self, inputs: &'a [InputTensor<'a>]) -> InferCall<'a> {
        InferCall {
            model: &self.model,
            inputs,
            outputs: &self.outputs,
            deadline: self.deadline,
            turn: self.turn,
            suppression: self.suppression,
        }
    }
}

/// What a pool job returns: a handle to wait on, or why it was not accepted; inside, the job's result or the GPU fault.
pub type JobResult<T> = Result<JobHandle<Result<T, GpuFault>>, JobError>;

/// The card as one photo's flow uses it.
pub trait Device: Send + Sync + 'static {
    /// The decoded frame on the card, shared by the rounds of one photo.
    type Frame: Send + Sync + 'static;
    /// A region slice that one model call reads.
    type Input: Send + Sync + 'static;

    /// Whether the context is lost (every photo is then refused).
    fn lost(&self) -> bool;

    /// The lowest score a compact read of the face detector `model` may drop, when it is loaded
    /// with one. A photo whose threshold is at or above it asks for the compact answer
    /// ([`crate::branches::faces::cells`]); `None` (the default) reads every anchor.
    fn detector_floor(&self, _model: &str) -> Option<f32> {
        None
    }

    /// A slice of the input region, waiting at most `wait` for room.
    fn slice(
        &self,
        bytes: usize,
        wait: Duration,
    ) -> impl Future<Output = Result<Self::Input, SliceError>> + Send;

    /// A slice of the input region when a block holds it now, never waiting.
    ///
    /// # Errors
    ///
    /// The region has no block for it now or is smaller than it, with what the region held then.
    fn slice_now(&self, bytes: usize) -> Result<Self::Input, Refused>;

    /// Decodes on a lane and writes the round-1 inputs.
    ///
    /// # Errors
    ///
    /// The pool is shut down, or the job is cancelled, panics or, inside the handle, the GPU work fails.
    fn decode(
        &self,
        job: DecodeJob<Self::Input>,
        cancel: &CancelToken,
    ) -> JobResult<Decoded<Self::Frame, Self::Input>>;

    /// Runs the round-2 kernels on the launch pool.
    ///
    /// # Errors
    ///
    /// The pool is shut down, or the job is cancelled, panics or, inside the handle, the GPU work fails.
    fn launch(
        &self,
        job: LaunchJob<Self::Frame, Self::Input>,
        cancel: &CancelToken,
    ) -> JobResult<Launched<Self::Input>>;

    /// The JPEG of `rect` (`x1, y1, x2, y2`) of the frame, on the finish pool.
    ///
    /// # Errors
    ///
    /// The pool is shut down, or the job is cancelled, panics or, inside the handle, the copy or encode fails.
    fn crop_jpeg(
        &self,
        frame: Arc<Self::Frame>,
        rect: [i64; 4],
        cancel: &CancelToken,
    ) -> JobResult<CropJpeg>;

    /// The JPEG of a variant cut of the frame, scaled to its bounds, on the finish pool. The
    /// engine-wide crop cap does not apply: the cut carries its own bounds.
    ///
    /// # Errors
    ///
    /// The pool is shut down, or the job is cancelled, panics or, inside the handle, the copy, the resize or the encode fails.
    fn cut_jpeg(
        &self,
        frame: Arc<Self::Frame>,
        cut: CutSpec,
        cancel: &CancelToken,
    ) -> JobResult<CropJpeg>;

    /// The renditions of the frame, rendered and JPEG-encoded on the launch pool.
    ///
    /// # Errors
    ///
    /// The pool is shut down, or the job is cancelled, panics or, inside the handle, a resample or encode fails.
    fn renditions(
        &self,
        job: RenditionJob<Self::Frame>,
        cancel: &CancelToken,
    ) -> JobResult<Rendered>;

    /// Runs `f` on the finish pool: CPU post-processing of one photo (anchor decode and NMS, CTC,
    /// box geometry), never a blocking wait and never work that feeds the card. The job waits in
    /// the finish pool's queue, which admission bounds; a photo cancelled before the job starts
    /// drops it unrun.
    ///
    /// # Errors
    ///
    /// The pool is shut down, or the job is cancelled before it starts or panics (a panic fails
    /// the job, never the pool thread).
    fn host<T: Send + 'static>(
        &self,
        f: impl FnOnce() -> T + Send + 'static,
        cancel: &CancelToken,
    ) -> JobResult<T>;

    /// A colour table's bytes uploaded to the card, charged to the frame cap. Called on a pool
    /// thread (it binds the context and waits for its own copy).
    ///
    /// # Errors
    ///
    /// The allocation is refused (`gpu_memory`) or the copy fails.
    fn colour_table(&self, host: &[u8]) -> Result<crate::colour::Table, GpuFault>;

    /// Writes `job.bytes` into `job.slice` on the finish pool and waits for the copy (one wait), so
    /// the slice holds a model input the host made; the slice comes back.
    ///
    /// # Errors
    ///
    /// The pool is shut down, or the job is cancelled, panics or, inside the handle, the bytes do not
    /// fill the slice or the copy fails.
    fn upload(&self, job: Upload<Self::Input>, cancel: &CancelToken) -> JobResult<Self::Input>;

    /// Copies the first `bytes` of `slice` to the host on the finish pool and waits for the copy (one
    /// wait). The slice is one a job wrote and waited for; it comes back with the bytes.
    ///
    /// # Errors
    ///
    /// The pool is shut down, or the job is cancelled, panics or, inside the handle, the slice is shorter
    /// than `bytes`, its writer was not waited for or the copy fails. Each of them gives the slice back.
    fn read_back(
        &self,
        slice: Self::Input,
        bytes: usize,
        cancel: &CancelToken,
    ) -> JobResult<(Vec<u8>, Self::Input)>;

    /// Send one call; dropping the future cancels it and gives the slice back.
    fn infer(
        self: Arc<Self>,
        call: ModelCall<Self::Input>,
    ) -> impl Future<Output = (Result<Vec<OutputTensor>, CallError>, Self::Input)> + Send + 'static;

    /// A call failed: a failure that may mean the server is gone asks for a health probe now.
    fn call_failed(&self, error: &CallError);
}
