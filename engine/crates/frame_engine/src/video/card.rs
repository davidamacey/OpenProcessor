//! The real [`Pixels`]: the card side of one video's analysis, over the resources of the photo
//! engine (its context, frame pool, input region, resample kernels, nvJPEG and model calls), so a
//! video frame meets the same resident models a photo does.
//!
//! One [`GpuPixels`] per video, on a stream of its own, on the blocking thread that runs the video:
//!
//! 1. [`Pixels::load`]: the decoded planes become the shown RGB frame in a pool buffer
//!    (`video.cu`), and the stream is waited for, because the decoder reuses its surface when the
//!    call returns;
//! 2. [`Pixels::infer`]: the input slot is taken from the region, filled, written by the
//!    photo path's resample kernels, the stream waited for, and the call awaited on the runtime;
//! 3. [`Pixels::encode_jpeg`]: nvJPEG, on an encoder the videos share ([`Stills`]): a still is
//!    rare (one a second at most) and an encoder holds tens of MiB once it has encoded a frame, so
//!    the card keeps at most two, not one per video.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, PoisonError};
use std::time::Duration;

use gpu_frame::{
    CallTurn, Chroma, Context, DeviceBuf, DeviceRange, Encoder, Encoders, FramePool, InferCall,
    InputArena, InputSlot, InputTensor, ModelCalls, OutputTensor, Stream, WaitOnDrop,
};
use gpu_track::dcf::DcfParams;
use gpu_track::dcf::device::{DcfKernels, FrameView, GpuBackend};
use gpu_video::session::DecodedFrame;
use tokio::runtime::Handle;
use tokio::time::Instant;

use super::analyser::{DeviceCall, Pixels};
use super::analysers::PixelsFactory;
use super::kernel::VideoKernels;
use super::sampling::Geometry;
use super::service::AnalyseError;
use super::stills::STILL_QUALITY;
use crate::branches::InputSpec;
use crate::fault::GpuFault;
use crate::kernels::{FrameRef, PrepKernels, WEIGHT_CACHE_BYTES, WeightCache};
use gpu_frame::Kernels;

/// How long an input slot is waited for when the region is full.
const SLOT_WAIT: Duration = Duration::from_secs(30);
/// The bound of one model call.
const CALL_TIMEOUT: Duration = Duration::from_secs(30);
/// How long a video's call waits in a model's queue for company. A video's frames are serial, so a
/// call waiting for a preferred batch holds its own video back and gains only what other videos
/// have queued by then, which a zero-delay call takes along anyway. Zero until a measured delay
/// (0 to 1 ms, the wave's queue-time and rows-per-batch series) says otherwise.
const VIDEO_CALL_DELAY: Duration = Duration::ZERO;

/// What the engine lends the video service: the photo engine's card resources.
pub struct CardParts {
    /// The card's context.
    pub ctx: Arc<Context>,
    /// The pool every frame is allocated from, and its cap.
    pub frames: FramePool,
    /// The arena whose slots carry model inputs.
    pub region: InputArena,
    /// What makes an nvJPEG encoder.
    pub encoders: Encoders,
}

/// The shown frame on the card.
struct Rgb {
    buf: DeviceBuf,
    width: u32,
    height: u32,
}

impl DeviceRange for Rgb {
    fn device_addr(&self) -> u64 {
        self.buf.device_addr()
    }

    fn byte_len(&self) -> usize {
        self.buf.byte_len()
    }
}

impl FrameRef for Rgb {
    fn width(&self) -> u32 {
        self.width
    }

    fn height(&self) -> u32 {
        self.height
    }
}

/// At most `limit` values, lent out one caller at a time and kept for the next: made only when
/// none is free, and a caller past the limit waits (bounded) for one to come back.
#[derive(Debug)]
pub struct Shelf<T> {
    state: Mutex<Kept<T>>,
    back: Condvar,
    limit: usize,
    wait: Duration,
}

#[derive(Debug)]
struct Kept<T> {
    free: Vec<T>,
    made: usize,
}

impl<T> Shelf<T> {
    /// A shelf of at most `limit` values (at least one) whose callers wait up to `wait` for one.
    #[must_use]
    pub fn new(limit: usize, wait: Duration) -> Self {
        Self {
            state: Mutex::new(Kept {
                free: Vec::new(),
                made: 0,
            }),
            back: Condvar::new(),
            limit: limit.max(1),
            wait,
        }
    }

    /// Runs `use_it` on a kept value, or on one `make` gives when none is free and fewer than the
    /// limit exist, and keeps the value afterwards (also when `use_it` failed: a failed encode
    /// leaves a usable encoder).
    ///
    /// # Errors
    ///
    /// `make`'s error; `busy`'s when no value came back within the wait; `use_it`'s result is
    /// returned as it is.
    pub fn with<R, E>(
        &self,
        make: impl FnOnce() -> Result<T, E>,
        use_it: impl FnOnce(&mut T) -> Result<R, E>,
        busy: impl FnOnce() -> E,
    ) -> Result<R, E> {
        let deadline = std::time::Instant::now() + self.wait;
        let mut kept = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        let mut value = loop {
            if let Some(v) = kept.free.pop() {
                drop(kept);
                break v;
            }
            if kept.made < self.limit {
                kept.made += 1;
                drop(kept);
                match make() {
                    Ok(v) => break v,
                    Err(e) => {
                        self.state
                            .lock()
                            .unwrap_or_else(PoisonError::into_inner)
                            .made -= 1;
                        self.back.notify_one();
                        return Err(e);
                    }
                }
            }
            let left = deadline.saturating_duration_since(std::time::Instant::now());
            if left.is_zero() {
                return Err(busy());
            }
            kept = self
                .back
                .wait_timeout(kept, left)
                .unwrap_or_else(PoisonError::into_inner)
                .0;
        };
        let out = use_it(&mut value);
        self.state
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .free
            .push(value);
        self.back.notify_one();
        out
    }

    /// Values made and not lost to a failed make.
    pub fn made(&self) -> usize {
        self.state
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .made
    }
}

/// The still encoders the videos share, each on a stream of its own.
pub type Stills = Shelf<Encoder>;

/// Still encoders the card keeps at most. A still takes milliseconds and a video asks for one at
/// most once a second of media; six slots made four encoders unbounded (26.7 MiB each at 1080p),
/// and two serve them with a short wait at worst.
const STILL_ENCODERS: usize = 2;

/// Everything the videos share.
pub struct Card<M: ModelCalls> {
    parts: CardParts,
    stills: Stills,
    prep: PrepKernels,
    video: VideoKernels,
    calls: Arc<M>,
    runtime: Handle,
    visual: Option<Arc<DcfKernels>>,
    /// Videos opened so far: each gets its own round-robin key in the models' queues.
    opened: AtomicU64,
}

impl<M: ModelCalls + 'static> Card<M> {
    /// The card side over `parts`, calling models through `calls`; `runtime` is the tokio runtime
    /// the calls are awaited on from the videos' blocking threads. `visual` is the correlation
    /// filter's kernels, present when the tracker's configuration selects that tracker.
    ///
    /// # Errors
    ///
    /// The kernels cannot be loaded for the card.
    pub fn new(
        parts: CardParts,
        calls: Arc<M>,
        runtime: Handle,
        visual: Option<Arc<DcfKernels>>,
    ) -> Result<Self, GpuFault> {
        let loader = Kernels::new(&parts.ctx)?;
        let prep = PrepKernels::load(&loader)?;
        let video = VideoKernels::load(&parts.ctx)?;
        Ok(Self {
            parts,
            stills: Stills::new(STILL_ENCODERS, SLOT_WAIT),
            prep,
            video,
            calls,
            runtime,
            visual,
            opened: AtomicU64::new(0),
        })
    }

    /// The round-robin key of the next video. It is never the default key photos share, and no
    /// two videos of one card share one, so videos and photos each take turns in a model's queue.
    fn next_owner(&self) -> [u8; 16] {
        let n = self.opened.fetch_add(1, Ordering::Relaxed) + 1;
        u128::from(n).to_le_bytes()
    }
}

/// One video's card side.
pub struct GpuPixels<M: ModelCalls> {
    // before the stream: the buffer is freed in order on it
    frame: Option<Rgb>,
    // the visual tracker's view of `frame`
    view: Option<FrameView>,
    weights: WeightCache<DeviceBuf>,
    stream: Arc<Stream>,
    card: Arc<Card<M>>,
    rotation_deg: i32,
    owner: [u8; 16],
}

fn fault(e: impl std::fmt::Display) -> AnalyseError {
    AnalyseError(e.to_string())
}

impl<M: ModelCalls + 'static> GpuPixels<M> {
    /// A video's card side, turning its frames by `rotation_deg`.
    ///
    /// # Errors
    ///
    /// The stream cannot be made.
    pub fn open(card: &Arc<Card<M>>, rotation_deg: i32) -> Result<Self, AnalyseError> {
        let ctx = &card.parts.ctx;
        ctx.bind().map_err(fault)?;
        let stream = Stream::new(ctx).map_err(fault)?;
        Ok(Self {
            frame: None,
            view: None,
            weights: WeightCache::new(WEIGHT_CACHE_BYTES),
            stream,
            card: Arc::clone(card),
            rotation_deg,
            owner: card.next_owner(),
        })
    }

    fn write_input(
        &mut self,
        frame: &Rgb,
        call: &DeviceCall<'_>,
        slice: &InputSlot,
    ) -> Result<(), GpuFault> {
        let card = &self.card;
        let sets = call
            .resamples
            .iter()
            .map(|r| {
                card.prep
                    .weights(&mut self.weights, &card.parts.frames, &self.stream, r)
            })
            .collect::<Result<Vec<_>, _>>()?;
        // the memset and the resamples are queued on the stream: if one launch fails or panics, the
        // earlier ones still write the slot, which goes back to the region as the caller unwinds
        let mut wait = WaitOnDrop::new(Arc::clone(&self.stream));
        self.stream.memset(slice, 0, slice.byte_len(), call.fill)?;
        for (r, set) in call.resamples.iter().zip(&sets) {
            card.prep
                .resample(&card.parts.frames, &self.stream, frame, slice, r, set)?;
        }
        self.stream.synchronize()?;
        wait.disarm();
        Ok(())
    }
}

impl<M: ModelCalls + 'static> Pixels for GpuPixels<M> {
    type Backend = GpuBackend;

    fn backend(&mut self, params: DcfParams) -> Result<GpuBackend, AnalyseError> {
        let Some(kernels) = &self.card.visual else {
            return Err(AnalyseError(
                "the configuration selects the visual tracker and the card has no kernels for it"
                    .into(),
            ));
        };
        self.card.parts.ctx.bind().map_err(fault)?;
        GpuBackend::new(kernels, params).map_err(fault)
    }

    fn resident(&self) -> Option<&FrameView> {
        self.view.as_ref()
    }

    fn load(&mut self, frame: &DecodedFrame, geometry: &Geometry) -> Result<(), AnalyseError> {
        let card = Arc::clone(&self.card);
        card.parts.ctx.bind().map_err(fault)?;
        self.view = None;
        let (width, height) = (geometry.shown.width, geometry.shown.height);
        let bytes = width as usize * height as usize * 3;
        let reuse = matches!(&self.frame, Some(f) if f.width == width && f.height == height);
        if !reuse {
            self.frame = None;
            let buf = card
                .parts
                .frames
                .alloc(bytes, &self.stream)
                .map_err(fault)?;
            self.frame = Some(Rgb { buf, width, height });
        }
        let Some(rgb) = &self.frame else {
            return Err(AnalyseError("no frame buffer".into()));
        };
        card.video
            .convert(&self.stream, frame, geometry, self.rotation_deg, rgb)
            .map_err(fault)?;
        // SAFETY: `rgb` is `width * height * 3` bytes of this card side's pool buffer; it is kept
        // (and never written but by `load`, which makes a new view) until the next `load` or the
        // drop of `self`, and the tracker reads the view only between those, on this thread.
        self.view = Some(unsafe {
            FrameView::from_device(rgb.device_addr(), width as usize, height as usize)
        });
        // the decoder reuses its surface once this returns
        self.stream.synchronize().map_err(fault)
    }

    fn infer(&mut self, call: &DeviceCall<'_>) -> Result<Vec<OutputTensor>, AnalyseError> {
        let card = Arc::clone(&self.card);
        card.parts.ctx.bind().map_err(fault)?;
        let Some(frame) = self.frame.take() else {
            return Err(AnalyseError("no frame is loaded".into()));
        };
        let result = self.run_call(&card, &frame, call);
        self.frame = Some(frame);
        result
    }

    fn encode_jpeg(&mut self) -> Result<Vec<u8>, AnalyseError> {
        let Some(frame) = &self.frame else {
            return Err(AnalyseError("no frame is loaded".into()));
        };
        // `load` waited for the frame's writes, so an encoder on another stream reads it whole
        let parts = &self.card.parts;
        parts.ctx.bind().map_err(fault)?;
        self.card.stills.with(
            || {
                let stream = Stream::new(&parts.ctx).map_err(fault)?;
                parts.encoders.create(&stream).map_err(fault)
            },
            |encoder| {
                encoder
                    .encode(
                        frame,
                        (frame.width, frame.height),
                        u32::from(STILL_QUALITY),
                        Chroma::default(),
                    )
                    .map_err(fault)
            },
            || AnalyseError(format!("no still encoder came free within {SLOT_WAIT:?}")),
        )
    }
}

impl<M: ModelCalls + 'static> GpuPixels<M> {
    fn run_call(
        &mut self,
        card: &Card<M>,
        frame: &Rgb,
        call: &DeviceCall<'_>,
    ) -> Result<Vec<OutputTensor>, AnalyseError> {
        let InputSpec { name, shape } = call.input;
        let slice = card
            .parts
            .region
            .slice_blocking(call.input.bytes(), SLOT_WAIT)
            .map_err(fault)?;
        self.write_input(frame, call, &slice).map_err(fault)?;
        let inputs = [InputTensor {
            name,
            datatype: InputSpec::DATATYPE,
            shape,
            slice: &slice,
            body: None,
        }];
        card.runtime
            .block_on(card.calls.infer(InferCall {
                model: call.model,
                inputs: &inputs,
                outputs: call.outputs,
                deadline: Instant::now() + CALL_TIMEOUT,
                turn: CallTurn {
                    owner: Some(self.owner),
                    delay: Some(VIDEO_CALL_DELAY),
                },
            }))
            .map_err(fault)
    }
}

/// Makes a [`GpuPixels`] per request.
pub struct GpuPixelsFactory<M: ModelCalls>(pub Arc<Card<M>>);

impl<M: ModelCalls + 'static> PixelsFactory for GpuPixelsFactory<M> {
    type Pixels = GpuPixels<M>;

    fn open(&self, rotation_deg: i32) -> Result<Self::Pixels, AnalyseError> {
        GpuPixels::open(&self.0, rotation_deg)
    }
}

#[cfg(test)]
mod tests;
