//! The device backend of the visual tracker (feature `device`): the `track` kernels
//! (`gpu_nn::kernels::track`) over the shown RGB frame the card side keeps, with a correlation filter
//! per target held in device memory.
//!
//! It runs the same arithmetic as the host emulation ([`CpuBackend`](super::CpuBackend)), kernel for
//! kernel: the windowed feature channels of each target's search region, a 2-D transform, the
//! response of the target's filter (or, to learn, the filter's update and the channel weights'),
//! the inverse transform and the peak. The state of `max_targets` filters lives in four buffers,
//! one slot per target, handed out and taken back as targets begin and end.
//!
//! The frame is the card side's pool buffer, not this backend's: it is lent for the length of one
//! call as a view of the same device memory ([`FrameView`]). Every kernel and copy of a call runs on
//! one stream of this backend, in order (CUDA Programming Guide, "Streams"), so the buffers reach
//! the kernels as plain addresses ([`Span`]): no slice wraps the frame or the pool, which would
//! create events for each call and wait on and record them at each launch. A call makes one
//! upload, from a pinned block, and a localize one read, into a pinned block.
//!
//! A localize waits for its stream before it returns: the host needs the responses. A learn does
//! not: it returns with its upload and kernels queued, and the card side must not overwrite the
//! frame before they have read it, so the caller records an event on [`GpuBackend::stream`] after
//! its last read of the frame and the frame's next writer waits for that event on the card (the
//! video ring's `Release::After`). The pinned upload block is written again only after the event
//! of the copy that read it (`staging`); the download block is written by a read and read by the
//! host after the same wait, so it needs no event. A failed call, and the drop, wait for the
//! stream.

use std::collections::BTreeMap;
use std::fmt::Display;
use std::sync::Arc;

use super::backend::{DcfError, Raw, Request, Update, VisualBackend};
use super::params::{DcfParams, REGULARISATION};
use cudakit::cudarc::driver::{
    CudaEvent, CudaSlice, CudaStream, DevicePtr, DeviceRepr, PinnedHostSlice, ValidAsZeroBits,
    result, sys,
};
use gpu_nn::kernels::track::{Batch, FrameSpan, Span, SpanMut, StateSpans, StateSpansMut, Track};
use gpu_nn::kernels::{NnRuntime, new_stream};
use gpu_nn::reference::track::{FeatureShape, constants};
use staging::{BlockGuard, CopyMark};

mod staging;

/// Why the device backend failed.
#[derive(Debug, thiserror::Error)]
#[error("the visual tracker: {0}")]
pub struct DeviceError(String);

fn fault(e: impl Display) -> DeviceError {
    DeviceError(e.to_string())
}

/// A buffer of the card does not hold the batch.
fn too_small() -> DeviceError {
    fault("a buffer of the backend is smaller than the batch")
}

/// The shown RGB frame as the backend reads it: its device address and size. The frame is
/// interleaved RGB, `3 * width` bytes a row.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FrameView {
    ptr: u64,
    width: usize,
    height: usize,
}

impl FrameView {
    /// A view of the RGB frame at device address `ptr`.
    ///
    /// # Safety
    ///
    /// `ptr` addresses `3 * width * height` bytes of device memory in this process's context, and
    /// they stay allocated and are not written until the work of every call of the backend that
    /// takes this view has completed on the card: a localize has completed when it returns, a learn
    /// when an event recorded on [`GpuBackend::stream`] after it has.
    #[must_use]
    pub unsafe fn from_device(ptr: u64, width: usize, height: usize) -> Self {
        Self { ptr, width, height }
    }

    fn bytes(&self) -> usize {
        3 * self.width * self.height
    }

    /// The frame as the kernels read it.
    fn span(&self) -> FrameSpan<'_> {
        // SAFETY: `from_device` promises `bytes()` live bytes at `ptr`, not written while a call
        // that takes this view runs, and the span lives no longer than the borrow of the view.
        let data = unsafe { Span::from_device(self.ptr, self.bytes()) };
        FrameSpan {
            data,
            width: self.width,
            height: self.height,
            pitch: 3 * self.width,
        }
    }
}

/// What every backend of a card shares: the runtime and the loaded kernels.
pub struct DcfKernels {
    runtime: Arc<NnRuntime>,
    track: Track,
}

impl DcfKernels {
    /// The `track` kernels on `runtime`'s card.
    ///
    /// # Errors
    ///
    /// The `track` area is not built for the card.
    pub fn load(runtime: Arc<NnRuntime>) -> Result<Self, DeviceError> {
        let track = Track::load(&runtime).map_err(fault)?;
        Ok(Self { runtime, track })
    }
}

/// A buffer of the card that the backend owns for its lifetime, handed to the kernels by address.
/// The address is read once, here, so a launch asks the driver for nothing about it.
struct DevBuf<T> {
    slice: CudaSlice<T>,
    ptr: u64,
}

impl<T> DevBuf<T> {
    fn of(slice: CudaSlice<T>, stream: &Arc<CudaStream>) -> Self {
        let ptr = {
            let (ptr, _record) = slice.device_ptr(stream);
            ptr
        };
        Self { slice, ptr }
    }

    fn zeroed(stream: &Arc<CudaStream>, len: usize) -> Result<Self, DeviceError>
    where
        T: DeviceRepr + ValidAsZeroBits,
    {
        let slice = stream.alloc_zeros::<T>(len).map_err(fault)?;
        Ok(Self::of(slice, stream))
    }

    fn uploaded(stream: &Arc<CudaStream>, host: &[T]) -> Result<Self, DeviceError>
    where
        T: DeviceRepr,
    {
        let slice = stream.clone_htod(host).map_err(fault)?;
        Ok(Self::of(slice, stream))
    }

    fn span(&self) -> Span<'_, T> {
        // SAFETY: `slice` owns `len` elements at `ptr` for as long as `self` lives, and every
        // launch that names the span is on the backend's one stream.
        unsafe { Span::from_device(self.ptr, self.slice.len()) }
    }

    fn span_mut(&mut self) -> SpanMut<'_, T> {
        // SAFETY: as `span`, and the exclusive borrow of `self` keeps any other span of the buffer
        // out of the same launch.
        unsafe { SpanMut::from_device(self.ptr, self.slice.len()) }
    }
}

/// The tables on the card.
struct Tables {
    consts: DevBuf<f32>,
    window: DevBuf<f32>,
    twiddles: DevBuf<f32>,
    desired: DevBuf<f32>,
}

/// The filter state, every slot.
struct State {
    a: DevBuf<f32>,
    b: DevBuf<f32>,
    lambda: DevBuf<f32>,
    weights: DevBuf<f32>,
}

/// Words an upload carries per target: a box (4 floats), a slot (1) and two rates.
const UPLOAD_WORDS: usize = 7;

/// Floats of a target's peak: its displacement, its value and one unused.
const PEAK_WORDS: usize = 4;

/// Floats a localize brings back per target (`Track::peak_maps_at`): the peak, then the `n * n`
/// real samples of the response map.
const fn found_words(n: usize) -> usize {
    PEAK_WORDS + n * n
}

/// The per-call buffers, allocated once for `max_targets` targets and reused by every call, so a
/// call allocates and frees nothing on the card. Each call writes the front of a buffer and the
/// kernels read exactly that front.
struct Pool {
    /// The words of one upload, `[box: 4 f32 x targets][slot: u32 x targets][rate: 2 f32 x
    /// targets]`; the rates only when learning.
    upload: DevBuf<u32>,
    spectra: DevBuf<f32>,
    /// The complex responses, `[target][n * n]`: they stay on the card.
    resp: DevBuf<f32>,
    /// What one read brings back, `[target][4 + n * n]`: the peak, then the response's real half,
    /// the only half the tracker uses.
    out: DevBuf<f32>,
}

/// The pinned blocks the upload comes from and the read goes to.
struct Staging {
    upload: PinnedHostSlice<u32>,
    /// The rule that keeps `upload` from being written while a copy still reads it.
    upload_guard: BlockGuard<CopyEvent>,
    download: PinnedHostSlice<f32>,
}

/// The marker of the upload copy: one event, made with the backend and recorded again after each
/// copy, so a call creates no event. It blocks the waiting thread instead of spinning
/// (`CU_EVENT_BLOCKING_SYNC`, the flag cudarc gives the event of its own pinned slices; CUDA Driver
/// API, `cuEventCreate`), so a host that finds the copy still queued, a busy card, sleeps until it
/// has run; when the copy has finished long before, as it normally has, the wait returns at once.
struct CopyEvent {
    event: CudaEvent,
    stream: Arc<CudaStream>,
}

impl CopyMark for CopyEvent {
    fn mark(&self) -> Result<(), DeviceError> {
        self.event.record(&self.stream).map_err(fault)
    }

    fn wait_done(&self) -> Result<(), DeviceError> {
        // `cuEventSynchronize` waits for the most recent record of this event only, never for
        // the stream (CUDA Programming Guide 13.x, "Events")
        self.event.synchronize().map_err(fault)
    }
}

/// The filters of one video on the card.
pub struct GpuBackend {
    shared: Arc<DcfKernels>,
    params: DcfParams,
    stream: Arc<CudaStream>,
    tables: Tables,
    state: State,
    pool: Pool,
    staging: Staging,
    slot_of: BTreeMap<u64, usize>,
    free: Vec<usize>,
}

impl GpuBackend {
    /// A backend with `params.max_targets` slots, on a stream of its own.
    ///
    /// # Errors
    ///
    /// The card refuses the state or the tables.
    pub fn new(shared: &Arc<DcfKernels>, params: DcfParams) -> Result<Self, DeviceError> {
        let context = shared.runtime.gpu().context();
        let stream = new_stream(context).map_err(fault)?;
        let row = params.channels() * params.n * params.n;
        let (targets, n) = (params.max_targets, params.n);
        let tables = Tables {
            consts: DevBuf::uploaded(&stream, &constants())?,
            window: DevBuf::uploaded(&stream, &params.window)?,
            twiddles: DevBuf::uploaded(&stream, &params.twiddles)?,
            desired: DevBuf::uploaded(&stream, &params.desired)?,
        };
        let state = State {
            a: DevBuf::zeroed(&stream, 2 * targets * row)?,
            b: DevBuf::zeroed(&stream, targets * row)?,
            lambda: DevBuf::zeroed(&stream, targets * params.channels())?,
            weights: DevBuf::zeroed(&stream, targets * params.channels())?,
        };
        let pool = Pool {
            upload: DevBuf::zeroed(&stream, UPLOAD_WORDS * targets)?,
            spectra: DevBuf::zeroed(&stream, 2 * targets * row)?,
            resp: DevBuf::zeroed(&stream, 2 * targets * n * n)?,
            out: DevBuf::zeroed(&stream, targets * found_words(n))?,
        };
        let upload_guard = BlockGuard::new(CopyEvent {
            event: context
                .new_event(Some(sys::CUevent_flags::CU_EVENT_BLOCKING_SYNC))
                .map_err(fault)?,
            stream: Arc::clone(&stream),
        });
        // SAFETY: both blocks are zeroed before they are used; the write-combined upload block is
        // only written by the host, after the copy that read it last has completed
        // (`upload_guard`), and the download block only read after its copy has landed.
        let staging = unsafe {
            Staging {
                upload: pinned(context.alloc_pinned::<u32>(UPLOAD_WORDS * targets))?,
                upload_guard,
                download: pinned(
                    context.alloc_pinned_with_flags::<f32>(targets * found_words(n), 0),
                )?,
            }
        };
        Ok(Self {
            shared: Arc::clone(shared),
            free: (0..params.max_targets).rev().collect(),
            params,
            stream,
            tables,
            state,
            pool,
            staging,
            slot_of: BTreeMap::new(),
        })
    }

    /// Targets that hold a filter.
    #[must_use]
    pub fn held(&self) -> usize {
        self.slot_of.len()
    }

    fn batch(&self, targets: usize) -> Batch {
        Batch {
            targets,
            channels: self.params.channels(),
            n: self.params.n,
        }
    }

    /// Room for a batch of `targets` in the pool.
    fn check_batch(&self, targets: usize) -> Result<(), DeviceError> {
        if targets > self.params.max_targets {
            return Err(fault(DcfError::Capacity {
                capacity: self.params.max_targets,
            }));
        }
        Ok(())
    }

    /// One upload of the batch: its boxes, then its slots, then (to learn) its rates, written to
    /// the pinned block and copied to the card in one transfer.
    fn upload(
        &mut self,
        regions: &[[f32; 4]],
        slots: &[u32],
        rates: Option<&[f32]>,
    ) -> Result<(), DeviceError> {
        let targets = regions.len();
        let words = 4 * targets + targets + rates.map_or(0, <[f32]>::len);
        // the copy of the previous call may still be reading the block
        self.staging.upload_guard.before_write()?;
        let host = self.staging.upload.as_mut_slice().map_err(fault)?;
        let host = host.get_mut(..words).ok_or_else(too_small)?;
        let (boxes, rest) = host.split_at_mut(4 * targets);
        let (slot_words, rate_words) = rest.split_at_mut(targets);
        for (word, v) in boxes.iter_mut().zip(regions.iter().flatten()) {
            *word = v.to_bits();
        }
        slot_words.copy_from_slice(slots);
        for (word, v) in rate_words.iter_mut().zip(rates.unwrap_or_default()) {
            *word = v.to_bits();
        }
        self.stream.context().bind_to_thread().map_err(fault)?;
        // SAFETY: `host` is the front of the pinned upload block, `words` long, and the card side
        // of the copy is the same number of words at the front of the upload buffer; the block is
        // not written again before the event recorded below has completed (`before_write`).
        unsafe { result::memcpy_htod_async(self.pool.upload.ptr, host, self.stream.cu_stream()) }
            .map_err(fault)?;
        self.staging.upload_guard.after_copy()
    }

    /// The windowed, transformed features of the uploaded boxes, left in the pool's spectra buffer
    /// (`[target][channel][n * n]` complex).
    fn spectra(&mut self, frame: &FrameView, targets: usize) -> Result<(), DeviceError> {
        let p = &self.params;
        let boxes = self
            .pool
            .upload
            .span()
            .sub(0, 4 * targets)
            .ok_or_else(too_small)?
            .cast::<f32>();
        let len = 2 * targets * p.channels() * p.n * p.n;
        let (mut x, _) = self
            .pool
            .spectra
            .span_mut()
            .split_at(len)
            .ok_or_else(too_small)?;
        let track = &self.shared.track;
        track
            .features_at(
                &self.stream,
                frame.span(),
                (
                    boxes,
                    (self.tables.consts.span(), self.tables.window.span()),
                ),
                &FeatureShape {
                    targets,
                    n: p.n,
                    use_cn: p.use_cn,
                    use_hog: p.use_hog,
                },
                x.reborrow(),
            )
            .map_err(fault)?;
        track
            .fft2_at(
                &self.stream,
                x,
                self.tables.twiddles.span(),
                (targets * p.channels(), p.n),
                false,
            )
            .map_err(fault)
    }

    /// The stream every kernel and copy of this backend runs on. The caller records an event on it
    /// after a step to learn when the backend's last read of the step's frame has completed: a
    /// learn returns before that.
    #[must_use]
    pub fn stream(&self) -> &Arc<CudaStream> {
        &self.stream
    }

    /// Waits for the stream, so the frame is read for the last time and the pinned blocks are free.
    fn finish(&self) -> Result<(), DeviceError> {
        self.stream.synchronize().map_err(fault)
    }

    /// Runs one call; when it fails with work queued, the stream is drained before the error is
    /// returned, so a copy in flight never reads a pinned block the next call writes.
    fn run<R>(
        &mut self,
        call: impl FnOnce(&mut Self) -> Result<R, DeviceError>,
    ) -> Result<R, DeviceError> {
        let result = call(self);
        if result.is_err() {
            self.finish().ok();
        }
        result
    }

    /// The peaks and response maps of the batch, [`found_words`] floats per target.
    fn localize_live(
        &mut self,
        frame: &FrameView,
        regions: &[[f32; 4]],
        slots: &[u32],
    ) -> Result<Vec<f32>, DeviceError> {
        let targets = regions.len();
        let n = self.params.n;
        self.check_batch(targets)?;
        self.upload(regions, slots, None)?;
        self.spectra(frame, targets)?;
        let batch = self.batch(targets);
        let x = self
            .pool
            .spectra
            .span()
            .sub(0, 2 * targets * batch.channels * n * n)
            .ok_or_else(too_small)?;
        let slots = self
            .pool
            .upload
            .span()
            .sub(4 * targets, targets)
            .ok_or_else(too_small)?;
        let (mut resp, _) = self
            .pool
            .resp
            .span_mut()
            .split_at(2 * targets * n * n)
            .ok_or_else(too_small)?;
        let words = targets * found_words(n);
        let (found, _) = self
            .pool
            .out
            .span_mut()
            .split_at(words)
            .ok_or_else(too_small)?;
        let state = StateSpans {
            a: self.state.a.span(),
            b: self.state.b.span(),
            lambda: self.state.lambda.span(),
        };
        let track = &self.shared.track;
        track
            .respond_at(
                &self.stream,
                batch,
                (x, slots),
                (state, self.state.weights.span()),
                resp.reborrow(),
            )
            .map_err(fault)?;
        track
            .fft2_at(
                &self.stream,
                resp.reborrow(),
                self.tables.twiddles.span(),
                (targets, n),
                true,
            )
            .map_err(fault)?;
        track
            .peak_maps_at(&self.stream, (targets, n), resp.as_span(), found)
            .map_err(fault)?;
        self.read(words)
    }

    fn learn_batch(
        &mut self,
        frame: &FrameView,
        regions: &[[f32; 4]],
        slots: &[u32],
        rates: &[f32],
    ) -> Result<(), DeviceError> {
        let targets = regions.len();
        self.check_batch(targets)?;
        self.upload(regions, slots, Some(rates))?;
        self.spectra(frame, targets)?;
        let shape = self.batch(targets);
        let x = self
            .pool
            .spectra
            .span()
            .sub(0, 2 * targets * shape.channels * shape.n * shape.n)
            .ok_or_else(too_small)?;
        let upload = self.pool.upload.span();
        let d_slots = upload.sub(4 * targets, targets).ok_or_else(too_small)?;
        let d_rates = upload
            .sub(5 * targets, 2 * targets)
            .ok_or_else(too_small)?
            .cast::<f32>();
        let track = &self.shared.track;
        track
            .train_at(
                &self.stream,
                shape,
                (x, self.tables.desired.span()),
                (d_slots, d_rates),
                StateSpansMut {
                    a: self.state.a.span_mut(),
                    b: self.state.b.span_mut(),
                    lambda: self.state.lambda.span_mut(),
                },
                REGULARISATION,
            )
            .map_err(fault)?;
        let state = StateSpans {
            a: self.state.a.span(),
            b: self.state.b.span(),
            lambda: self.state.lambda.span(),
        };
        track
            .weights_at(
                &self.stream,
                shape,
                (x, state),
                (d_slots, d_rates),
                self.state.weights.span_mut(),
            )
            .map_err(fault)?;
        // no wait: the frame is the card side's buffer, which its next conversion overwrites on its
        // own stream, so the caller fences this call's reads with an event on `stream`; the pinned
        // upload block is guarded by the event of its copy
        Ok(())
    }

    /// One read of the front of the output buffer, into the pinned block; waits for the stream.
    fn read(&mut self, words: usize) -> Result<Vec<f32>, DeviceError> {
        let host = self.staging.download.as_mut_slice().map_err(fault)?;
        let host = host.get_mut(..words).ok_or_else(too_small)?;
        self.stream.context().bind_to_thread().map_err(fault)?;
        // SAFETY: `host` is the front of the pinned download block, `words` long, and the card
        // side is the same number of floats at the front of the output buffer; the copy has landed
        // when the wait below returns, and the block is read only after it.
        unsafe { result::memcpy_dtoh_async(host, self.pool.out.ptr, self.stream.cu_stream()) }
            .map_err(fault)?;
        self.finish()?;
        let landed = self.staging.download.as_slice().map_err(fault)?;
        Ok(landed.get(..words).ok_or_else(too_small)?.to_vec())
    }
}

/// A pinned block, zeroed.
fn pinned<T: ValidAsZeroBits + DeviceRepr + Default + Clone>(
    block: Result<PinnedHostSlice<T>, cudakit::cudarc::driver::DriverError>,
) -> Result<PinnedHostSlice<T>, DeviceError> {
    let mut block = block.map_err(fault)?;
    block.as_mut_slice().map_err(fault)?.fill(T::default());
    Ok(block)
}

impl Drop for GpuBackend {
    fn drop(&mut self) {
        // nothing of the card may still be reading the pinned blocks when they are freed
        self.finish().ok();
    }
}

/// Whether a region `[left, top, width, height]` has area inside the frame.
fn reaches(frame: &FrameView, r: &[f32; 4]) -> bool {
    r.iter().all(|v| v.is_finite())
        && r[2] > 0.0
        && r[3] > 0.0
        && r[0] < frame.width as f32
        && r[0] + r[2] > 0.0
        && r[1] < frame.height as f32
        && r[1] + r[3] > 0.0
}

impl VisualBackend for GpuBackend {
    type Frame = FrameView;
    type Error = DeviceError;

    fn params(&self) -> &DcfParams {
        &self.params
    }

    fn localize(
        &mut self,
        frame: &FrameView,
        requests: &[Request],
    ) -> Result<Vec<Option<Raw>>, DeviceError> {
        let live: Vec<(usize, usize)> = requests
            .iter()
            .enumerate()
            .filter(|(_, r)| reaches(frame, &r.region))
            .filter_map(|(i, r)| self.slot_of.get(&r.id).map(|&slot| (i, slot)))
            .collect();
        let mut out = vec![None; requests.len()];
        if live.is_empty() {
            return Ok(out);
        }
        let regions: Vec<[f32; 4]> = live.iter().map(|&(i, _)| requests[i].region).collect();
        let slots: Vec<u32> = live.iter().map(|&(_, s)| slot_word(s)).collect();
        let words = found_words(self.params.n);
        let read = self.run(|backend| backend.localize_live(frame, &regions, &slots))?;
        for (row, &(i, _)) in read.chunks_exact(words).zip(&live) {
            let (peak, map) = row.split_at(PEAK_WORDS);
            out[i] = Some(Raw {
                displacement: (peak[0], peak[1]),
                peak: peak[2],
                map: map.to_vec(),
            });
        }
        Ok(out)
    }

    fn learn(&mut self, frame: &FrameView, updates: &[Update]) -> Result<(), DeviceError> {
        let mut batch = Vec::new();
        for u in updates.iter().filter(|u| reaches(frame, &u.region)) {
            let (slot, fresh) = if let Some(&slot) = self.slot_of.get(&u.id) {
                (slot, false)
            } else {
                let slot = self.free.pop().ok_or_else(|| {
                    fault(DcfError::Capacity {
                        capacity: self.params.max_targets,
                    })
                })?;
                self.slot_of.insert(u.id, slot);
                (slot, true)
            };
            batch.push((slot, fresh, u.region));
        }
        if batch.is_empty() {
            return Ok(());
        }
        let regions: Vec<[f32; 4]> = batch.iter().map(|b| b.2).collect();
        let slots: Vec<u32> = batch.iter().map(|b| slot_word(b.0)).collect();
        let rates: Vec<f32> = batch
            .iter()
            .flat_map(|&(_, fresh, _)| {
                if fresh {
                    [1.0, 1.0]
                } else {
                    [self.params.filter_lr, self.params.channel_weights_lr]
                }
            })
            .collect();
        self.run(|backend| backend.learn_batch(frame, &regions, &slots, &rates))
    }

    fn forget(&mut self, ids: &[u64]) {
        for id in ids {
            if let Some(slot) = self.slot_of.remove(id) {
                self.free.push(slot);
            }
        }
    }
}

/// A slot index as the kernels' `u32` (a slot count is `maxTargetsPerStream`, far under `u32::MAX`).
fn slot_word(slot: usize) -> u32 {
    u32::try_from(slot).unwrap_or(u32::MAX)
}
