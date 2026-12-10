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
//! call as a view of the same device memory ([`FrameView`]). Every kernel of a call runs on a stream
//! of this backend, which the call waits for before it returns, so the card side may overwrite its
//! buffer as soon as a call has returned.

use std::collections::BTreeMap;
use std::fmt::Display;
use std::sync::Arc;

use super::backend::{DcfError, Raw, Request, Update, VisualBackend};
use super::params::{DcfParams, REGULARISATION};
use cudakit::cudarc::driver::{CudaSlice, CudaStream, CudaView};
use gpu_nn::kernels::NnRuntime;
use gpu_nn::kernels::track::{Batch, DeviceFrame, StateMut, StateRef, Track};
use gpu_nn::reference::track::{FeatureShape, constants};

/// Why the device backend failed.
#[derive(Debug, thiserror::Error)]
#[error("the visual tracker: {0}")]
pub struct DeviceError(String);

fn fault(e: impl Display) -> DeviceError {
    DeviceError(e.to_string())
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
    /// they stay allocated and are not written while any call of the backend that takes this view
    /// runs.
    #[must_use]
    pub unsafe fn from_device(ptr: u64, width: usize, height: usize) -> Self {
        Self { ptr, width, height }
    }

    fn bytes(&self) -> usize {
        3 * self.width * self.height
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

/// The tables on the card.
struct Tables {
    consts: CudaSlice<f32>,
    window: CudaSlice<f32>,
    twiddles: CudaSlice<f32>,
    desired: CudaSlice<f32>,
}

/// The filter state, every slot.
struct State {
    a: CudaSlice<f32>,
    b: CudaSlice<f32>,
    lambda: CudaSlice<f32>,
    weights: CudaSlice<f32>,
}

/// The per-call buffers, allocated once for `max_targets` targets and reused by every call, so a
/// call allocates and frees nothing on the card (with cudarc's event tracking, which is on, every
/// allocation creates two events and every free destroys them). Each call writes the front of a
/// buffer and the kernels read exactly that front, as a view of the batch's size.
struct Pool {
    boxes: CudaSlice<f32>,
    slots: CudaSlice<u32>,
    rates: CudaSlice<f32>,
    spectra: CudaSlice<f32>,
    response: CudaSlice<f32>,
    peak: CudaSlice<f32>,
}

/// The filters of one video on the card.
pub struct GpuBackend {
    shared: Arc<DcfKernels>,
    params: DcfParams,
    stream: Arc<CudaStream>,
    tables: Tables,
    state: State,
    pool: Pool,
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
        let stream = shared.runtime.gpu().context().new_stream().map_err(fault)?;
        let row = params.channels() * params.n * params.n;
        let tables = Tables {
            consts: stream.clone_htod(&constants()).map_err(fault)?,
            window: stream.clone_htod(&params.window).map_err(fault)?,
            twiddles: stream.clone_htod(&params.twiddles).map_err(fault)?,
            desired: stream.clone_htod(&params.desired).map_err(fault)?,
        };
        let state = State {
            a: stream
                .alloc_zeros::<f32>(2 * params.max_targets * row)
                .map_err(fault)?,
            b: stream
                .alloc_zeros::<f32>(params.max_targets * row)
                .map_err(fault)?,
            lambda: stream
                .alloc_zeros::<f32>(params.max_targets * params.channels())
                .map_err(fault)?,
            weights: stream
                .alloc_zeros::<f32>(params.max_targets * params.channels())
                .map_err(fault)?,
        };
        let (targets, n) = (params.max_targets, params.n);
        let pool = Pool {
            boxes: stream.alloc_zeros::<f32>(4 * targets).map_err(fault)?,
            slots: stream.alloc_zeros::<u32>(targets).map_err(fault)?,
            rates: stream.alloc_zeros::<f32>(2 * targets).map_err(fault)?,
            spectra: stream
                .alloc_zeros::<f32>(2 * targets * row)
                .map_err(fault)?,
            response: stream
                .alloc_zeros::<f32>(2 * targets * n * n)
                .map_err(fault)?,
            peak: stream.alloc_zeros::<f32>(4 * targets).map_err(fault)?,
        };
        Ok(Self {
            shared: Arc::clone(shared),
            free: (0..params.max_targets).rev().collect(),
            params,
            stream,
            tables,
            state,
            pool,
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

    /// The windowed, transformed features of `regions` on the frame, left in the pool's spectra
    /// buffer (`[target][channel][n * n]` complex).
    fn spectra(&mut self, frame: &FrameView, regions: &[[f32; 4]]) -> Result<(), DeviceError> {
        self.check_batch(regions.len())?;
        let p = &self.params;
        let boxes: Vec<f32> = regions.iter().flatten().copied().collect();
        self.stream
            .memcpy_htod(&boxes, &mut self.pool.boxes.slice_mut(..boxes.len()))
            .map_err(fault)?;
        let len = 2 * regions.len() * p.channels() * p.n * p.n;
        let lent = Lent::of(&self.stream, frame);
        let view = lent.view().ok_or_else(|| fault("the frame view is gone"))?;
        let mut x = self.pool.spectra.slice_mut(..len);
        self.shared
            .track
            .features(
                &self.stream,
                DeviceFrame {
                    data: &view,
                    width: frame.width,
                    height: frame.height,
                    pitch: 3 * frame.width,
                },
                (
                    &self.pool.boxes.slice(..boxes.len()),
                    (&self.tables.consts.as_view(), &self.tables.window.as_view()),
                ),
                &FeatureShape {
                    targets: regions.len(),
                    n: p.n,
                    use_cn: p.use_cn,
                    use_hog: p.use_hog,
                },
                &mut x,
            )
            .map_err(fault)?;
        self.shared
            .track
            .fft2(
                &self.stream,
                &mut x,
                &self.tables.twiddles.as_view(),
                (regions.len() * p.channels(), p.n),
                false,
            )
            .map_err(fault)
    }
}

/// The frame's memory lent to the kernels as a slice that is never freed here.
struct Lent(Option<CudaSlice<u8>>);

impl Lent {
    fn of(stream: &Arc<CudaStream>, frame: &FrameView) -> Self {
        // SAFETY: `FrameView::from_device` promises `frame.bytes()` live bytes at `frame.ptr`,
        // allocated and unwritten for the whole call; `Drop` gives the slice back with `leak`, so
        // the buffer is never freed here.
        let slice = unsafe { stream.upgrade_device_ptr::<u8>(frame.ptr, frame.bytes()) };
        Self(Some(slice))
    }

    /// The view of the lent memory; empty only after the drop, which nothing can observe.
    fn view(&self) -> Option<CudaView<'_, u8>> {
        self.0.as_ref().map(CudaSlice::as_view)
    }
}

impl Drop for Lent {
    fn drop(&mut self) {
        if let Some(slice) = self.0.take() {
            // the buffer is the card side's: only the slice's bookkeeping is released
            let _address = slice.leak();
        }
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
        let n = self.params.n;
        self.spectra(frame, &regions)?;
        let targets = live.len();
        self.stream
            .memcpy_htod(&slots, &mut self.pool.slots.slice_mut(..targets))
            .map_err(fault)?;
        let batch = self.batch(targets);
        {
            let x = self
                .pool
                .spectra
                .slice(..2 * targets * batch.channels * n * n);
            let mut resp = self.pool.response.slice_mut(..2 * targets * n * n);
            let (a, b, l, w) = (
                self.state.a.as_view(),
                self.state.b.as_view(),
                self.state.lambda.as_view(),
                self.state.weights.as_view(),
            );
            let track = &self.shared.track;
            track
                .respond(
                    &self.stream,
                    batch,
                    (&x, &self.pool.slots.slice(..targets)),
                    (
                        StateRef {
                            a: &a,
                            b: &b,
                            lambda: &l,
                        },
                        &w,
                    ),
                    &mut resp,
                )
                .map_err(fault)?;
            track
                .fft2(
                    &self.stream,
                    &mut resp,
                    &self.tables.twiddles.as_view(),
                    (targets, n),
                    true,
                )
                .map_err(fault)?;
            track
                .peak(
                    &self.stream,
                    (targets, n),
                    &resp.as_view(),
                    &mut self.pool.peak.slice_mut(..4 * targets),
                )
                .map_err(fault)?;
        }
        // the copies wait for the stream, so the frame is read for the last time before they return
        let found = self
            .stream
            .clone_dtoh(&self.pool.peak.slice(..4 * targets))
            .map_err(fault)?;
        let response = self
            .stream
            .clone_dtoh(&self.pool.response.slice(..2 * targets * n * n))
            .map_err(fault)?;
        for (k, &(i, _)) in live.iter().enumerate() {
            out[i] = Some(Raw {
                displacement: (found[4 * k], found[4 * k + 1]),
                peak: found[4 * k + 2],
                map: (0..n * n).map(|q| response[(k * n * n + q) * 2]).collect(),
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
        self.spectra(frame, &regions)?;
        let targets = batch.len();
        self.stream
            .memcpy_htod(&slots, &mut self.pool.slots.slice_mut(..targets))
            .map_err(fault)?;
        self.stream
            .memcpy_htod(&rates, &mut self.pool.rates.slice_mut(..2 * targets))
            .map_err(fault)?;
        let shape = self.batch(targets);
        let x = self
            .pool
            .spectra
            .slice(..2 * targets * shape.channels * shape.n * shape.n);
        let (d_slots, d_rates) = (
            self.pool.slots.slice(..targets),
            self.pool.rates.slice(..2 * targets),
        );
        let track = &self.shared.track;
        track
            .train(
                &self.stream,
                shape,
                (&x, &self.tables.desired.as_view()),
                (&d_slots, &d_rates),
                StateMut {
                    a: &mut self.state.a.as_view_mut(),
                    b: &mut self.state.b.as_view_mut(),
                    lambda: &mut self.state.lambda.as_view_mut(),
                },
                REGULARISATION,
            )
            .map_err(fault)?;
        let (a, b, l) = (
            self.state.a.as_view(),
            self.state.b.as_view(),
            self.state.lambda.as_view(),
        );
        track
            .weights(
                &self.stream,
                shape,
                (
                    &x,
                    StateRef {
                        a: &a,
                        b: &b,
                        lambda: &l,
                    },
                ),
                (&d_slots, &d_rates),
                &mut self.state.weights.as_view_mut(),
            )
            .map_err(fault)?;
        // the frame is the card side's buffer, which its next conversion overwrites on its own
        // stream: nothing here may still read it
        self.stream.synchronize().map_err(fault)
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
