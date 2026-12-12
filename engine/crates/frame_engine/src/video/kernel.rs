//! The conversion kernels and how they are launched: a decoded NV12 or P016 frame to the shown
//! RGB frame, with the crop and the turn done on the way. The kernels are `gpu_nn`'s `vprep` area
//! (plan 06 K4a), on a kernel runtime of the card's own, as the tracker's are.
//!
//! The arithmetic (the coefficients, the source pixel of each output pixel) is
//! [`super::convert`]'s, which holds the host reference the device leg is judged against.
//!
//! The launch is queued on the video's own prep stream through its cudarc view
//! ([`Stream::cuda_stream`]: the same driver stream), so the wait on the decoder's event, the
//! frees of pool memory and the stream's synchronize order the conversion exactly as they ordered
//! the kernel this replaced; no event or host wait is added.
//!
//! The detector inputs of a frame are written by [`VideoKernels::write_inputs`]: every canvas of
//! every call of the frame in one `vprep_letterbox_u8` launch (eight canvases at most to a launch),
//! where the photo path's fill and two resample passes per input took four to twelve.

use gpu_frame::{DeviceBuf, DeviceRange, FramePool, Stream};
use gpu_nn::kernels::track::SpanMut;
use gpu_nn::kernels::vprep::{CanvasPlan, Frame, MAX_CANVASES, Vprep};
use gpu_nn::kernels::{NnRuntime, Options, open_runtime};
use gpu_nn::reference::vprep::{Coefficients, Cut, Format, Layout};
use gpu_video::session::{DecodedFrame, PixelFormat};
use std::sync::Arc;

use super::analyser::DeviceCall;
use super::canvases::canvas_plans;
use super::convert::{Conversion, quarter_turns};
use super::sampling::Geometry;
use crate::fault::GpuFault;
use crate::kernels::{FrameRef, PrepKernels, WeightCache};

/// A call of a frame and the slice of the card's memory its input is written into.
pub struct InputWrite<'a> {
    /// The call: its input's shape, fill and resamples.
    pub call: &'a DeviceCall<'a>,
    /// The memory of the call's input, at least `call.input.bytes()` long.
    pub input: &'a dyn DeviceRange,
}

/// The converters of the two sample formats.
pub struct VideoKernels {
    vprep: Vprep,
    /// Keeps the runtime (and so the loaded module's context handle) alive with the kernels.
    _runtime: NnRuntime,
}

fn failed(e: impl std::fmt::Display) -> GpuFault {
    GpuFault::Failed(e.to_string())
}

impl VideoKernels {
    /// The kernels of card `ordinal`, on a runtime opened for them.
    ///
    /// # Errors
    ///
    /// The runtime cannot be opened, or the build has no `vprep` kernels for the card.
    pub fn load(ordinal: usize) -> Result<Self, GpuFault> {
        let runtime = open_runtime(ordinal, Options::default()).map_err(failed)?;
        let vprep = Vprep::load(&runtime).map_err(failed)?;
        Ok(Self {
            vprep,
            _runtime: runtime,
        })
    }

    /// Queues the conversion of `frame` on `stream`, writing the shown frame (`geometry.shown`,
    /// interleaved RGB) into `dst`, a buffer of at least `shown.width x shown.height x 3` bytes.
    ///
    /// The planes are read by the kernel on `stream`: the caller records an event on the stream
    /// after this call and the decoder unmaps its surface once the event is over.
    ///
    /// # Errors
    ///
    /// `dst` is too small, a size does not fit the kernel's 32-bit arguments, the cut leaves the
    /// coded picture, or the launch fails.
    pub fn convert(
        &self,
        stream: &Arc<Stream>,
        frame: &DecodedFrame,
        geometry: &Geometry,
        rotation_deg: i32,
        dst: &dyn DeviceRange,
    ) -> Result<(), GpuFault> {
        let need = geometry.shown.width as usize * geometry.shown.height as usize * 3;
        let out = dst.checked_addr(0, need)?;
        let layout = Layout {
            format: match frame.format {
                PixelFormat::Nv12 => Format::Nv12,
                PixelFormat::P016 => Format::P016,
            },
            pitch: frame.pitch,
            coded_width: frame.coded_width,
            coded_height: frame.coded_height,
        };
        let cut = Cut {
            left: geometry.left,
            top: geometry.top,
            width: geometry.width,
            height: geometry.height,
        };
        let c = Conversion::of(frame.colour);
        let coefficients = Coefficients {
            y_off: c.y_off,
            y_mul: c.y_mul,
            c_mul: c.c_mul,
            rv: c.rv,
            gu: c.gu,
            gv: c.gv,
            bu: c.bu,
        };
        let planes = Frame {
            planes: frame.luma_ptr,
            layout,
        };
        // SAFETY: `luma_ptr` addresses the decoder's luma rows followed by its chroma rows
        // (`layout.bytes()` bytes at `pitch`), mapped until the decoder unmaps it, which it does
        // after the event the caller records on `stream` behind this launch. `out` is `need` bytes
        // of the ring slot `dst`, checked above, which only this stream writes until the
        // caller's fence.
        unsafe {
            self.vprep.convert(
                stream.cuda_stream(),
                &planes,
                (&cut, quarter_turns(rotation_deg)),
                &coefficients,
                SpanMut::from_device(out, need),
            )
        }
        .map_err(failed)
    }

    /// Queues, on `stream`, the write of every call's input from `frame`: the canvases of all the
    /// calls in one launch (more than eight, several), each input written whole (the window the
    /// resample fills, the fill byte everywhere else). The weight sets come from `weights`, the
    /// video's cache, uploaded on `stream` when missing.
    ///
    /// # Errors
    ///
    /// A call's input is not whole canvases of its resamples ([`canvas_plans`]), an input slice is
    /// shorter than its shape, a weight set cannot be made, or an allocation or launch fails.
    pub fn write_inputs(
        &self,
        prep: &PrepKernels,
        weights: &mut WeightCache<DeviceBuf>,
        pool: &FramePool,
        stream: &Arc<Stream>,
        frame: &dyn FrameRef,
        calls: &[InputWrite<'_>],
    ) -> Result<(), GpuFault> {
        let mut plans = Vec::new();
        // the sets are read by the launch below; dropping them frees them on the stream they
        // were uploaded on, after that launch
        let mut sets = Vec::with_capacity(calls.len());
        for write in calls {
            let of_call = write
                .call
                .resamples
                .iter()
                .map(|r| prep.weights(weights, pool, stream, r))
                .collect::<Result<Vec<_>, _>>()?;
            let at = write.input.checked_addr(0, write.call.input.bytes())?;
            plans.extend(canvas_plans(write.call, at, &of_call)?);
            sets.push(of_call);
        }
        let (width, height) = (frame.width(), frame.height());
        let pixels = width as usize * height as usize * 3;
        let address = frame.checked_addr(0, pixels)?;
        self.letterbox(stream, (address, width, height), &plans)
    }

    /// The launches of `plans` from the frame at `frame` (address, width, height): at most
    /// [`MAX_CANVASES`] canvases to a launch.
    fn letterbox(
        &self,
        stream: &Arc<Stream>,
        frame: (u64, u32, u32),
        plans: &[CanvasPlan],
    ) -> Result<(), GpuFault> {
        for chunk in plans.chunks(MAX_CANVASES) {
            let words: Vec<u64> = chunk.iter().flat_map(CanvasPlan::words).collect();
            // The descriptors of a launch are a block of their own: allocated, copied (a pageable
            // host copy is staged by the driver before the call returns, so `words` is free to go)
            // and freed in order on the stream, so no later frame refills a block an earlier
            // launch still reads and the host waits for nothing (CUDA Programming Guide 13,
            // "Stream-Ordered Memory Allocator"; Driver API, "API synchronization behavior").
            let descriptors = stream.cuda_stream().clone_htod(&words).map_err(failed)?;
            // SAFETY: `frame` is the address of `width x height` RGB bytes (checked by the caller
            // against the frame's range) and every canvas of `chunk` names `3 * width * height`
            // writable bytes of an input slice checked against its call's shape, no two canvases
            // overlapping; each weight set is the packed blob of its window, alive until the
            // stream passes this launch (the caller holds the sets, whose frees are ordered on
            // this stream); the descriptors outlive the launch in stream order.
            unsafe {
                self.vprep
                    .letterbox(stream.cuda_stream(), frame, chunk, &descriptors.as_view())
            }
            .map_err(failed)?;
        }
        Ok(())
    }
}
