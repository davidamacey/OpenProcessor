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

use gpu_frame::{DeviceRange, Stream};
use gpu_nn::kernels::track::SpanMut;
use gpu_nn::kernels::vprep::{Frame, Vprep};
use gpu_nn::kernels::{NnRuntime, Options, open_runtime};
use gpu_nn::reference::vprep::{Coefficients, Cut, Format, Layout};
use gpu_video::session::{DecodedFrame, PixelFormat};
use std::sync::Arc;

use super::convert::{Conversion, quarter_turns};
use super::sampling::Geometry;
use crate::fault::GpuFault;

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
    /// The planes are read by the kernel on `stream`: the caller waits for the stream before the
    /// decoder reuses the surface.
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
        // (`layout.bytes()` bytes at `pitch`), mapped until the sink call that handed `frame`
        // over returns; the caller waits for `stream` before then. `out` is `need` bytes of the
        // ring slot `dst`, checked above, which only this stream writes until the caller's fence.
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
}
