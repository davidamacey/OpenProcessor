//! `video.cu`'s two kernels and how they are launched: a decoded NV12 or P016 frame to the shown RGB
//! frame, with the crop and the turn done on the way.
//!
//! The arithmetic (the coefficients, the source pixel of each output pixel) is
//! [`super::convert`]'s, which holds the host reference the device leg is judged against.

use gpu_frame::{Context, DeviceRange, Kernel, KernelArg, Kernels, Stream};
use gpu_video::session::{DecodedFrame, PixelFormat};
use std::sync::Arc;

use super::convert::{Conversion, Planes, quarter_turns};
use super::sampling::Geometry;
use crate::fault::GpuFault;
use crate::kernels::orient_launch;

/// The converters of the two sample formats.
pub struct VideoKernels {
    nv12: Kernel,
    p016: Kernel,
}

fn int(v: u32, what: &str) -> Result<i32, GpuFault> {
    i32::try_from(v).map_err(|_| GpuFault::Failed(format!("{what} {v} does not fit 31 bits")))
}

impl VideoKernels {
    /// The kernels of the card `ctx` is on.
    ///
    /// # Errors
    ///
    /// The build has no cubin for the card's architecture, the driver refuses one, or an entry
    /// point is missing.
    pub fn load(ctx: &Arc<Context>) -> Result<Self, GpuFault> {
        let loader = Kernels::new(ctx)?;
        let module = loader.load("video.cu", frame_engine_cubins::VIDEO)?;
        Ok(Self {
            nv12: module.function("nv12_to_rgb")?,
            p016: module.function("p016_to_rgb")?,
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
    /// `dst` is too small, a size does not fit the kernel's 32-bit arguments, or the launch fails.
    pub fn convert(
        &self,
        stream: &Arc<Stream>,
        frame: &DecodedFrame,
        geometry: &Geometry,
        rotation_deg: i32,
        dst: &dyn DeviceRange,
    ) -> Result<(), GpuFault> {
        let (out_w, out_h) = (geometry.shown.width, geometry.shown.height);
        let need = out_w as usize * out_h as usize * 3;
        let out = dst.checked_addr(0, need)?;
        let planes = Planes {
            format: frame.format,
            pitch: frame.pitch,
            coded_width: frame.coded_width,
            coded_height: frame.coded_height,
        };
        let c = Conversion::of(frame.colour).as_args();
        let mut args = vec![
            KernelArg::U64(frame.luma_ptr),
            KernelArg::I32(int(
                u32::try_from(frame.pitch).unwrap_or(u32::MAX),
                "frame pitch",
            )?),
            KernelArg::I64(
                i64::try_from(planes.chroma_offset())
                    .map_err(|e| GpuFault::Failed(e.to_string()))?,
            ),
            KernelArg::I32(int(frame.coded_width, "coded width")?),
            KernelArg::I32(int(frame.coded_height, "coded height")?),
            KernelArg::I32(int(geometry.left, "crop left")?),
            KernelArg::I32(int(geometry.top, "crop top")?),
            KernelArg::I32(int(geometry.width, "crop width")?),
            KernelArg::I32(int(geometry.height, "crop height")?),
            KernelArg::I32(int(quarter_turns(rotation_deg), "turns")?),
            KernelArg::I32(int(out_w, "output width")?),
            KernelArg::I32(int(out_h, "output height")?),
        ];
        args.extend(c.map(KernelArg::F32));
        args.push(KernelArg::U64(out));
        let kernel = match frame.format {
            PixelFormat::Nv12 => &self.nv12,
            PixelFormat::P016 => &self.p016,
        };
        kernel.launch(&orient_launch(out_w, out_h)?, stream, &args)?;
        Ok(())
    }
}
