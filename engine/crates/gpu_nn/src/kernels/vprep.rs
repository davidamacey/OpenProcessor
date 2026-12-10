//! Launchers of the `vprep` area: the video prep kernels (plan 06 K4). Host reference and
//! emulation: [`crate::reference::vprep`]; device code: `engine/kernels/op-nn-kernels/src/vprep/`.
//!
//! [`Vprep::convert`] turns a decoded NV12 or P016 frame, which lives in memory the decoder owns and
//! so is named by its device address, into interleaved RGB.

use cudakit::Error;
use cudakit::cudarc::driver::{CudaFunction, CudaStream, CudaViewMut, LaunchConfig, PushKernelArg};

use super::launch::{u32_of, unsupported};
use super::{NnKernels, NnRuntime};
use crate::reference::vprep::{Coefficients, Cut, Format, Layout};

/// The entry points the host looks up in this area.
pub const ENTRIES: &[&str] = &["vprep_nv12_rgb_u8", "vprep_p016_rgb_u8"];

/// Each kernel's parameter list in the device source (`tests/kernel_abi.rs` compares them): both
/// conversions take the same.
pub const ABI: &[(&str, &str)] = &[
    ("vprep_nv12_rgb_u8", CONVERT_PARAMS),
    ("vprep_p016_rgb_u8", CONVERT_PARAMS),
];

const CONVERT_PARAMS: &str = "planes: *const u8, dst: *mut u8, pitch: i32, chroma_offset: i64, \
     coded_w: i32, coded_h: i32, left: i32, top: i32, cut_w: i32, cut_h: i32, turns: i32, \
     out_w: i32, out_h: i32, y_off: f32, y_mul: f32, c_mul: f32, rv: f32, gu: f32, gv: f32, bu: f32";

/// Threads along the x axis of a conversion block (`vprep::convert::BLOCK_THREADS` of the device
/// crate; `tests/kernel_abi.rs` keeps the two equal).
pub const BLOCK_THREADS: u32 = 128;

/// A decoded frame: where its planes are and how they lie.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Frame {
    /// The device address of the first luma sample.
    pub planes: u64,
    /// The sample format and the layout of the two planes.
    pub layout: Layout,
}

/// The `vprep` kernels, loaded for one device.
#[derive(Debug)]
pub struct Vprep {
    nv12: CudaFunction,
    p016: CudaFunction,
}

/// The `i32` of a kernel argument.
fn int(context: &'static str, value: usize) -> Result<i32, Error> {
    i32::try_from(value).map_err(|_| Error::DimensionOverflow { context, value })
}

impl Vprep {
    /// Loads the `vprep` area.
    ///
    /// # Errors
    ///
    /// cudakit's error when the area is not compiled in or not built for this device.
    pub fn load(runtime: &NnRuntime) -> Result<Self, Error> {
        let kernels = runtime.load_embedded(NnKernels::Vprep)?;
        Ok(Self {
            nv12: kernels.function("vprep_nv12_rgb_u8")?,
            p016: kernels.function("vprep_p016_rgb_u8")?,
        })
    }

    /// Converts `cut` of `frame` turned clockwise by `turns` quarter turns (0 to 3) to interleaved RGB
    /// into `dst`, which holds `cut.shown(turns)` pixels of three bytes.
    ///
    /// # Safety
    ///
    /// `frame.planes` must be the address of luma rows followed, `pitch * coded_height` bytes on, by
    /// the interleaved chroma rows, all of them readable by this stream's work for the whole
    /// launch (`layout.bytes()` bytes), for a picture whose samples are of the layout's format.
    ///
    /// # Errors
    ///
    /// [`Error::Unsupported`] for a cut outside the coded picture, a pitch below a row of samples,
    /// `turns` above 3 or an empty cut; [`Error::BufferLength`] when `dst` is not the output's size;
    /// [`Error::DimensionOverflow`] for a size past `i32`; a launch error.
    pub unsafe fn convert(
        &self,
        stream: &CudaStream,
        frame: &Frame,
        (cut, turns): (&Cut, u32),
        c: &Coefficients,
        dst: &mut CudaViewMut<'_, u8>,
    ) -> Result<(), Error> {
        let context = "vprep_convert";
        let layout = &frame.layout;
        if cut.width == 0 || cut.height == 0 || turns > 3 {
            return Err(unsupported(
                context,
                "an empty cut or more than three turns",
            ));
        }
        let fits = cut
            .left
            .checked_add(cut.width)
            .is_some_and(|r| r <= layout.coded_width)
            && cut
                .top
                .checked_add(cut.height)
                .is_some_and(|b| b <= layout.coded_height);
        if !fits {
            return Err(unsupported(context, "the cut leaves the coded picture"));
        }
        if layout.pitch < layout.coded_width as usize * layout.format.bytes() {
            return Err(unsupported(context, "the pitch is below a row of samples"));
        }
        let (out_w, out_h) = cut.shown(turns);
        let need = out_w as usize * out_h as usize * 3;
        if dst.len() != need {
            return Err(Error::BufferLength {
                context,
                expected: need,
                actual: dst.len(),
            });
        }
        let word = |v: u32| int(context, v as usize);
        let chroma_offset =
            i64::try_from(layout.chroma_offset()).map_err(|_| Error::DimensionOverflow {
                context,
                value: layout.chroma_offset(),
            })?;
        let geometry = [
            int(context, layout.pitch)?,
            word(layout.coded_width)?,
            word(layout.coded_height)?,
            word(cut.left)?,
            word(cut.top)?,
            word(cut.width)?,
            word(cut.height)?,
            int(context, turns as usize)?,
            word(out_w)?,
            word(out_h)?,
        ];
        // The grid's x axis follows the output's rows for a quarter or three quarters of a turn.
        let (along, across) = if turns % 2 == 1 {
            (out_h, out_w)
        } else {
            (out_w, out_h)
        };
        let config = LaunchConfig {
            grid_dim: (
                u32_of(context, along.div_ceil(BLOCK_THREADS) as usize)?,
                across,
                1,
            ),
            block_dim: (BLOCK_THREADS, 1, 1),
            shared_mem_bytes: 0,
        };
        let function = match layout.format {
            Format::Nv12 => &self.nv12,
            Format::P016 => &self.p016,
        };
        let mut launch = stream.launch_builder(function);
        launch
            .arg(&frame.planes)
            .arg(&mut *dst)
            .arg(&geometry[0])
            .arg(&chroma_offset)
            .arg(&geometry[1])
            .arg(&geometry[2])
            .arg(&geometry[3])
            .arg(&geometry[4])
            .arg(&geometry[5])
            .arg(&geometry[6])
            .arg(&geometry[7])
            .arg(&geometry[8])
            .arg(&geometry[9]);
        let coefficients = c.as_args();
        for value in &coefficients {
            launch.arg(value);
        }
        // SAFETY: the kernel is one of `ENTRIES` with the parameters of `CONVERT_ABI`: two device
        // pointers, then `pitch`, `chroma_offset` and eight geometry words as `i32` (and an `i64`),
        // then seven `f32`. `dst` is exactly `out_w * out_h * 3` bytes and every thread writes only
        // its own pixel; the caller guarantees the planes (see "Safety").
        unsafe { launch.launch(config) }?;
        Ok(())
    }
}
