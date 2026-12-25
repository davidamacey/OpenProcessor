//! Launchers of the `vprep` area: the video prep kernels (plan 06 K4). Host reference and
//! emulation: [`crate::reference::vprep`]; device code: `engine/kernels/op-nn-kernels/src/vprep/`.
//!
//! [`Vprep::convert`] turns a decoded NV12 or P016 frame, which lives in memory the decoder owns and
//! so is named by its device address, into interleaved RGB; [`Vprep::letterbox`] fills up to eight
//! model-input canvases from one RGB frame in one launch.

use std::sync::Arc;

use cudakit::Error;
use cudakit::cudarc::driver::{
    CudaFunction, CudaSlice, CudaStream, CudaView, LaunchConfig, PushKernelArg,
};

use super::launch::{u32_of, unsupported};
use super::track::SpanMut;
use super::{NnKernels, NnRuntime};
use crate::reference::vprep::{Coefficients, Cut, Format, Layout};

/// The entry points the host looks up in this area.
pub const ENTRIES: &[&str] = &[
    "vprep_nv12_rgb_u8",
    "vprep_p016_rgb_u8",
    "vprep_letterbox_u8",
];

/// Each kernel's parameter list in the device source (`tests/kernel_abi.rs` compares them): both
/// conversions take the same.
pub const ABI: &[(&str, &str)] = &[
    ("vprep_nv12_rgb_u8", CONVERT_PARAMS),
    ("vprep_p016_rgb_u8", CONVERT_PARAMS),
    ("vprep_letterbox_u8", LETTERBOX_PARAMS),
];

const CONVERT_PARAMS: &str = "planes: *const u8, dst: *mut u8, pitch: i32, chroma_offset: i64, \
     coded_w: i32, coded_h: i32, left: i32, top: i32, cut_w: i32, cut_h: i32, turns: i32, \
     out_w: i32, out_h: i32, y_off: f32, y_mul: f32, c_mul: f32, rv: f32, gu: f32, gv: f32, bu: f32";

/// Threads along the x axis of a conversion block (`vprep::convert::BLOCK_THREADS` of the device
/// crate; `tests/kernel_abi.rs` keeps the two equal).
pub const BLOCK_THREADS: u32 = 128;

/// 64-bit words that describe one canvas to `vprep_letterbox_u8` (`CANVAS_WORDS` of the device
/// crate; `tests/kernel_abi.rs` keeps the two equal).
pub const CANVAS_WORDS: usize = 17;

/// Canvases one launch can fill.
pub const MAX_CANVASES: usize = 8;

/// The parameter list of `vprep_letterbox_u8` in the device source.
const LETTERBOX_PARAMS: &str = "frame: *const u8, frame_w: i32, frame_h: i32, descriptors: &[u64]";

/// A packed weight set on the device: `first i32[n] | count i32[n] | weights f32[n * kmax]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WeightSet {
    /// The device address of the first byte.
    pub address: u64,
    /// Output indexes the set covers.
    pub n: u32,
    /// Weights per output index.
    pub kmax: u32,
}

/// One canvas of a letterbox launch: a planar `u8` tensor the kernel fills.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CanvasPlan {
    /// The device address of the red plane.
    pub dst: u64,
    /// Bytes from a plane to the next.
    pub plane_stride: i64,
    /// Columns of the canvas.
    pub width: u32,
    /// Rows of the canvas.
    pub height: u32,
    /// `left, top, width, height` of the window the frame is resampled into.
    pub window: [u32; 4],
    /// The byte outside the window.
    pub fill: u8,
    /// The frame rectangle's top-left corner.
    pub roi: [i32; 2],
    /// Horizontal weights, one set per window column.
    pub x: WeightSet,
    /// Vertical weights, one set per window row.
    pub y: WeightSet,
}

impl CanvasPlan {
    /// The words the kernel reads, in its order.
    #[must_use]
    pub const fn words(&self) -> [u64; CANVAS_WORDS] {
        [
            self.dst,
            self.plane_stride as u64,
            self.width as u64,
            self.height as u64,
            self.window[0] as u64,
            self.window[1] as u64,
            self.window[2] as u64,
            self.window[3] as u64,
            self.fill as u64,
            self.roi[0] as i64 as u64,
            self.roi[1] as i64 as u64,
            self.x.address,
            self.x.n as u64,
            self.x.kmax as u64,
            self.y.address,
            self.y.n as u64,
            self.y.kmax as u64,
        ]
    }

    fn check(&self, context: &'static str) -> Result<(), Error> {
        let [left, top, w, h] = self.window;
        let inside = left.checked_add(w).is_some_and(|r| r <= self.width)
            && top.checked_add(h).is_some_and(|b| b <= self.height);
        if self.width == 0 || self.height == 0 || !inside {
            return Err(unsupported(context, "the window leaves the canvas"));
        }
        if self.x.n != w || self.y.n != h {
            return Err(unsupported(
                context,
                "a weight set must cover the window's columns or rows",
            ));
        }
        if self.x.address == 0 || self.y.address == 0 || self.dst == 0 {
            return Err(unsupported(context, "a null address"));
        }
        Ok(())
    }
}

/// The device memory of a letterbox launch's descriptors, allocated once with room for
/// [`MAX_CANVASES`] and filled again for each launch on its stream.
#[derive(Debug)]
pub struct DescriptorBlock {
    words: CudaSlice<u64>,
}

impl DescriptorBlock {
    /// A block for the launches of `stream`. It must be dropped before a borrowed `stream`'s owner.
    ///
    /// # Errors
    ///
    /// The card has no memory for it.
    pub fn new(stream: &Arc<CudaStream>) -> Result<Self, Error> {
        Ok(Self {
            words: stream.alloc_zeros(MAX_CANVASES * CANVAS_WORDS)?,
        })
    }

    /// Queues the write of the descriptors of `canvases` and gives them for [`Vprep::letterbox`],
    /// to be launched on the block's stream. The copy runs behind the launches already queued there,
    /// so none of them reads words of a later one; a pageable host copy is staged before the call
    /// returns, so the host waits for nothing (CUDA Driver API, "API synchronization behavior").
    ///
    /// # Errors
    ///
    /// [`Error::BufferLength`] for more than [`MAX_CANVASES`] canvases; a failed copy.
    pub fn fill(&mut self, canvases: &[CanvasPlan]) -> Result<CudaView<'_, u64>, Error> {
        let words: Vec<u64> = canvases.iter().flat_map(CanvasPlan::words).collect();
        let too_many = Error::BufferLength {
            context: "vprep_descriptors",
            expected: self.words.len(),
            actual: words.len(),
        };
        let stream = Arc::clone(self.words.stream());
        let Some(mut front) = self.words.try_slice_mut(..words.len()) else {
            return Err(too_many);
        };
        stream.memcpy_htod(&words, &mut front)?;
        self.words.try_slice(..words.len()).ok_or(too_many)
    }
}

impl Drop for DescriptorBlock {
    fn drop(&mut self) {
        // the block's memory is freed right after this, on a thread that may never have used the
        // card; without the context the driver releases it with the context
        let _ = self.words.context().bind_to_thread();
    }
}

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
    letterbox: CudaFunction,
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
            letterbox: kernels.function("vprep_letterbox_u8")?,
        })
    }

    /// Converts `cut` of `frame` turned clockwise by `turns` quarter turns (0 to 3) to interleaved RGB
    /// into `dst`, which holds `cut.shown(turns)` pixels of three bytes. The output is named by
    /// address ([`SpanMut`]) because the caller's frame memory is not a cudarc slice; the caller
    /// orders its other users of the memory against `stream`.
    ///
    /// # Safety
    ///
    /// `frame.planes` must be the address of luma rows followed, `pitch * coded_height` bytes on, by
    /// the interleaved chroma rows, all of them readable by this stream's work for the whole
    /// launch (`layout.bytes()` bytes), for a picture whose samples are of the layout's format.
    /// `dst` must be writable device memory of the launching context, which nothing outside
    /// `stream` reads or writes while the launch runs.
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
        dst: SpanMut<'_, u8>,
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
        let destination = dst.address();
        let mut launch = stream.launch_builder(function);
        launch
            .arg(&frame.planes)
            .arg(&destination)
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

    /// Fills every canvas of `canvases` from `frame` in one launch: the window of each canvas gets
    /// the frame rectangle resampled with the canvas's weights, the rest the fill byte.
    /// `descriptors` is the canvases' [`CanvasPlan::words`] in order, uploaded by the caller
    /// ([`DescriptorBlock::fill`]).
    ///
    /// # Safety
    ///
    /// `frame.0` must be the address of `frame.1 x frame.2` interleaved RGB bytes; every plane of
    /// every canvas (`plane_stride` apart from `dst`, `width * height` bytes each) must be writable
    /// and every weight set readable, its firsts and counts consistent with its `n` and `kmax`
    /// (`first + count - 1` of a column may leave the frame, which then adds nothing), for the whole
    /// launch; no two canvases overlap.
    ///
    /// # Errors
    ///
    /// [`Error::Unsupported`] for no canvas or more than [`MAX_CANVASES`], a window outside its
    /// canvas, a weight set that does not cover the window or a null address;
    /// [`Error::BufferLength`] when `descriptors` is not `canvases.len() * CANVAS_WORDS` words;
    /// [`Error::DimensionOverflow`] for a frame size past `i32`; a launch error.
    pub unsafe fn letterbox(
        &self,
        stream: &CudaStream,
        frame: (u64, u32, u32),
        canvases: &[CanvasPlan],
        descriptors: &CudaView<'_, u64>,
    ) -> Result<(), Error> {
        let context = "vprep_letterbox";
        if canvases.is_empty() || canvases.len() > MAX_CANVASES {
            return Err(unsupported(context, "one to eight canvases per launch"));
        }
        for canvas in canvases {
            canvas.check(context)?;
        }
        if descriptors.len() != canvases.len() * CANVAS_WORDS {
            return Err(Error::BufferLength {
                context,
                expected: canvases.len() * CANVAS_WORDS,
                actual: descriptors.len(),
            });
        }
        let (address, frame_w, frame_h) = frame;
        let (frame_w, frame_h) = (
            int(context, frame_w as usize)?,
            int(context, frame_h as usize)?,
        );
        let widest = canvases.iter().map(|c| c.width).max().unwrap_or(1);
        let tallest = canvases.iter().map(|c| c.height).max().unwrap_or(1);
        let config = LaunchConfig {
            grid_dim: (
                u32_of(context, widest.div_ceil(BLOCK_THREADS) as usize)?,
                tallest,
                u32_of(context, canvases.len())?,
            ),
            block_dim: (BLOCK_THREADS, 1, 1),
            shared_mem_bytes: 0,
        };
        let descriptors_len = descriptors.len() as u64;
        let mut launch = stream.launch_builder(&self.letterbox);
        launch
            .arg(&address)
            .arg(&frame_w)
            .arg(&frame_h)
            .arg(descriptors)
            .arg(&descriptors_len);
        // SAFETY: the kernel is `vprep_letterbox_u8` with the parameters of `LETTERBOX_PARAMS`: the
        // frame pointer, its two sizes and the descriptor slice; the descriptors were checked for
        // length and, canvas by canvas, for a window inside its canvas covered by its weight sets;
        // the caller guarantees the memory they name (see "Safety").
        unsafe { launch.launch(config) }?;
        Ok(())
    }
}
