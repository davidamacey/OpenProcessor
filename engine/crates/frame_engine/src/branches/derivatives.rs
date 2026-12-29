//! `derivatives` (`frame_engine/branches/derivatives.py`): stored renditions (thumbnails) of the
//! oriented sRGB frame, so the gallery shows a photo without reading the original.
//!
//! The geometry is `PIL.Image.thumbnail`'s ([`fit_size`]: the long side fits `side`, never
//! enlarged). A rendition the size of the frame is the frame itself; any other is one Lanczos
//! resample of the whole frame, averaged in linear light ([`Light::Linear`]: the 8-bit sRGB values
//! are decoded through a table, summed in `float32` and encoded back with the exact power
//! function, so fine bright detail does not turn grey and dark; `host_resample` is its CPU twin),
//! into planar RGB, made interleaved by `kernels/planes_to_rgb.cu`
//! (the copy CuPy makes of the transposed view), then encoded by nvJPEG on the same launch thread
//! and stream (`gpu_frame::Encoder`, the Python engine's settings). The job starts after the
//! round-2 model calls went out so the encodes overlap them; `derivative_jpegs` holds one JPEG
//! per rendition in plan order, and one failed encode fails the photo, not a model call.
//!
//! A photo that carries `derived` also gets its ThumbHash placeholder: one more resample of the
//! frame (over the encoded values, as the `signals` picture is, so no other branch's scale moves)
//! to at most 100 by 100 on the same stream, read back once (a few kilobytes), and encoded
//! on the host by [`thumbhash()`]. A placeholder that cannot be made leaves the output out; it
//! never fails the photo.

use std::sync::Arc;

use bytes::Bytes;
use gpu_frame::{
    Chroma, DeviceBuf, DeviceRange, EncodeError, Encoder, FramePool, Kernel, KernelArg, Kernels,
    LaunchConfig, Stream,
};

#[cfg(any(test, feature = "test-support"))]
use crate::colour::curves::srgb_decode_table;
#[cfg(any(test, feature = "test-support"))]
use crate::colour::curves::srgb_encode_level;
use crate::fault::GpuFault;
#[cfg(any(test, feature = "test-support"))]
use crate::geometry::Weights;
use crate::geometry::fit_size;
#[cfg(any(test, feature = "test-support"))]
use crate::geometry::lanczos_weights;
use crate::kernels::{Filter, FrameRef, Light, PrepKernels, Resample, WeightCache};
use crate::photo::clock::{DERIVATIVE_JPEG, DERIVATIVE_RENDER, JobClock};
use crate::photo::device::Stages;
use crate::pipeline::{RequestState, Tensor};
use crate::wire::plan::RenditionSpec;

/// The output holding the encoded renditions (`wire.DERIVATIVE_JPEGS`).
pub const DERIVATIVE_JPEGS: &str = "derivative_jpegs";
/// The output holding the photo's ThumbHash placeholder (`wire.THUMBHASH`).
pub const THUMBHASH: &str = "thumbhash";
/// The longest side of the picture a placeholder is made from (ThumbHash's own limit).
pub const PLACEHOLDER_SIDE: u32 = 100;
/// Threads per block of the interleave.
const THREADS: u32 = 128;

/// One rendition to make: its size, the resample (none when it is the frame) and its quality.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Rendition {
    /// Width and height of the rendition.
    pub size: (u32, u32),
    /// The resample into planar RGB, or `None` when the frame is encoded as it is.
    pub resample: Option<Resample>,
    /// JPEG quality, 1 to 100.
    pub quality: u32,
    /// The chroma subsampling of the JPEG.
    pub chroma: Chroma,
}

/// Interleaved RGB read back from the card: `size.0 * size.1 * 3` bytes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Pixels {
    /// Width and height.
    pub size: (u32, u32),
    /// The pixels, row by row.
    pub rgb: Vec<u8>,
}

/// `Derivatives._render`'s geometry for every rendition of a `w x h` frame, in plan order.
///
/// # Errors
/// A size past the kernels' range.
pub fn plan(
    w: u32,
    h: u32,
    specs: &[RenditionSpec],
    chroma: Chroma,
) -> Result<Vec<Rendition>, String> {
    specs
        .iter()
        .map(|spec| {
            let (ow, oh) = fit_size(i64::from(w), i64::from(h), i64::from(spec.side));
            let size = (
                u32::try_from(ow).map_err(|e| e.to_string())?,
                u32::try_from(oh).map_err(|e| e.to_string())?,
            );
            let resample = (size != (w, h)).then(|| Resample {
                roi: [0, 0, i64::from(w), i64::from(h)],
                size: [ow, oh],
                window: [0, 0, ow, oh],
                dst_offset: 0,
                plane: ow * oh,
                row_stride: ow,
                filter: Filter::Lanczos,
            });
            Ok(Rendition {
                size,
                resample,
                quality: spec.quality,
                chroma,
            })
        })
        .collect()
}

/// The placeholder's picture for a `w x h` frame: the frame scaled to at most
/// [`PLACEHOLDER_SIDE`] on its long side, or `None` for a frame with no pixel.
///
/// # Errors
/// A size past the kernels' range.
pub fn plan_placeholder(w: u32, h: u32) -> Result<Option<Rendition>, String> {
    if w == 0 || h == 0 {
        return Ok(None);
    }
    let spec = RenditionSpec {
        name: THUMBHASH.to_owned(),
        side: PLACEHOLDER_SIDE,
        quality: 0,
        format: "jpeg".to_owned(),
    };
    Ok(plan(w, h, &[spec], Chroma::default())?.pop())
}

/// The ThumbHash of `pixels` (Evan Wallace's reference encoder, opaque alpha): at most 25 bytes.
/// `None` for a picture the encoder refuses: no pixel, a side past 100, or a wrong byte count.
pub fn thumbhash(pixels: &Pixels) -> Option<Vec<u8>> {
    let (w, h) = (pixels.size.0 as usize, pixels.size.1 as usize);
    let side = PLACEHOLDER_SIDE as usize;
    if w == 0 || h == 0 || w > side || h > side || pixels.rgb.len() != 3 * w * h {
        return None;
    }
    let rgba: Vec<u8> = pixels
        .rgb
        .as_chunks::<3>()
        .0
        .iter()
        .flat_map(|p| [p[0], p[1], p[2], u8::MAX])
        .collect();
    Some(thumbhash::rgba_to_thumb_hash(w, h, &rgba))
}

/// The output tensor of a placeholder: one hash.
pub fn thumbhash_output(hash: Vec<u8>) -> (String, Tensor) {
    (THUMBHASH.to_owned(), Tensor::Bytes(vec![Bytes::from(hash)]))
}

/// The rendition sides of the plan, for the frame budget (`need_bytes(header, sides)`).
pub fn sides(specs: &[RenditionSpec]) -> Vec<u32> {
    specs.iter().map(|s| s.side).collect()
}

/// The output tensor: the JPEGs in plan order.
pub fn output(jpegs: Vec<Bytes>) -> (&'static str, Tensor) {
    (DERIVATIVE_JPEGS, Tensor::Bytes(jpegs))
}

/// `ceil(pixels / 128)` blocks of 128 threads.
///
/// # Errors
/// No pixel, or a grid past the launch limits.
pub fn interleave_launch(pixels: usize) -> Result<LaunchConfig, GpuFault> {
    u32::try_from(pixels.div_ceil(THREADS as usize))
        .ok()
        .filter(|g| *g > 0)
        .map(|gx| LaunchConfig {
            grid: (gx, 1, 1),
            block: (THREADS, 1, 1),
            shared_bytes: 0,
        })
        .ok_or_else(|| GpuFault::Failed(format!("no interleave launch for {pixels} pixels")))
}

/// What the kernel's thread `i` reads for output bytes `3i, 3i + 1, 3i + 2`.
#[cfg(any(test, feature = "test-support"))]
pub fn interleave_sources(i: usize, pixels: usize) -> [usize; 3] {
    [i, i + pixels, i + 2 * pixels]
}

/// The kernel on the host, thread by thread: planar `[3, h, w]` to interleaved `[h, w, 3]`.
#[cfg(any(test, feature = "test-support"))]
pub fn interleave_host(planar: &[u8]) -> Vec<u8> {
    let pixels = planar.len() / 3;
    (0..pixels)
        .flat_map(|i| interleave_sources(i, pixels).map(|k| planar[k]))
        .collect()
}

/// One axis's taps as the kernel reads the packed set: per output index the first source index
/// and its weights.
#[cfg(any(test, feature = "test-support"))]
pub(crate) fn taps(set: &Weights) -> Vec<(usize, Vec<f32>)> {
    let word = |at: usize| -> [u8; 4] { set.blob[at * 4..at * 4 + 4].try_into().unwrap_or([0; 4]) };
    (0..set.n)
        .map(|i| {
            let first = usize::try_from(i32::from_le_bytes(word(i))).unwrap_or(0);
            let count = usize::try_from(i32::from_le_bytes(word(set.n + i))).unwrap_or(0);
            let row = (0..count)
                .map(|k| f32::from_le_bytes(word(2 * set.n + i * set.kmax + k)))
                .collect();
            (first, row)
        })
        .collect()
}

/// The value one sample enters the sums as: the code itself, or its linear light from the table.
#[cfg(any(test, feature = "test-support"))]
fn sample(table: Option<&[f32; 256]>, code: u8) -> f32 {
    table.map_or_else(|| f32::from(code), |t| t[usize::from(code)])
}

/// The level one finished sum leaves as: rounded to nearest even and clamped, after the exact
/// encode when the sums are linear light.
#[cfg(any(test, feature = "test-support"))]
fn level(light: Light, sum: f32) -> u8 {
    let level = match light {
        Light::Encoded => sum,
        Light::Linear => srgb_encode_level(sum),
    };
    level.round_ties_even().clamp(0.0, 255.0) as u8
}

/// `resample_h` and `resample_v` (or their `_linear` pair) of `kernels/prep.cu` on the host: a
/// whole `w x h` interleaved RGB frame to `out` (width, height), the same Lanczos weights, `f32`
/// sums in tap order, the same decode table and encode, interleaved as `interleave_host` makes
/// the kernels' planar output. The kernel's fused multiply-adds make the card's sums differ from
/// this by rounding, so a test holds the card to this twin within one level, not to the bit.
///
/// # Errors
/// A size that is not positive, a byte count that is not `w * h * 3`, or a size past the weights'
/// range.
#[cfg(any(test, feature = "test-support"))]
pub fn host_resample(
    rgb: &[u8],
    size: (u32, u32),
    out: (u32, u32),
    light: Light,
) -> Result<Vec<u8>, String> {
    let ((w, h), (ow, oh)) = (
        (size.0 as usize, size.1 as usize),
        (out.0 as usize, out.1 as usize),
    );
    if w == 0 || h == 0 || ow == 0 || oh == 0 || rgb.len() != 3 * w * h {
        return Err(format!(
            "{} bytes are not a {w} x {h} RGB picture resampled to {ow} x {oh}",
            rgb.len()
        ));
    }
    let weights = |n_in: usize, n_out: usize| {
        lanczos_weights(n_in as i64, n_out as i64, 0, n_out as i64)
            .map(|set| taps(&set))
            .map_err(|e| e.to_string())
    };
    let (xs, ys) = (weights(w, ow)?, weights(h, oh)?);
    let table = (light == Light::Linear).then(srgb_decode_table);
    let mut mid = vec![0_f32; h * ow * 3];
    for row in 0..h {
        for (ox, (first, ws)) in xs.iter().enumerate() {
            for c in 0..3 {
                mid[(row * ow + ox) * 3 + c] = ws.iter().enumerate().fold(0_f32, |a, (k, wk)| {
                    a + wk * sample(table.as_ref(), rgb[(row * w + first + k) * 3 + c])
                });
            }
        }
    }
    let mut pixels = vec![0_u8; 3 * oh * ow];
    for (oy, (first, ws)) in ys.iter().enumerate() {
        for ox in 0..ow {
            for c in 0..3 {
                let sum = ws.iter().enumerate().fold(0_f32, |a, (k, wk)| {
                    a + wk * mid[((first + k) * ow + ox) * 3 + c]
                });
                pixels[(oy * ow + ox) * 3 + c] = level(light, sum);
            }
        }
    }
    Ok(pixels)
}

/// The loaded interleave kernel; one instance serves every launch thread.
pub struct InterleaveKernel {
    kernel: Kernel,
}

impl InterleaveKernel {
    /// Load the kernel's cubin for the current device.
    ///
    /// # Errors
    /// The build has no cubin for the device or the module load fails.
    pub fn load(kernels: &Kernels) -> Result<Self, GpuFault> {
        Ok(Self {
            kernel: kernels
                .load("planes_to_rgb.cu", frame_engine_cubins::PLANES_TO_RGB)?
                .function("planes_to_rgb")?,
        })
    }

    /// Queue the interleave of `pixels` from `src` into `dst` (`3 x pixels` bytes each) on `stream`.
    ///
    /// # Errors
    /// A buffer is too small, or the launch fails.
    pub fn launch(
        &self,
        stream: &Arc<Stream>,
        src: &dyn DeviceRange,
        dst: &dyn DeviceRange,
        pixels: usize,
    ) -> Result<(), GpuFault> {
        let args = [
            KernelArg::U64(src.checked_addr(0, 3 * pixels)?),
            KernelArg::U64(dst.checked_addr(0, 3 * pixels)?),
            KernelArg::I64(i64::try_from(pixels).map_err(|e| GpuFault::Failed(e.to_string()))?),
        ];
        self.kernel
            .launch(&interleave_launch(pixels)?, stream, &args)?;
        Ok(())
    }
}

/// The renditions of one photo on the launch pool.
pub struct RenditionJob<F> {
    /// The frame they are made from.
    pub frame: Arc<F>,
    /// What to make, in plan order.
    pub renditions: Vec<Rendition>,
    /// The placeholder's picture, when the photo asks for one.
    pub placeholder: Option<Rendition>,
    /// The request the job belongs to, for its stage and cancel state.
    pub request: Arc<RequestState>,
}

/// What a rendition job gave: the JPEGs in plan order and the seconds per stage.
pub struct Rendered {
    /// One JPEG per rendition, in plan order.
    pub jpegs: Vec<Bytes>,
    /// The placeholder's pixels read back from the card; `None` when none was asked for or made.
    pub placeholder: Option<Pixels>,
    /// Seconds per stage measured inside the job.
    pub stages: Stages,
}

/// What a launch thread lends a rendition job.
pub struct RenderTools<'a> {
    /// The resample kernels.
    pub kernels: &'a PrepKernels,
    /// The interleave kernel.
    pub interleave: &'a InterleaveKernel,
    /// Where the planar and interleaved pixels and the scratch come from.
    pub frames: &'a FramePool,
    /// The thread's weight sets.
    pub weights: &'a mut WeightCache<DeviceBuf>,
    /// The thread's encoder, on the thread's stream.
    pub encoder: &'a mut Encoder,
}

/// A failed encode under the fault rule: memory answers `gpu_memory`, a lost context fails the
/// engine, anything else fails the request.
fn encode_fault(e: &EncodeError) -> GpuFault {
    if e.is_context_lost() {
        GpuFault::ContextLost(e.to_string())
    } else if e.is_out_of_memory() {
        GpuFault::OutOfMemory(e.to_string())
    } else {
        GpuFault::Failed(e.to_string())
    }
}

/// The planar resample and its interleave over the encoded values, queued on the encoder's
/// stream: what the `signals` picture and the placeholder are made with.
pub(crate) fn render_one(
    t: &mut RenderTools<'_>,
    frame: &dyn FrameRef,
    r: &Resample,
    pixels: usize,
) -> Result<DeviceBuf, GpuFault> {
    render_as(t, frame, r, pixels, Light::Encoded)
}

/// [`render_one`] averaging the values of `light`; only the rendition writer asks for
/// [`Light::Linear`].
fn render_as(
    t: &mut RenderTools<'_>,
    frame: &dyn FrameRef,
    r: &Resample,
    pixels: usize,
    light: Light,
) -> Result<DeviceBuf, GpuFault> {
    let stream = Arc::clone(t.encoder.stream());
    let sets = t.kernels.weights(t.weights, t.frames, &stream, r)?;
    let planar = t.frames.alloc(3 * pixels, &stream)?;
    match light {
        Light::Encoded => t
            .kernels
            .resample(t.frames, &stream, frame, &planar, r, &sets)?,
        Light::Linear => t
            .kernels
            .resample_linear(t.frames, &stream, frame, &planar, r, &sets)?,
    }
    let rgb = t.frames.alloc(3 * pixels, &stream)?;
    t.interleave.launch(&stream, &planar, &rgb, pixels)?;
    Ok(rgb)
}

/// The placeholder's picture, resampled on the encoder's stream and copied to the host once (the
/// copy waits for the stream).
fn read_placeholder(
    t: &mut RenderTools<'_>,
    frame: &dyn FrameRef,
    r: &Rendition,
    clock: &mut JobClock,
) -> Result<Pixels, GpuFault> {
    let wanted = 3 * r.size.0 as usize * r.size.1 as usize;
    let stream = Arc::clone(t.encoder.stream());
    let rgb = clock.time(DERIVATIVE_RENDER, || match &r.resample {
        Some(resample) => {
            let buf = render_one(t, frame, resample, wanted / 3)?;
            Ok(stream.read_to_host(&buf)?)
        }
        None => Ok::<_, GpuFault>(stream.read_to_host(frame)?),
    })?;
    if rgb.len() != wanted {
        return Err(GpuFault::Failed(format!(
            "placeholder read {} bytes for a {:?} picture",
            rgb.len(),
            r.size
        )));
    }
    Ok(Pixels { size: r.size, rgb })
}

/// Every rendition of the job, rendered and encoded one after the other on the encoder's
/// stream; each encode returns after its stream wait. The placeholder's pixels follow, when
/// asked for: a failure of theirs other than memory or a lost context leaves them out.
///
/// # Errors
/// An allocation, launch or encode fails.
pub fn render(
    mut t: RenderTools<'_>,
    frame: &dyn FrameRef,
    renditions: &[Rendition],
    placeholder: Option<&Rendition>,
    clock: &mut JobClock,
) -> Result<(Vec<Bytes>, Option<Pixels>), GpuFault> {
    let mut jpegs = Vec::with_capacity(renditions.len());
    for r in renditions {
        let pixels = r.size.0 as usize * r.size.1 as usize;
        let rendered = match &r.resample {
            Some(resample) => Some(clock.time(DERIVATIVE_RENDER, || {
                render_as(&mut t, frame, resample, pixels, Light::Linear)
            })?),
            None => None,
        };
        let source: &dyn DeviceRange = match &rendered {
            Some(buf) => buf,
            None => frame,
        };
        let jpeg = clock
            .time(DERIVATIVE_JPEG, || {
                t.encoder.encode(source, r.size, r.quality, r.chroma)
            })
            .map_err(|e| encode_fault(&e))?;
        jpegs.push(Bytes::from(jpeg));
    }
    let pixels = match placeholder.map(|r| read_placeholder(&mut t, frame, r, clock)) {
        Some(Ok(pixels)) => Some(pixels),
        Some(Err(e @ (GpuFault::OutOfMemory(_) | GpuFault::ContextLost(_)))) => return Err(e),
        Some(Err(e)) => {
            tracing::warn!("no placeholder for this photo: {e}");
            None
        }
        None => None,
    };
    Ok((jpegs, pixels))
}

#[cfg(test)]
#[path = "derivatives_tests.rs"]
mod tests;
