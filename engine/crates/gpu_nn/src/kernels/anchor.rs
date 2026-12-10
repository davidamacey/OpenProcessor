//! Launcher of the `anchor` area: the anchor decode of the original `YOLOv5` head (`anchor_decode_f32`). Host
//! reference and emulation: [`crate::reference::anchor`]; device code: `engine/kernels/op-nn-kernels/src/anchor.rs`.

use cudakit::cudarc::driver::{CudaFunction, CudaStream, CudaView, CudaViewMut, PushKernelArg};
use cudakit::{Error, check_len};

use crate::kernels::conv::scalars_of;
use crate::kernels::launch::{elements, unsupported};
use crate::kernels::{NnKernels, NnRuntime};
use crate::shape::AnchorLevels;

/// The entry points the host looks up in this area.
pub const ENTRIES: &[&str] = &["anchor_decode_f32"];

/// Each kernel's parameter list in the device source (`tests/kernel_abi.rs` compares them).
pub const ABI: &[(&str, &str)] = &[(
    "anchor_decode_f32",
    "raw: &[f32], anchors: &[f32], boxes: DisjointSlice<f32>, scores: DisjointSlice<f32>, \
     batch: u32, pixels: u32, na: u32, nc: u32, levels: u32, width0: u32, width1: u32, \
     width2: u32, width3: u32, offset1: u32, offset2: u32, offset3: u32, stride0: f32, \
     stride1: f32, stride2: f32, stride3: f32",
)];

/// The sizes of one anchor decode launch.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AnchorDims {
    /// Images.
    pub batch: usize,
    /// Pixels of every level together.
    pub pixels: usize,
    /// Anchors per pixel.
    pub na: usize,
    /// Classes.
    pub nc: usize,
    /// The levels.
    pub levels: AnchorLevels,
}

/// The `anchor` kernels, loaded for one device.
#[derive(Debug)]
pub struct Anchor {
    decode: CudaFunction,
}

impl Anchor {
    /// Loads the entry from the `anchor` area.
    ///
    /// # Errors
    ///
    /// cudakit's error when the area is not compiled in or not built for this device.
    pub fn load(runtime: &NnRuntime) -> Result<Self, Error> {
        let kernels = runtime.load_embedded(NnKernels::Anchor)?;
        Ok(Self {
            decode: kernels.function("anchor_decode_f32")?,
        })
    }

    /// The boxes `[batch][pixels * na][4]` (xyxy, input pixels) and the class scores
    /// `[batch][pixels * na][nc]` (objectness times class probability) of `raw`
    /// `[batch][pixels][na * (5 + nc)]` (the sigmoid of the head's convolution); `anchors` is
    /// `[levels][na][2]` in input pixels.
    ///
    /// # Errors
    ///
    /// [`Error::Unsupported`] for an empty shape or more than four levels; [`Error::BufferLength`] for a
    /// buffer of the wrong size; a launch error.
    pub fn decode(
        &self,
        stream: &CudaStream,
        (raw, anchors): (&CudaView<'_, f32>, &CudaView<'_, f32>),
        dims: AnchorDims,
        (boxes, scores): (&mut CudaViewMut<'_, f32>, &mut CudaViewMut<'_, f32>),
    ) -> Result<(), Error> {
        let context = "anchor_decode";
        let AnchorDims {
            batch,
            pixels,
            na,
            nc,
            levels,
        } = dims;
        let count = batch * pixels * na;
        if count == 0 || nc == 0 || levels.count == 0 || levels.count > levels.widths.len() {
            return Err(unsupported(
                context,
                "empty decode shape or a level count out of range",
            ));
        }
        check_len(context, count * (nc + 5), raw.len())?;
        check_len(context, levels.count * na * 2, anchors.len())?;
        check_len(context, count * 4, boxes.len())?;
        check_len(context, count * nc, scores.len())?;
        let words = scalars_of(
            context,
            &[
                batch,
                pixels,
                na,
                nc,
                levels.count,
                levels.widths[0],
                levels.widths[1],
                levels.widths[2],
                levels.widths[3],
                levels.offsets[1],
                levels.offsets[2],
                levels.offsets[3],
            ],
        )?;
        let grid = elements(context, count)?;
        let lens = [
            raw.len() as u64,
            anchors.len() as u64,
            boxes.len() as u64,
            scores.len() as u64,
        ];
        let mut launch = stream.launch_builder(&self.decode);
        launch
            .arg(raw)
            .arg(&lens[0])
            .arg(anchors)
            .arg(&lens[1])
            .arg(&mut *boxes)
            .arg(&lens[2])
            .arg(&mut *scores)
            .arg(&lens[3]);
        for word in &words {
            launch.arg(word);
        }
        for stride in &levels.strides {
            launch.arg(stride);
        }
        // SAFETY: the kernel is `anchor_decode_f32` of `ABI`: four slices (pointer, `u64` length), twelve `u32`
        // (`batch`, `pixels`, `na`, `nc`, `levels`, four widths, three offsets) and four `f32` strides, as
        // pushed; the buffers are the sizes checked above; one thread per anchor.
        unsafe { launch.launch(grid) }?;
        Ok(())
    }
}
