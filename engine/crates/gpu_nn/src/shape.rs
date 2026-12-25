//! Shapes shared by the launchers and the host references.

use thiserror::Error;

/// A shape that no kernel launch or reference can make sense of.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
pub enum ShapeError {
    /// A dimension that must be positive is zero.
    #[error("{0} must be positive")]
    Zero(&'static str),
    /// The (dilated) kernel does not fit the padded input, so the output would be empty.
    #[error("the {0} of the kernel does not fit the padded input")]
    KernelTooLarge(&'static str),
    /// The padded side is larger than the kernels' 32-bit coordinates hold ([`MAX_PADDED_SIDE`]).
    #[error("the padded {0} is larger than the kernels' 32-bit coordinates")]
    TooLarge(&'static str),
}

/// The largest padded side (`size + 2 * pad`) of an image a device kernel reads through its tap
/// arithmetic. The kernels compute `o * stride + t - pad` in 32-bit signed integers (the 64-bit form
/// is miscompiled by ptxas when `pad` is zero, see `coordinate` in
/// `engine/kernels/op-nn-kernels/src/common.rs`), which is exact while every term stays below this.
/// A shape past it is refused here, so a launch never reaches the wrap.
pub const MAX_PADDED_SIDE: usize = i32::MAX as usize;

/// The padding of the 5 x 5 max pool, which the kernel reads as taps 2 past each edge.
pub const POOL5_PAD: usize = 2;

/// Whether `size` plus `pad` on both sides fits [`MAX_PADDED_SIDE`].
fn padded_fits(size: usize, pad: usize) -> bool {
    pad.checked_mul(2)
        .and_then(|both| both.checked_add(size))
        .is_some_and(|padded| padded <= MAX_PADDED_SIDE)
}

/// The activation a convolution applies after its bias; the codes are the device's (`ACT_*` in
/// `engine/kernels/op-nn-kernels/src/conv.rs`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Activation {
    /// No activation.
    None,
    /// `x / (1 + e^-x)`.
    Silu,
    /// `1 / (1 + e^-x)`.
    Sigmoid,
    /// `max(x, 0)`.
    Relu,
    /// `max(x + residual, 0)`: the `ReLU` of a `ResNet` basic block, after the shortcut is added. Only
    /// a convolution that has a residual may use it (the step is refused otherwise).
    ReluAfterResidual,
    /// `min(max(x * 0.166_666_7 + 0.5, 0), 1)`: ONNX `HardSigmoid` with the exporter's `alpha` (the FP32
    /// value of `0.166_666_7`, not 1/6) and `beta`.
    HardSigmoid,
}

impl Activation {
    /// The kernel's activation code.
    pub const fn code(self) -> u32 {
        match self {
            Self::None => 0,
            Self::Silu => 1,
            Self::Sigmoid => 2,
            Self::Relu => 3,
            Self::ReluAfterResidual => 4,
            Self::HardSigmoid => 5,
        }
    }
}

/// Element strides of a view of an NHWC buffer: pixel `(y, x)` of image `n`, channel `c` is at
/// `n * img + (y * width + x) * pix + c` once the slice starts at the view's first channel and row.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Layout {
    /// Elements between two pixels: the buffer's channel count.
    pub pix: usize,
    /// Elements between two images: rows times `pix`.
    pub img: usize,
}

impl Layout {
    /// A dense NHWC tensor of `h * w` pixels and `c` channels.
    pub const fn dense(h: usize, w: usize, c: usize) -> Self {
        Self {
            pix: c,
            img: h * w * c,
        }
    }

    /// The element of pixel number `pixel` (`y * width + x`) of image `n`, channel `c`.
    pub const fn at(self, n: usize, pixel: usize, c: usize) -> usize {
        n * self.img + pixel * self.pix + c
    }
}

/// A 2 x 2 transposed convolution at stride 2 as launches of the tensor-core 1 x 1 convolution.
///
/// `ConvTranspose2d(c_in, c_out, 2, 2)` writes output pixel `(2y + a, 2x + b)` from input pixel
/// `(y, x)` alone, with the weight matrix `[a * 2 + b][oc][wc]`: one launch per output row `a`,
/// each in two groups, one per output column `b`. A launch takes every input row of every image as
/// an image of one row, so an output row of the dense `[N][2H][2W][C]` result follows from the
/// input row's number alone. The host emulation and the device both take their geometry from here.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ConvT2Products {
    /// One launch's convolution: `batch` is images times input rows, `h` is 1.
    pub shape: ConvShape,
    /// The weights' input-channel stride.
    pub wc: usize,
    /// The source's strides: an image of a launch is one input row.
    pub src: Layout,
    /// The destination's strides: a pixel of a launch is two output pixels, an image two output
    /// rows.
    pub dst: Layout,
    /// Elements between the outputs of the two groups: one output column.
    pub dst_z: usize,
    /// Elements between the weights of the two groups: one tap's matrix.
    pub w_z: usize,
}

impl ConvT2Products {
    /// The launches: one per output row of an input pixel.
    pub const LAUNCHES: usize = 2;
    /// The groups of a launch: one per output column of an input pixel.
    pub const GROUPS: usize = 2;

    /// The geometry for an input of `map` (`map.c` channels read) whose pixels are `src_pix`
    /// elements apart and whose images are `map.h * map.w * src_pix` apart, writing `c_out`
    /// channels with weights of channel stride `wc`.
    pub const fn new(map: MapShape, src_pix: usize, c_out: usize, wc: usize) -> Self {
        Self {
            shape: ConvShape {
                batch: map.batch * map.h,
                h: 1,
                w: map.w,
                c_in: map.c,
                c_out,
                k: 1,
                stride: 1,
                pad: 0,
            },
            wc,
            src: Layout {
                pix: src_pix,
                img: map.w * src_pix,
            },
            dst: Layout {
                pix: 2 * c_out,
                img: 4 * map.w * c_out,
            },
            dst_z: c_out,
            w_z: c_out * wc,
        }
    }

    /// The first output element of launch `a`: `a` output rows on.
    pub const fn dst_start(&self, launch: usize) -> usize {
        launch * 2 * self.shape.w * self.shape.c_out
    }

    /// The first weight element of launch `a`: the two taps of the rows before it.
    pub const fn weight_start(&self, launch: usize) -> usize {
        launch * Self::GROUPS * self.w_z
    }
}

/// A 2-D convolution with a square kernel: the geometry the conv kernels take.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ConvShape {
    /// Images in the batch.
    pub batch: usize,
    /// Input height.
    pub h: usize,
    /// Input width.
    pub w: usize,
    /// Input channels (the logical count; the weights' channel stride may be larger).
    pub c_in: usize,
    /// Output channels (for a depthwise convolution, a whole multiple of `c_in`: the channel
    /// multiplier of `PyTorch`'s `groups = c_in`).
    pub c_out: usize,
    /// Kernel height and width.
    pub k: usize,
    /// Stride.
    pub stride: usize,
    /// Zero padding on each side.
    pub pad: usize,
}

impl ConvShape {
    /// The output height and width.
    ///
    /// # Errors
    ///
    /// [`ShapeError`] for a zero dimension or a kernel larger than the padded input.
    pub fn out_size(&self) -> Result<(usize, usize), ShapeError> {
        for (name, value) in [
            ("batch", self.batch),
            ("height", self.h),
            ("width", self.w),
            ("input channels", self.c_in),
            ("output channels", self.c_out),
            ("kernel", self.k),
            ("stride", self.stride),
        ] {
            if value == 0 {
                return Err(ShapeError::Zero(name));
            }
        }
        let along = |name, size: usize| {
            if !padded_fits(size, self.pad) {
                return Err(ShapeError::TooLarge(name));
            }
            let padded = size + 2 * self.pad;
            if self.k > padded {
                return Err(ShapeError::KernelTooLarge(name));
            }
            Ok((padded - self.k) / self.stride + 1)
        };
        Ok((along("height", self.h)?, along("width", self.w)?))
    }

    /// Elements of the dense output, `batch * oh * ow * c_out`.
    ///
    /// # Errors
    ///
    /// [`ShapeError`] as [`Self::out_size`].
    pub fn output_len(&self) -> Result<usize, ShapeError> {
        let (oh, ow) = self.out_size()?;
        Ok(self.batch * oh * ow * self.c_out)
    }
}

/// A 2-D convolution's operand: an NHWC input of `batch` images of `h * w` pixels and `c` channels
/// read through a `kh * kw` kernel.
///
/// The output of `elementwise_im2col_*` is `batch * oh * ow` rows of `kh * kw * c` columns, tap-major.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Im2colShape {
    /// Images in the batch.
    pub batch: usize,
    /// Input height.
    pub h: usize,
    /// Input width.
    pub w: usize,
    /// Input channels.
    pub c: usize,
    /// Kernel height and width.
    pub kernel: (usize, usize),
    /// Stride along height and width.
    pub stride: (usize, usize),
    /// Zero padding on each side along height and width.
    pub pad: (usize, usize),
    /// Dilation along height and width.
    pub dilation: (usize, usize),
}

impl Im2colShape {
    /// The output height and width: `floor((size + 2 * pad - dilation * (kernel - 1) - 1) / stride) + 1`.
    ///
    /// # Errors
    ///
    /// [`ShapeError`] for a zero dimension, stride or dilation, or a kernel larger than the padded input.
    pub fn out_size(&self) -> Result<(usize, usize), ShapeError> {
        for (name, value) in [
            ("batch", self.batch),
            ("height", self.h),
            ("width", self.w),
            ("channels", self.c),
            ("kernel height", self.kernel.0),
            ("kernel width", self.kernel.1),
        ] {
            if value == 0 {
                return Err(ShapeError::Zero(name));
            }
        }
        for (name, (along_h, along_w)) in [("stride", self.stride), ("dilation", self.dilation)] {
            if along_h == 0 || along_w == 0 {
                return Err(ShapeError::Zero(name));
            }
        }
        let along =
            |name, size: usize, kernel: usize, pad: usize, stride: usize, dilation: usize| {
                if !padded_fits(size, pad) {
                    return Err(ShapeError::TooLarge(name));
                }
                let reach = dilation * (kernel - 1) + 1;
                let padded = size + 2 * pad;
                if reach > padded {
                    return Err(ShapeError::KernelTooLarge(name));
                }
                Ok((padded - reach) / stride + 1)
            };
        Ok((
            along(
                "height",
                self.h,
                self.kernel.0,
                self.pad.0,
                self.stride.0,
                self.dilation.0,
            )?,
            along(
                "width",
                self.w,
                self.kernel.1,
                self.pad.1,
                self.stride.1,
                self.dilation.1,
            )?,
        ))
    }

    /// Elements of the input.
    ///
    /// # Errors
    ///
    /// [`ShapeError`] as [`Self::out_size`].
    pub fn input_len(&self) -> Result<usize, ShapeError> {
        self.out_size()?;
        Ok(self.batch * self.h * self.w * self.c)
    }

    /// Elements of the im2col matrix.
    ///
    /// # Errors
    ///
    /// [`ShapeError`] as [`Self::out_size`].
    pub fn output_len(&self) -> Result<usize, ShapeError> {
        let (oh, ow) = self.out_size()?;
        Ok(self.batch * oh * ow * self.kernel.0 * self.kernel.1 * self.c)
    }
}

/// Geometry shared by the pool, upsample and DFL kernels: images of `h * w` pixels of `c`
/// channels read and written through views.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MapShape {
    /// Images in the batch.
    pub batch: usize,
    /// Input height.
    pub h: usize,
    /// Input width.
    pub w: usize,
    /// Channels of the view.
    pub c: usize,
}

impl MapShape {
    /// Whether a kernel that reads this map through taps up to `pad` positions past each edge (the
    /// 5 x 5 pool: `pad` 2) stays inside the kernels' 32-bit coordinates.
    ///
    /// # Errors
    ///
    /// [`ShapeError::TooLarge`] when a side plus `2 * pad` passes [`MAX_PADDED_SIDE`].
    pub fn check_reach(&self, pad: usize) -> Result<(), ShapeError> {
        for (name, size) in [("height", self.h), ("width", self.w)] {
            if !padded_fits(size, pad) {
                return Err(ShapeError::TooLarge(name));
            }
        }
        Ok(())
    }

    /// The output height and width of the max-blur pool: a 2 x 2 max pool at stride 1 and a 3 x 3
    /// blur at stride 2, each padded by one at the end, so `(size - 2) / 2 + 1` along each side.
    ///
    /// # Errors
    ///
    /// [`ShapeError`] for a zero dimension or a map under two pixels a side.
    pub fn max_blur_size(&self) -> Result<(usize, usize), ShapeError> {
        for (name, value) in [
            ("batch", self.batch),
            ("height", self.h),
            ("width", self.w),
            ("channels", self.c),
        ] {
            if value == 0 {
                return Err(ShapeError::Zero(name));
            }
        }
        if self.h < 2 {
            return Err(ShapeError::KernelTooLarge("height"));
        }
        if self.w < 2 {
            return Err(ShapeError::KernelTooLarge("width"));
        }
        Ok(((self.h - 2) / 2 + 1, (self.w - 2) / 2 + 1))
    }
}

/// What a pooling window takes of the positions it covers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum WindowMode {
    /// The largest; a NaN is kept. A position past the end of the map is skipped.
    Max,
    /// The mean over the positions inside the map (`count_include_pad = 0`).
    Mean,
}

impl WindowMode {
    /// The kernel's `mode` code.
    pub const fn code(self) -> u32 {
        match self {
            Self::Max => 0,
            Self::Mean => 1,
        }
    }
}

/// The geometry of a window pool (`conv_window_f32`): a `window` moved by `stride` over images of
/// `h * w` pixels of `c` channels, which may reach `pad_end` positions past the last row and
/// column. A window of 1 x 1 is a strided pick.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WindowShape {
    /// Images in the batch.
    pub batch: usize,
    /// Input height.
    pub h: usize,
    /// Input width.
    pub w: usize,
    /// Channels of the view.
    pub c: usize,
    /// Window height and width.
    pub window: (usize, usize),
    /// Stride down and across.
    pub stride: (usize, usize),
    /// Positions the last windows may reach past the end, down and across; each below the window
    /// side, so no window is empty.
    pub pad_end: (usize, usize),
}

impl WindowShape {
    /// The output height and width: `(size + pad_end - window) / stride + 1` along each side.
    ///
    /// # Errors
    ///
    /// [`ShapeError`] for a zero dimension, window or stride, a pad that leaves a window empty, or
    /// a window larger than the padded map.
    pub fn out_size(&self) -> Result<(usize, usize), ShapeError> {
        for (name, value) in [
            ("batch", self.batch),
            ("height", self.h),
            ("width", self.w),
            ("channels", self.c),
            ("window height", self.window.0),
            ("window width", self.window.1),
            ("stride down", self.stride.0),
            ("stride across", self.stride.1),
        ] {
            if value == 0 {
                return Err(ShapeError::Zero(name));
            }
        }
        if self.pad_end.0 >= self.window.0 || self.pad_end.1 >= self.window.1 {
            return Err(ShapeError::KernelTooLarge("end padding"));
        }
        let along = |size: usize, pad: usize, window: usize, stride: usize, name| {
            (size + pad)
                .checked_sub(window)
                .map(|v| v / stride + 1)
                .ok_or(ShapeError::KernelTooLarge(name))
        };
        Ok((
            along(
                self.h,
                self.pad_end.0,
                self.window.0,
                self.stride.0,
                "height",
            )?,
            along(
                self.w,
                self.pad_end.1,
                self.window.1,
                self.stride.1,
                "width",
            )?,
        ))
    }
}

/// The shape of an attention launch: `tokens = h * w` per image.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AttnShape {
    /// Images in the batch.
    pub batch: usize,
    /// Tokens per image.
    pub tokens: usize,
    /// Heads.
    pub heads: usize,
    /// Channels of a query or key per head.
    pub key_dim: usize,
    /// Channels of a value per head.
    pub head_dim: usize,
    /// The query scale, `key_dim^-0.5` as the module computes it.
    pub scale: f32,
}

/// The three feature levels of the decode: width, first anchor index and stride of each.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Levels {
    /// Feature-map widths of P3, P4 and P5.
    pub widths: [usize; 3],
    /// Index of the first anchor of each level.
    pub offsets: [usize; 3],
    /// The stride of each level, in input pixels.
    pub strides: [f32; 3],
}

/// The feature levels of a decode that reads three, or four with P6: the anchor decode of the original `YOLOv5` head
/// and the box decode of the axis-aligned heads. Width, first pixel and stride of each; entries past `count` are unused.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AnchorLevels {
    /// How many levels are live (at most four).
    pub count: usize,
    /// Feature-map widths.
    pub widths: [usize; 4],
    /// Index of the first pixel of each level.
    pub offsets: [usize; 4],
    /// The stride of each level, in input pixels.
    pub strides: [f32; 4],
}

/// What the angle branch of an oriented-box head outputs: Ultralytics 8.4.220 `OBB.forward_head`
/// (YOLO11) shifts a sigmoid into `[-pi/4, 3pi/4]`, `OBB26.forward_head` (YOLO26) keeps the raw value.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AngleForm {
    /// `(sigmoid(a) - 0.25) * pi`.
    SigmoidShifted,
    /// `a`.
    Raw,
}

impl AngleForm {
    /// The kernel's code for the form (`FORM_*` in `obb/decode.rs` of the device crate).
    #[must_use]
    pub const fn code(self) -> u32 {
        match self {
            Self::SigmoidShifted => 0,
            Self::Raw => 1,
        }
    }
}

/// What the suppression is told: the score floor, the `IoU` threshold and whether classes share one
/// set of boxes (`agnostic`) or are offset per class first (the rotated NMS by `reference::obb::CLASS_OFFSET`
/// pixels, the axis-aligned one by `class * multiplier` of [`Scaling`]).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Suppress {
    /// Candidates score strictly above this.
    pub conf: f32,
    /// A later box is dropped when an earlier one overlaps it above this.
    pub iou: f32,
    /// No class offset.
    pub agnostic: bool,
}

/// What the axis-aligned suppression of one image runs with: the [`Suppress`] rule and the most rows it
/// keeps. A program holds the model's own values; a call may give its own per image, which reach the
/// kernel through a small device buffer written before the replay (CUDA C++ Programming Guide, "CUDA
/// Graphs": a replay reuses the kernel arguments of its capture, a buffer's contents are free to change).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SuppressParams {
    /// The score floor, the overlap threshold and the class rule.
    pub rule: Suppress,
    /// Rows kept at most, `1..`; a value past the program's rows keeps all of them.
    pub max_det: u32,
}

impl SuppressParams {
    /// Words one image takes in the kernel's parameter buffer: `conf`, `iou`, `agnostic` (0 or 1),
    /// `max_det`, all `f32` (`max_det` is exact below 2^24).
    pub const WORDS: usize = 4;

    /// The most images one parameter buffer holds.
    pub const MAX_IMAGES: usize = 256;

    /// The four words of the kernel's buffer.
    #[must_use]
    pub fn words(&self) -> [f32; Self::WORDS] {
        [
            self.rule.conf,
            self.rule.iou,
            f32::from(u8::from(self.rule.agnostic)),
            self.max_det as f32,
        ]
    }

    /// Whether the values mean something: a floor and a threshold within 0 to 1 (NaN is not) and at
    /// least one row kept.
    ///
    /// # Errors
    ///
    /// The first value outside its bounds, named.
    pub fn check(&self) -> Result<(), String> {
        let fraction = |v: f32| (0.0..=1.0).contains(&v);
        if !fraction(self.rule.conf) {
            return Err(format!("conf {} is not within 0 to 1", self.rule.conf));
        }
        if !fraction(self.rule.iou) {
            return Err(format!("iou {} is not within 0 to 1", self.rule.iou));
        }
        if self.max_det == 0 || self.max_det >= 1 << 24 {
            return Err(format!("max_det {} is not within 1 to 2^24", self.max_det));
        }
        Ok(())
    }
}

/// How Ultralytics' `NMSModel` scales a box for the suppression (`engine/exporter.py`): `multiplier * (box / size)`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Scaling {
    /// `1 / max(classes, 1)`, as Python's double rounded to FP32.
    pub multiplier: f32,
    /// The longer side of the network input, in pixels.
    pub size: f32,
}

impl Scaling {
    /// The scaling of a model of `classes` classes over an input of `input_hw`.
    #[must_use]
    pub fn of(classes: usize, input_hw: (usize, usize)) -> Self {
        Self {
            multiplier: (1.0 / classes.max(1) as f64) as f32,
            size: input_hw.0.max(input_hw.1) as f32,
        }
    }
}

/// How a pose head's raw keypoint values become pixels: Ultralytics 8.4.220 `Pose.kpts_decode` (YOLO11)
/// is `(raw * 2 + (anchor - 0.5)) * stride`, `Pose26.kpts_decode` (YOLO26) `(raw + anchor) * stride`,
/// the anchor at the cell centre; a third value per keypoint is a sigmoid either way.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum KeypointForm {
    /// `(raw * 2 + (anchor - 0.5)) * stride`.
    Scaled,
    /// `(raw + anchor) * stride`.
    Plain,
}

impl KeypointForm {
    /// The kernel's code for the form (`FORM_*` in `yolo/kpts.rs` of the device crate).
    #[must_use]
    pub const fn code(self) -> u32 {
        match self {
            Self::Scaled => 0,
            Self::Plain => 1,
        }
    }
}

/// The shape of a rotary-embedding launch: `heads` heads of `head_dim` channels of `tokens`
/// tokens of `batch` images, rotated in place.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RopeShape {
    /// Images in the batch.
    pub batch: usize,
    /// Tokens per image.
    pub tokens: usize,
    /// Heads rotated (queries and keys count as separate heads).
    pub heads: usize,
    /// Channels per head, even: the pairs are `(j, j + head_dim / 2)`.
    pub head_dim: usize,
}

/// The shape of an attention launch with separate query, key and value views.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SdpaShape {
    /// Images in the batch.
    pub batch: usize,
    /// Query tokens per image.
    pub lq: usize,
    /// Key and value tokens per image.
    pub lk: usize,
    /// Heads.
    pub heads: usize,
    /// Channels per head, 1 to 128.
    pub head_dim: usize,
    /// The score scale, `head_dim^-0.5` as the model computes it.
    pub scale: f32,
    /// Query `i` sees the keys `0..=i` only (`is_causal=True`); needs `lq == lk`.
    pub causal: bool,
}

/// The shape of a row-table launch: the first `rows` tokens of `batch` images, `c` channels.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RowsShape {
    /// Images in the batch.
    pub batch: usize,
    /// Tokens covered per image.
    pub rows: usize,
    /// Channels.
    pub c: usize,
}

/// The shape of a linear-layer launch: `batch` images of `rows` tokens through a layer of `k`
/// inputs and `n` outputs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LinearShape {
    /// Images in the batch.
    pub batch: usize,
    /// Tokens per image.
    pub rows: usize,
    /// Inputs per token (the reduction length).
    pub k: usize,
    /// Outputs per token.
    pub n: usize,
}

/// The shape of an embedding-gather launch: `batch` rows of `tokens` ids into `width`-channel
/// tokens, from a table of `vocab` rows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GatherShape {
    /// Rows of ids in the batch.
    pub batch: usize,
    /// Ids per row.
    pub tokens: usize,
    /// Channels of an embedding.
    pub width: usize,
    /// Rows of the table.
    pub vocab: usize,
}

/// The shape of an end-of-text pooling launch: the row at the first largest of `tokens` ids of
/// each of `batch` images, `c` channels.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EotShape {
    /// Images in the batch.
    pub batch: usize,
    /// Ids (and token rows) per image.
    pub tokens: usize,
    /// Channels of a token.
    pub c: usize,
}
