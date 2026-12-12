//! Launchers of the `convmma` area (card P2.3, kernels K1 and K7): the FP16 tensor-core
//! convolution, the two forms of position-sensitive attention and the value transpose. Host
//! references and emulations: [`crate::reference::convmma`]; device code:
//! `engine/kernels/op-nn-kernels/src/convmma/`.
//!
//! The kernels need `mma.sync` and `cp.async` (compute capability 8.0 and newer): [`ConvMma::load`]
//! refuses a card whose loaded variant is the `sm_75` one, whose kernels trap, with a typed error;
//! there is no fallback to another path. Every launcher checks every view against the shape
//! first, because the kernels index unchecked, and the 16-byte alignment the `cp.async` copies
//! need (strides and offsets in multiples of 8 elements).

use cudakit::cudarc::driver::sys::CUfunction_attribute_enum;
use cudakit::cudarc::driver::{
    CudaFunction, CudaStream, CudaView, CudaViewMut, LaunchConfig, PushKernelArg,
};
use cudakit::{Error, PtxTier};

use super::conv::{check_holds, view_len};
use super::launch::{u32_of, unsupported};
use super::norm::Norm;
use super::{NnKernels, NnRuntime};
use crate::shape::{Activation, AttnShape, ConvShape, Layout, MapShape};

/// A block tile of the convolution kernel: one entry point each. Every tile walks `K` in steps of
/// 32 through a `cp.async` pipeline of [`Tile::stages`] stages.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Tile {
    /// 128 x 256, a 2 x 4 warp grid of 64 x 64 warp tiles.
    T128x256,
    /// 128 x 128, a 2 x 2 warp grid of 64 x 64 warp tiles.
    T128x128,
    /// 128 x 64, a 2 x 2 warp grid of 64 x 32 warp tiles.
    T128x64,
    /// 64 x 128, a 2 x 4 warp grid.
    T64x128,
    /// 64 x 64, a 2 x 4 warp grid.
    T64x64W8,
    /// 64 x 64, a 2 x 2 warp grid.
    T64x64W4,
    /// 64 x 32, a 2 x 2 warp grid.
    T64x32,
    /// 32 x 32, a 2 x 2 warp grid.
    T32x32,
}

impl Tile {
    /// Every tile, in entry order.
    pub const ALL: [Self; 8] = [
        Self::T128x256,
        Self::T128x128,
        Self::T128x64,
        Self::T64x128,
        Self::T64x64W8,
        Self::T64x64W4,
        Self::T64x32,
        Self::T32x32,
    ];

    /// Output pixels per block.
    #[must_use]
    pub const fn bm(self) -> usize {
        match self {
            Self::T128x256 | Self::T128x128 | Self::T128x64 => 128,
            Self::T32x32 => 32,
            _ => 64,
        }
    }

    /// Output channels per block.
    #[must_use]
    pub const fn bn(self) -> usize {
        match self {
            Self::T128x256 => 256,
            Self::T128x128 | Self::T64x128 => 128,
            Self::T128x64 | Self::T64x64W8 | Self::T64x64W4 => 64,
            Self::T64x32 | Self::T32x32 => 32,
        }
    }

    /// Threads per block: the warp grid times 32.
    #[must_use]
    pub const fn threads(self) -> usize {
        match self {
            Self::T128x256 | Self::T64x128 | Self::T64x64W8 => 256,
            _ => 128,
        }
    }

    /// `cp.async` stages of the tile's pipeline: 4 for the 128-row tiles, 3 for the others (the stage
    /// count of each `tile_entry!` line of the device source; `tests/kernel_abi.rs` keeps them equal).
    #[must_use]
    pub const fn stages(self) -> usize {
        match self {
            Self::T128x256 | Self::T128x128 | Self::T128x64 => 4,
            _ => 3,
        }
    }

    /// Dynamic shared memory of a block, in bytes (`stages * (bm + bn) * 32` halves).
    #[must_use]
    pub const fn shared_bytes(self) -> usize {
        self.stages() * (self.bm() + self.bn()) * BK * 2
    }

    /// The entry point this tile launches.
    #[must_use]
    pub const fn entry(self) -> &'static str {
        match self {
            Self::T128x256 => "convmma_f16_t128x256",
            Self::T128x128 => "convmma_f16_t128x128",
            Self::T128x64 => "convmma_f16_t128x64",
            Self::T64x128 => "convmma_f16_t64x128",
            Self::T64x64W8 => "convmma_f16_t64x64w8",
            Self::T64x64W4 => "convmma_f16_t64x64w4",
            Self::T64x32 => "convmma_f16_t64x32",
            Self::T32x32 => "convmma_f16_t32x32",
        }
    }

    /// The tile of an entry point name.
    #[must_use]
    pub fn from_entry(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|t| t.entry() == name)
    }
}

/// `K` elements per stage (`convmma::BK`).
pub const BK: usize = 32;
/// The `act` code of the per-channel `PReLU` epilogue (`convmma::ACT_PRELU`; the codes 0 to 5 are
/// [`Activation::code`]'s).
pub const ACT_PRELU: u32 = 6;
/// Warps of the fused attention block (`ATTN_WARPS`).
pub const ATTN_WARPS: usize = 4;
/// Query and key channels per head of the fused kernel (`ATTN_KEY_DIM`).
pub const ATTN_KEY_DIM: usize = 32;
/// Value channels per head of the fused kernel (`ATTN_HEAD_DIM`).
pub const ATTN_HEAD_DIM: usize = 64;
/// Keys per tile of the fused kernel (`ATTN_KEY_TILE`).
pub const ATTN_KEY_TILE: usize = 64;
/// Threads per block of the value transpose.
const VTRANS_THREADS: u32 = 256;

/// Dynamic shared memory of the fused attention block (`attn_shared_bytes`).
#[must_use]
pub const fn attn_shared_bytes() -> usize {
    let q = 16 * ATTN_WARPS * (ATTN_KEY_DIM + 8);
    let k = 2 * ATTN_KEY_TILE * (ATTN_KEY_DIM + 8);
    let v = 2 * ATTN_KEY_TILE * (ATTN_HEAD_DIM + 8);
    (q + k + v) * 2
}

/// The entry points the host looks up in this area.
pub const ENTRIES: &[&str] = &[
    "convmma_f16_t128x256",
    "convmma_f16_t128x128",
    "convmma_f16_t128x64",
    "convmma_f16_t64x128",
    "convmma_f16_t64x64w8",
    "convmma_f16_t64x64w4",
    "convmma_f16_t64x32",
    "convmma_f16_t32x32",
    "convmma_attn_f16",
    "convmma_vtrans_f16",
    "convmma_first_u8_f16",
    "convmma_dw_f16",
    "convmma_maxpool5_f16",
    "convmma_upsample2_f16",
    "convmma_maxblur_f16",
    "convmma_prelu_f16",
    "convmma_dwpair_f16",
    "convmma_se_gate_f16",
    "convmma_cast_f16_f32",
    "convmma_cast_f32_f16",
];

/// The parameter list every tile entry shares (`tests/kernel_abi.rs` compares it with the device
/// source).
pub const TILE_ABI: &str = "x: &[u16], wt: &[u16], bias: &[f32], slope: &[f32], res: &[u16], \
     y: DisjointSlice<u16>, \
     batch: u32, h: u32, w: u32, c_in: u32, wc: u32, oh: u32, ow: u32, c_out: u32, k: u32, \
     stride: u32, pad: u32, src_pix: u32, src_img: u32, src_z: u32, w_stride: u32, w_z: u32, \
     dst_pix: u32, dst_img: u32, dst_z: u32, res_pix: u32, res_img: u32, act: u32, has_res: u32, \
     alpha: f32";

/// The other kernels' parameter lists.
pub const ABI: &[(&str, &str)] = &[
    (
        "convmma_se_gate_f16",
        "x: &[u16], w1: &[u16], b1: &[f32], w2: &[u16], b2: &[f32], gate: DisjointSlice<u16>, \
         pixels: u32, c: u32, se: u32, wc1: u32, wc2: u32, src_pix: u32, src_img: u32, \
         gate_img: u32",
    ),
    (
        "convmma_attn_f16",
        "qkv: &[u16], ctx: DisjointSlice<u16>, v_out: DisjointSlice<u16>, n: u32, scale: f32, \
         qkv_pix: u32, qkv_img: u32, ctx_pix: u32, ctx_img: u32, v_pix: u32, v_img: u32",
    ),
    (
        "convmma_vtrans_f16",
        "qkv: &[u16], vt: DisjointSlice<u16>, v_out: DisjointSlice<u16>, batch: u32, n: u32, \
         heads: u32, key_dim: u32, head_dim: u32, qkv_pix: u32, qkv_img: u32, v_pix: u32, \
         v_img: u32",
    ),
];

/// Threads per block of the squeeze-excite gate (`se_gate::SE_THREADS`, the global pool's own).
pub const SE_THREADS: usize = 256;

/// Dynamic shared memory of the squeeze-excite gate's block, in bytes (`se_gate::se_shared_bytes`): the
/// pool's group sums, then the pooled and the hidden vectors as FP16 padded to whole `k16` slices.
#[must_use]
pub const fn se_shared_bytes(wc1: usize, wc2: usize) -> usize {
    SE_THREADS * 4 + (wc1.next_multiple_of(16) + wc2.next_multiple_of(16)) * 2
}

/// A view of an FP16 NHWC buffer: the slice from the view's first channel and row and its strides.
#[derive(Debug, Clone, Copy)]
pub struct Operand<'a> {
    /// Device elements (FP16 bits) from the view's first channel and row on.
    pub data: &'a CudaView<'a, u16>,
    /// Its strides.
    pub layout: Layout,
}

/// One 1 x 1 convolution of the squeeze-excite gate: FP16 weights `[rows][wc]` and an FP32 bias.
#[derive(Debug, Clone, Copy)]
pub struct GateConv<'a> {
    /// The weights, rows `wc` apart.
    pub weight: &'a CudaView<'a, u16>,
    /// The weights' input-channel stride: a multiple of 8, at least the input channels.
    pub wc: usize,
    /// One FP32 bias per output channel.
    pub bias: &'a CudaView<'a, f32>,
}

/// A squeeze-excite gate: the mean of each image's pixels per channel, a 1 x 1 convolution to `se`
/// channels with `ReLU`, and a 1 x 1 convolution back to the map's channels with the hard sigmoid.
#[derive(Debug, Clone, Copy)]
pub struct SeGateArgs<'a> {
    /// The map: `batch` images of `h * w` pixels of `c` channels.
    pub shape: MapShape,
    /// The map's view.
    pub src: Operand<'a>,
    /// The squeeze: `c` input channels, `se` output channels.
    pub squeeze: GateConv<'a>,
    /// The hidden channels (a multiple of 8).
    pub se: usize,
    /// The excite: `se` input channels, `c` output channels.
    pub excite: GateConv<'a>,
}

/// The geometry of one launch: a convolution (`groups == 1`), or one of the attention's two
/// products over the groups of heads.
#[derive(Debug, Clone, Copy)]
pub struct Geometry {
    /// The convolution; its `batch` images are folded into `M`.
    pub shape: ConvShape,
    /// The weights' input-channel stride: a multiple of 8, at least `c_in`.
    pub wc: usize,
    /// Elements between two weight rows (`k * k * wc` for a plain convolution).
    pub w_stride: usize,
    /// Elements between the inputs of two groups.
    pub src_z: usize,
    /// Elements between the weight matrices of two groups.
    pub w_z: usize,
    /// Elements between the outputs of two groups.
    pub dst_z: usize,
    /// Groups (`gridDim.z`).
    pub groups: usize,
}

/// What the convolution reads beyond its geometry.
#[derive(Debug, Clone, Copy)]
pub struct ConvArgs<'a> {
    /// The geometry.
    pub geometry: Geometry,
    /// The input view.
    pub src: Operand<'a>,
    /// FP16 weights `[row][k]`, rows `w_stride` apart.
    pub weight: &'a CudaView<'a, u16>,
    /// One FP32 bias per output channel.
    pub bias: &'a CudaView<'a, f32>,
    /// The activation after the bias.
    pub act: Activation,
    /// Scales the accumulator before the bias.
    pub alpha: f32,
    /// A residual added after the activation (one group only).
    pub residual: Option<Operand<'a>>,
    /// One FP32 `PReLU` slope per output channel, applied to the result rounded to FP16: the
    /// convolution and the separate `PReLU` layer in one launch, with the same bytes. Needs
    /// [`Activation::None`], no residual and one group.
    pub slope: Option<&'a CudaView<'a, f32>>,
}

/// The `convmma` kernels, loaded for one device.
#[derive(Debug)]
pub struct ConvMma {
    tiles: Vec<(Tile, CudaFunction)>,
    attn: CudaFunction,
    vtrans: CudaFunction,
    se_gate: CudaFunction,
}

/// Dynamic shared memory a block may use without an opt-in, in bytes (CUDA C++ Programming Guide,
/// "Shared Memory": more than 48 KiB needs `cudaFuncAttributeMaxDynamicSharedMemorySize`).
const SHARED_WITHOUT_OPT_IN: usize = 48 * 1024;

/// Lets `function` launch with `bytes` of dynamic shared memory: the driver call behind
/// `cudaFuncSetAttribute(.., cudaFuncAttributeMaxDynamicSharedMemorySize, ..)` (`cuFuncSetAttribute`
/// with `CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES`), made once at load for the tiles above 48 KiB.
/// A card whose per-block limit is below `bytes` refuses it here, at load, not at the first launch.
fn allow_shared(function: &CudaFunction, bytes: usize) -> Result<(), Error> {
    if bytes <= SHARED_WITHOUT_OPT_IN {
        return Ok(());
    }
    let value = i32::try_from(bytes)
        .map_err(|_| unsupported("convmma", "a tile's shared memory does not fit an i32"))?;
    function.set_attribute(
        CUfunction_attribute_enum::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
        value,
    )?;
    Ok(())
}

/// Why an alignment or shape is refused before a launch.
fn aligned(context: &'static str, what: &str, value: usize) -> Result<(), Error> {
    if value.is_multiple_of(8) {
        Ok(())
    } else {
        Err(unsupported(
            context,
            format!("{what} is {value}, not a multiple of 8 elements (16-byte `cp.async` copies)"),
        ))
    }
}

/// Checks a convolution launch against its geometry and views; the residual operand to push (the
/// input stands in, never read, when there is none) and the kernel's `has_res` flag.
fn check_conv<'a>(
    args: &ConvArgs<'a>,
    (dst_len, dst_layout): (usize, Layout),
) -> Result<(Operand<'a>, usize), Error> {
    let context = "convmma";
    let (g, s) = (&args.geometry, &args.geometry.shape);
    let (oh, ow) = s.out_size().map_err(|e| unsupported(context, e))?;
    let k_total = s.k * s.k * g.wc;
    if g.wc < s.c_in || g.groups == 0 || g.wc == 0 {
        return Err(unsupported(
            context,
            "the weight channel stride is below c_in, or there is no group",
        ));
    }
    if g.w_stride < k_total {
        return Err(unsupported(context, "the weight row stride is below K"));
    }
    if args.residual.is_some() && g.groups != 1 {
        return Err(unsupported(context, "a residual needs a single group"));
    }
    if let Some(slope) = args.slope {
        if args.act != Activation::None || args.residual.is_some() || g.groups != 1 {
            return Err(unsupported(
                context,
                "a PReLU slope needs no activation, no residual and a single group",
            ));
        }
        check_holds(context, s.c_out, slope.len())?;
    }
    for (what, value) in [
        ("c_in", s.c_in),
        ("wc", g.wc),
        ("the input pixel stride", args.src.layout.pix),
        ("the input image stride", args.src.layout.img),
        ("the input group stride", g.src_z),
        ("the weight row stride", g.w_stride),
    ] {
        aligned(context, what, value)?;
    }
    let rows = (s.c_out - 1) * g.w_stride + g.w_z * (g.groups - 1) + k_total;
    let src_need = (g.groups - 1) * g.src_z + view_len(args.src.layout, s.batch, s.h * s.w, s.c_in);
    check_holds(context, src_need, args.src.data.len())?;
    check_holds(context, rows, args.weight.len())?;
    check_holds(context, s.c_out, args.bias.len())?;
    check_holds(
        context,
        (g.groups - 1) * g.dst_z + view_len(dst_layout, s.batch, oh * ow, s.c_out),
        dst_len,
    )?;
    let (res, has_res) = match args.residual {
        Some(r) => {
            check_holds(
                context,
                view_len(r.layout, s.batch, oh * ow, s.c_out),
                r.data.len(),
            )?;
            (r, 1usize)
        }
        // Never read when `has_res` is 0; the input stands in.
        None => (args.src, 0),
    };
    Ok((res, has_res))
}

/// The scores product of arm A for one image: the queries are the input rows, the keys the weight
/// rows (`qkv_pix` apart, read in place), one group per head.
fn scores_geometry(shape: &AttnShape, qkv_pix: usize) -> Geometry {
    let span = 2 * shape.key_dim + shape.head_dim;
    let n = shape.tokens;
    Geometry {
        shape: ConvShape {
            batch: 1,
            h: n,
            w: 1,
            c_in: shape.key_dim,
            c_out: n,
            k: 1,
            stride: 1,
            pad: 0,
        },
        wc: shape.key_dim,
        w_stride: qkv_pix,
        src_z: span,
        w_z: span,
        dst_z: n * n,
        groups: shape.heads,
    }
}

/// The context product of arm A for one image: the probabilities are the input rows, the
/// transposed values the weight rows, written into the head's channels of the context.
fn context_geometry(shape: &AttnShape) -> Geometry {
    let n = shape.tokens;
    Geometry {
        shape: ConvShape {
            batch: 1,
            h: n,
            w: 1,
            c_in: n,
            c_out: shape.head_dim,
            k: 1,
            stride: 1,
            pad: 0,
        },
        wc: n,
        w_stride: n,
        src_z: n * n,
        w_z: shape.head_dim * n,
        dst_z: shape.head_dim,
        groups: shape.heads,
    }
}

impl ConvMma {
    /// Loads the `convmma` area.
    ///
    /// # Errors
    ///
    /// cudakit's error when the area is not compiled in or not built for this device;
    /// [`Error::Unsupported`] when the device runs the `sm_75` variant (no `mma.sync` / `cp.async`
    /// below compute capability 8.0).
    pub fn load(runtime: &NnRuntime) -> Result<Self, Error> {
        let kernels = runtime.load_embedded(NnKernels::Convmma)?;
        if kernels.tier() == PtxTier::Sm75 {
            return Err(unsupported(
                "convmma",
                "the tensor-core kernels need compute capability 8.0 or newer",
            ));
        }
        let tiles = Tile::ALL
            .into_iter()
            .map(|t| {
                let function = kernels.function(t.entry())?;
                allow_shared(&function, t.shared_bytes())?;
                Ok((t, function))
            })
            .collect::<Result<Vec<_>, Error>>()?;
        Ok(Self {
            tiles,
            attn: kernels.function("convmma_attn_f16")?,
            vtrans: kernels.function("convmma_vtrans_f16")?,
            se_gate: kernels.function("convmma_se_gate_f16")?,
        })
    }

    fn tile(&self, tile: Tile) -> &CudaFunction {
        self.tiles
            .iter()
            .find_map(|(t, f)| (*t == tile).then_some(f))
            .unwrap_or_else(|| unreachable!("every tile is loaded"))
    }

    /// `dst = act(alpha * conv(src) + bias) + residual` (`max(.. + residual, 0)` with
    /// `Activation::ReluAfterResidual`), FP16 in and out, FP32 accumulate, written
    /// through `dst_layout` (group `z` at `z * dst_z`).
    ///
    /// # Errors
    ///
    /// [`Error::Unsupported`] for a degenerate shape, `c_in` or a stride or offset that is not a
    /// multiple of 8, a weight stride below the row length or a residual with several groups;
    /// [`Error::BufferLength`] when a view or the weights do not cover what the shape touches; a
    /// launch error.
    pub fn conv(
        &self,
        stream: &CudaStream,
        tile: Tile,
        args: &ConvArgs<'_>,
        (dst, dst_layout): (&mut CudaViewMut<'_, u16>, Layout),
    ) -> Result<(), Error> {
        let context = "convmma";
        let (g, s) = (&args.geometry, &args.geometry.shape);
        let (oh, ow) = s.out_size().map_err(|e| unsupported(context, e))?;
        let (res, has_res) = check_conv(args, (dst.len(), dst_layout))?;
        let scalars = [
            s.batch,
            s.h,
            s.w,
            s.c_in,
            g.wc,
            oh,
            ow,
            s.c_out,
            s.k,
            s.stride,
            s.pad,
            args.src.layout.pix,
            args.src.layout.img,
            g.src_z,
            g.w_stride,
            g.w_z,
            dst_layout.pix,
            dst_layout.img,
            g.dst_z,
            res.layout.pix,
            res.layout.img,
            if args.slope.is_some() {
                ACT_PRELU as usize
            } else {
                args.act.code() as usize
            },
            has_res,
        ];
        let words = scalars
            .iter()
            .map(|v| u32_of(context, *v))
            .collect::<Result<Vec<_>, _>>()?;
        let grid = LaunchConfig {
            grid_dim: (
                u32_of(context, (s.batch * oh * ow).div_ceil(tile.bm()))?,
                u32_of(context, s.c_out.div_ceil(tile.bn()))?,
                u32_of(context, g.groups)?,
            ),
            block_dim: (u32_of(context, tile.threads())?, 1, 1),
            shared_mem_bytes: u32_of(context, tile.shared_bytes())?,
        };
        // Never read without a slope; the bias stands in.
        let slope = args.slope.unwrap_or(args.bias);
        let lens = [
            args.src.data.len() as u64,
            args.weight.len() as u64,
            args.bias.len() as u64,
            slope.len() as u64,
            res.data.len() as u64,
            dst.len() as u64,
        ];
        let mut launch = stream.launch_builder(self.tile(tile));
        launch
            .arg(args.src.data)
            .arg(&lens[0])
            .arg(args.weight)
            .arg(&lens[1])
            .arg(args.bias)
            .arg(&lens[2])
            .arg(slope)
            .arg(&lens[3])
            .arg(res.data)
            .arg(&lens[4])
            .arg(&mut *dst)
            .arg(&lens[5]);
        for word in &words {
            launch.arg(word);
        }
        launch.arg(&args.alpha);
        // SAFETY: the kernel is one of the tile entries of `TILE_ABI`: six slices (pointer,
        // `u64` length) then 23 `u32` in the order of `scalars`, then the `f32` `alpha`. The checks
        // above put every input, weight, bias, slope, residual and output element a block reads or
        // writes inside its slice; the shared memory is `Tile::shared_bytes`; each output element belongs
        // to one thread.
        unsafe { launch.launch(grid) }?;
        Ok(())
    }

    /// A squeeze-excite gate in one launch: `gate[n][ch] = hard_sigmoid(excite(relu(squeeze(mean(src[n])))))`,
    /// the bytes of the global pool launch and the two convolutions that follow it, written as one pixel
    /// of `c` channels per image through `gate_layout`.
    ///
    /// # Errors
    ///
    /// [`Error::Unsupported`] for an empty map, channels or hidden channels that are not multiples of 8,
    /// a weight stride below its input channels or not a multiple of 8, or a block that needs more than
    /// 48 KiB of shared memory; [`Error::BufferLength`] when a view or the weights do not cover what
    /// the shape touches; a launch error.
    pub fn se_gate(
        &self,
        stream: &CudaStream,
        args: &SeGateArgs<'_>,
        (gate, gate_layout): (&mut CudaViewMut<'_, u16>, Layout),
    ) -> Result<(), Error> {
        let context = "se_gate";
        let SeGateArgs {
            shape,
            src,
            squeeze,
            se,
            excite,
        } = *args;
        let MapShape { batch, h, w, c } = shape;
        let pixels = h * w;
        if batch == 0 || pixels == 0 || c == 0 || se == 0 {
            return Err(unsupported(context, "an empty map or no hidden channels"));
        }
        for (what, value) in [
            ("c", c),
            ("se", se),
            ("the squeeze weight stride", squeeze.wc),
            ("the excite weight stride", excite.wc),
        ] {
            aligned(context, what, value)?;
        }
        if squeeze.wc < c || excite.wc < se {
            return Err(unsupported(
                context,
                "a weight stride is below its convolution's input channels",
            ));
        }
        let shared = se_shared_bytes(squeeze.wc, excite.wc);
        if shared > SHARED_WITHOUT_OPT_IN {
            return Err(unsupported(
                context,
                "the block needs more than 48 KiB of shared memory",
            ));
        }
        check_holds(
            context,
            view_len(src.layout, batch, pixels, c),
            src.data.len(),
        )?;
        check_holds(context, se * squeeze.wc, squeeze.weight.len())?;
        check_holds(context, se, squeeze.bias.len())?;
        check_holds(context, c * excite.wc, excite.weight.len())?;
        check_holds(context, c, excite.bias.len())?;
        check_holds(context, view_len(gate_layout, batch, 1, c), gate.len())?;
        let words = [
            pixels,
            c,
            se,
            squeeze.wc,
            excite.wc,
            src.layout.pix,
            src.layout.img,
            gate_layout.img,
        ]
        .iter()
        .map(|v| u32_of(context, *v))
        .collect::<Result<Vec<_>, _>>()?;
        let grid = LaunchConfig {
            grid_dim: (u32_of(context, batch)?, 1, 1),
            block_dim: (u32_of(context, SE_THREADS)?, 1, 1),
            shared_mem_bytes: u32_of(context, shared)?,
        };
        let lens = [
            src.data.len() as u64,
            squeeze.weight.len() as u64,
            squeeze.bias.len() as u64,
            excite.weight.len() as u64,
            excite.bias.len() as u64,
            gate.len() as u64,
        ];
        let mut launch = stream.launch_builder(&self.se_gate);
        launch
            .arg(src.data)
            .arg(&lens[0])
            .arg(squeeze.weight)
            .arg(&lens[1])
            .arg(squeeze.bias)
            .arg(&lens[2])
            .arg(excite.weight)
            .arg(&lens[3])
            .arg(excite.bias)
            .arg(&lens[4])
            .arg(&mut *gate)
            .arg(&lens[5]);
        for word in &words {
            launch.arg(word);
        }
        // SAFETY: the kernel is `convmma_se_gate_f16` of `ABI`: six slices (pointer, `u64` length) then
        // eight `u32` in the order of `words`. The checks above put every map element, weight, bias and
        // gate element a block reads or writes inside its slice; the shared memory is `se_shared_bytes`;
        // a block writes only its own image's gate.
        unsafe { launch.launch(grid) }?;
        Ok(())
    }

    /// Attention arm B: the fused kernel over the `qkv` map of `shape` (key dimension 32, value
    /// dimension 64), context and head-major values written through their layouts.
    ///
    /// # Errors
    ///
    /// [`Error::Unsupported`] for another head shape or strides that are not multiples of 8
    /// (the `qkv` strides) or 2 (the outputs); [`Error::BufferLength`] for a view that is too
    /// short; a launch error.
    pub fn attn_flash(
        &self,
        stream: &CudaStream,
        shape: &AttnShape,
        qkv: Operand<'_>,
        ctx: (&mut CudaViewMut<'_, u16>, Layout),
        v_out: (&mut CudaViewMut<'_, u16>, Layout),
    ) -> Result<(), Error> {
        let context = "attn_flash";
        let AttnShape {
            batch,
            tokens,
            heads,
            key_dim,
            head_dim,
            scale,
        } = *shape;
        if key_dim != ATTN_KEY_DIM || head_dim != ATTN_HEAD_DIM || tokens == 0 || batch == 0 {
            return Err(unsupported(
                context,
                format!(
                    "the fused kernel is built for key_dim {ATTN_KEY_DIM} and head_dim {ATTN_HEAD_DIM}"
                ),
            ));
        }
        aligned(context, "the qkv pixel stride", qkv.layout.pix)?;
        aligned(context, "the qkv image stride", qkv.layout.img)?;
        let span = 2 * key_dim + head_dim;
        check_holds(
            context,
            view_len(qkv.layout, batch, tokens, heads * span),
            qkv.data.len(),
        )?;
        let ((ctx, ctx_layout), (v_out, v_layout)) = (ctx, v_out);
        check_holds(
            context,
            view_len(ctx_layout, batch, tokens, heads * head_dim),
            ctx.len(),
        )?;
        check_holds(
            context,
            view_len(v_layout, batch, tokens, heads * head_dim),
            v_out.len(),
        )?;
        let words = [
            tokens,
            qkv.layout.pix,
            qkv.layout.img,
            ctx_layout.pix,
            ctx_layout.img,
            v_layout.pix,
            v_layout.img,
        ]
        .iter()
        .map(|v| u32_of(context, *v))
        .collect::<Result<Vec<_>, _>>()?;
        let grid = LaunchConfig {
            grid_dim: (
                u32_of(context, tokens.div_ceil(16 * ATTN_WARPS))?,
                u32_of(context, heads)?,
                u32_of(context, batch)?,
            ),
            block_dim: (u32_of(context, 32 * ATTN_WARPS)?, 1, 1),
            shared_mem_bytes: u32_of(context, attn_shared_bytes())?,
        };
        let lens = [qkv.data.len() as u64, ctx.len() as u64, v_out.len() as u64];
        let mut launch = stream.launch_builder(&self.attn);
        launch
            .arg(qkv.data)
            .arg(&lens[0])
            .arg(&mut *ctx)
            .arg(&lens[1])
            .arg(&mut *v_out)
            .arg(&lens[2])
            .arg(&words[0])
            .arg(&scale);
        for word in &words[1..] {
            launch.arg(word);
        }
        // SAFETY: the kernel is `convmma_attn_f16` of `ABI`: three slices (pointer, `u64` length),
        // `n: u32`, `scale: f32`, then six `u32` strides. The views were checked against the shape;
        // the shared memory is `attn_shared_bytes`; a block writes only its own tokens' channels.
        unsafe { launch.launch(grid) }?;
        Ok(())
    }

    /// The value transpose of arm A: `vt[image][head][c][token]` and the head-major `v_out`.
    ///
    /// # Errors
    ///
    /// [`Error::BufferLength`] for a view that is too short; a launch error.
    pub fn vtrans(
        &self,
        stream: &CudaStream,
        shape: &AttnShape,
        qkv: Operand<'_>,
        vt: &mut CudaViewMut<'_, u16>,
        (v_out, v_layout): (&mut CudaViewMut<'_, u16>, Layout),
    ) -> Result<(), Error> {
        let context = "vtrans";
        let AttnShape {
            batch,
            tokens,
            heads,
            key_dim,
            head_dim,
            ..
        } = *shape;
        let span = 2 * key_dim + head_dim;
        check_holds(
            context,
            view_len(qkv.layout, batch, tokens, heads * span),
            qkv.data.len(),
        )?;
        check_holds(context, batch * heads * head_dim * tokens, vt.len())?;
        check_holds(
            context,
            view_len(v_layout, batch, tokens, heads * head_dim),
            v_out.len(),
        )?;
        let count = batch * heads * head_dim * tokens;
        let words = [
            batch,
            tokens,
            heads,
            key_dim,
            head_dim,
            qkv.layout.pix,
            qkv.layout.img,
            v_layout.pix,
            v_layout.img,
        ]
        .iter()
        .map(|v| u32_of(context, *v))
        .collect::<Result<Vec<_>, _>>()?;
        let grid = LaunchConfig {
            grid_dim: (
                u32_of(context, count.div_ceil(VTRANS_THREADS as usize).max(1))?,
                1,
                1,
            ),
            block_dim: (VTRANS_THREADS, 1, 1),
            shared_mem_bytes: 0,
        };
        let lens = [qkv.data.len() as u64, vt.len() as u64, v_out.len() as u64];
        let mut launch = stream.launch_builder(&self.vtrans);
        launch
            .arg(qkv.data)
            .arg(&lens[0])
            .arg(&mut *vt)
            .arg(&lens[1])
            .arg(&mut *v_out)
            .arg(&lens[2]);
        for word in &words {
            launch.arg(word);
        }
        // SAFETY: the kernel is `convmma_vtrans_f16` of `ABI`: three slices then nine `u32`; the
        // views cover every element a thread reads or writes; one thread per output element.
        unsafe { launch.launch(grid) }?;
        Ok(())
    }

    /// Attention arm A, any head shape with `tokens` and `key_dim` multiples of 8: the stride trick
    /// of yolo.cu. Per image the scores are one launch of the convolution over all heads (the
    /// queries are the input rows, the keys the weight rows, both read in place from `qkv`), then
    /// the row softmax of the `norm` area, then `P V` as a second launch with the transposed
    /// values as weights, written into the head's channels of `ctx`. `scratch` is the scores, the probabilities (each `heads * tokens^2`)
    /// and `vt` `batch * heads * head_dim * tokens` values; `zero_bias` holds at least
    /// `max(tokens, head_dim)` zeros.
    ///
    /// # Errors
    ///
    /// As [`Self::conv`], [`Self::vtrans`] and the softmax; [`Error::Unsupported`] when `tokens`
    /// or `key_dim` is not a multiple of 8.
    #[expect(
        clippy::too_many_arguments,
        reason = "the composition's operands: shape, input, two outputs, two scratch buffers, the zero bias and the two tiles"
    )]
    pub fn attn_gemm(
        &self,
        (stream, norm): (&CudaStream, &Norm),
        shape: &AttnShape,
        qkv: Operand<'_>,
        ctx: (&mut CudaViewMut<'_, u16>, Layout),
        v_out: (&mut CudaViewMut<'_, u16>, Layout),
        scratch: (
            &mut CudaViewMut<'_, u16>,
            &mut CudaViewMut<'_, u16>,
            &mut CudaViewMut<'_, u16>,
        ),
        zero_bias: &CudaView<'_, f32>,
        tiles: (Tile, Tile),
    ) -> Result<(), Error> {
        let context = "attn_gemm";
        let AttnShape {
            batch,
            tokens: n,
            heads,
            key_dim: kd,
            head_dim: hd,
            scale,
        } = *shape;
        if !n.is_multiple_of(8) || !kd.is_multiple_of(8) || n == 0 {
            return Err(unsupported(
                context,
                "tokens and key_dim must be multiples of 8",
            ));
        }
        let (scores_buf, p, vt) = scratch;
        let (ctx, ctx_layout) = ctx;
        check_holds(context, heads * n * n, scores_buf.len())?;
        check_holds(context, heads * n * n, p.len())?;
        self.vtrans(stream, shape, qkv, vt, v_out)?;
        for image in 0..batch {
            let q_at = image * qkv.layout.img;
            let q_view = qkv.data.slice(q_at..);
            let k_view = qkv.data.slice(q_at + kd..);
            let scores = ConvArgs {
                geometry: scores_geometry(shape, qkv.layout.pix),
                src: Operand {
                    data: &q_view,
                    layout: Layout {
                        pix: qkv.layout.pix,
                        img: 0,
                    },
                },
                weight: &k_view,
                bias: zero_bias,
                act: Activation::None,
                alpha: scale,
                residual: None,
                slope: None,
            };
            self.conv(
                stream,
                tiles.0,
                &scores,
                (&mut *scores_buf, Layout::dense(n, 1, n)),
            )?;
            norm.softmax::<u16>(stream, &scores_buf.as_view(), n, &mut *p)?;
            let p_view = p.as_view();
            let vt_view = vt.as_view();
            let vt_image = vt_view.slice(image * heads * hd * n..);
            let mut ctx_image = ctx.slice_mut(image * ctx_layout.img..);
            let weighted = ConvArgs {
                geometry: context_geometry(shape),
                src: Operand {
                    data: &p_view,
                    layout: Layout { pix: n, img: 0 },
                },
                weight: &vt_image,
                bias: zero_bias,
                act: Activation::None,
                alpha: 1.0,
                residual: None,
                slope: None,
            };
            self.conv(
                stream,
                tiles.1,
                &weighted,
                (
                    &mut ctx_image,
                    Layout {
                        pix: ctx_layout.pix,
                        img: 0,
                    },
                ),
            )?;
        }
        Ok(())
    }
}
