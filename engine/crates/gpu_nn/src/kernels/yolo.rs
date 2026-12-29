//! Launchers of the `yolo` area: pool, upsample, attention, DFL and the end-to-end head's gather
//! and box rows. Host references and emulations: [`crate::reference::yolo`]; device code:
//! `engine/kernels/op-nn-kernels/src/yolo/`. The two top-k selections of the end-to-end decode
//! are the [`super::norm`] area's.

use cudakit::cudarc::driver::{
    CudaFunction, CudaStream, CudaView, CudaViewMut, LaunchConfig, PushKernelArg,
};
use cudakit::{Error, check_len};

mod nms;
mod task;
pub use nms::{NMS_THREADS, NmsDims, YoloNms};
pub use task::{MaskDims, RowsDims, YoloTask};
#[cfg(any(test, feature = "test-support"))]
pub use task::{MaskGrid, MaskGridDims};

use super::conv::{Operand, check_holds, scalars_of, view_len};
use super::launch::{elements, u32_of, unsupported};
use super::{NnKernels, NnRuntime};
use crate::shape::{AttnShape, Layout, Levels, MapShape, POOL5_PAD};

/// The entry points the host looks up in this area.
pub const ENTRIES: &[&str] = &[
    "yolo_maxpool5_f32",
    "yolo_upsample2_f32",
    "yolo_attn_f32",
    "yolo_dfl_f32",
    "yolo_avgpool_f32",
    "yolo_gather_scores_f32",
    "yolo_decode_rows_f32",
    "yolo_convt2_f32",
    "yolo_rows_extra_f32",
    "yolo_kpts_f32",
    "yolo_mask_logits_f32",
    "yolo_masks_f32",
    "yolo_mask_grid_u8",
    "yolo_boxes_f32",
    "yolo_nms_f32",
    "yolo_rows_nms_f32",
];

/// Each kernel's parameter list in the device source (`tests/kernel_abi.rs` compares them).
pub const ABI: &[(&str, &str)] = &[
    (
        "yolo_maxpool5_f32",
        "src: &[f32], dst: DisjointSlice<f32>, batch: u32, h: u32, width: u32, c: u32, \
         src_pix: u32, src_img: u32, dst_pix: u32, dst_img: u32",
    ),
    (
        "yolo_upsample2_f32",
        "src: &[f32], dst: DisjointSlice<f32>, batch: u32, h: u32, width: u32, c: u32, \
         src_pix: u32, src_img: u32, dst_pix: u32, dst_img: u32",
    ),
    (
        "yolo_dfl_f32",
        "src: &[f32], dst: DisjointSlice<f32>, batch: u32, pixels: u32, reg_max: u32, \
         src_pix: u32, src_img: u32, dst_pix: u32, dst_img: u32",
    ),
    (
        "yolo_avgpool_f32",
        "src: &[f32], dst: DisjointSlice<f32>, batch: u32, pixels: u32, c: u32, src_pix: u32, \
         src_img: u32, dst_img: u32",
    ),
    (
        "yolo_attn_f32",
        "qkv: &[f32], ctx: DisjointSlice<f32>, v_out: DisjointSlice<f32>, n: u32, key_dim: u32, \
         head_dim: u32, scale: f32, qkv_pix: u32, qkv_img: u32, ctx_pix: u32, ctx_img: u32, \
         v_pix: u32, v_img: u32",
    ),
    (
        "yolo_gather_scores_f32",
        "cls: &[f32], sel1: &[u32], cand: DisjointSlice<f32>, batch: u32, anchors: u32, nc: u32, \
         k: u32",
    ),
    (
        "yolo_decode_rows_f32",
        "boxes: &[f32], sel1: &[u32], sel2: &[u32], out: DisjointSlice<f32>, batch: u32, \
         anchors: u32, nc: u32, k: u32, width0: u32, width1: u32, width2: u32, offset1: u32, \
         offset2: u32, stride0: f32, stride1: f32, stride2: f32",
    ),
    (
        "yolo_convt2_f32",
        "src: &[f32], weight: &[f32], bias: &[f32], dst: DisjointSlice<f32>, batch: u32, h: u32, \
         width: u32, c_in: u32, c_out: u32, wc: u32, src_pix: u32, src_img: u32, dst_pix: u32, \
         dst_img: u32",
    ),
    (
        "yolo_rows_extra_f32",
        "rows6: &[f32], sel1: &[u32], sel2: &[u32], extra: &[f32], out: DisjointSlice<f32>, \
         batch: u32, anchors: u32, nc: u32, k: u32, e: u32, out_stride: u32",
    ),
    (
        "yolo_kpts_f32",
        "raw: &[f32], out: DisjointSlice<f32>, batch: u32, anchors: u32, nk: u32, dims: u32, \
         form: u32, width0: u32, width1: u32, width2: u32, offset1: u32, offset2: u32, \
         stride0: f32, stride1: f32, stride2: f32",
    ),
    (
        "yolo_mask_logits_f32",
        "protos: &[f32], rows: &[f32], logits: DisjointSlice<f32>, batch: u32, k: u32, \
         texels: u32, nm: u32, row_stride: u32, proto_pix: u32, proto_img: u32",
    ),
    (
        "yolo_masks_f32",
        "logits: &[f32], rows: &[f32], out: DisjointSlice<u32>, batch: u32, k: u32, mh: u32, \
         mw: u32, out_h: u32, out_w: u32, words: u32, row_stride: u32, word_col: u32",
    ),
    (
        "yolo_mask_grid_u8",
        "protos: &[f32], rows: &[f32], pairs: &[u32], grids: DisjointSlice<u8>, k: u32, mh: u32, \
         mw: u32, input_h: u32, input_w: u32, nm: u32, row_stride: u32, proto_pix: u32, \
         proto_img: u32",
    ),
    (
        "yolo_boxes_f32",
        "dist: &[f32], out: DisjointSlice<f32>, batch: u32, anchors: u32, levels: u32, \
         width0: u32, width1: u32, width2: u32, width3: u32, offset1: u32, offset2: u32, \
         offset3: u32, stride0: f32, stride1: f32, stride2: f32, stride3: f32",
    ),
    (
        "yolo_nms_f32",
        "boxes: &[f32], best: &[f32], class: &[u32], params: &[f32], work: DisjointSlice<f32>, \
         sel: DisjointSlice<u32>, batch: u32, anchors: u32, k: u32, multiplier: f32, size: f32",
    ),
    (
        "yolo_rows_nms_f32",
        "boxes: &[f32], class: &[u32], extra: &[f32], sel: &[u32], out: DisjointSlice<f32>, \
         batch: u32, anchors: u32, k: u32, e: u32, out_stride: u32",
    ),
];

/// Threads per block of the attention kernel: `yolo::ATTN_THREADS` of the device crate.
pub const ATTN_THREADS: u32 = 256;
/// Threads per block of the global average pool: `yolo::avgpool::AVGPOOL_THREADS` of the device crate.
pub const AVGPOOL_THREADS: u32 = 256;
/// Channels one block of the global average pool covers: `yolo::avgpool::AVGPOOL_CHANNELS`.
pub const AVGPOOL_CHANNELS: usize = 32;
/// Most tokens one attention head takes: `yolo::attn::MAX_TOKENS` of the device crate.
pub const MAX_TOKENS: usize = 4096;

/// A destination view: the mutable slice from its first element and its strides.
#[derive(Debug)]
pub struct Target<'a, 'b> {
    /// Device elements from the view's first channel and row on.
    pub data: &'b mut CudaViewMut<'a, f32>,
    /// Its strides.
    pub layout: Layout,
}

/// The `yolo` kernels, loaded for one device.
#[derive(Debug)]
pub struct Yolo {
    maxpool: CudaFunction,
    upsample: CudaFunction,
    attn: CudaFunction,
    dfl: CudaFunction,
    avgpool: CudaFunction,
    gather: CudaFunction,
    rows: CudaFunction,
}

impl Yolo {
    /// Loads the `yolo` area.
    ///
    /// # Errors
    ///
    /// cudakit's error when the area is not compiled in or not built for this device.
    pub fn load(runtime: &NnRuntime) -> Result<Self, Error> {
        let kernels = runtime.load_embedded(NnKernels::Yolo)?;
        Ok(Self {
            maxpool: kernels.function("yolo_maxpool5_f32")?,
            upsample: kernels.function("yolo_upsample2_f32")?,
            attn: kernels.function("yolo_attn_f32")?,
            dfl: kernels.function("yolo_dfl_f32")?,
            avgpool: kernels.function("yolo_avgpool_f32")?,
            gather: kernels.function("yolo_gather_scores_f32")?,
            rows: kernels.function("yolo_decode_rows_f32")?,
        })
    }

    /// The 5x5 max pool, stride 1, padding 2, of a view into a view of the same size.
    ///
    /// # Errors
    ///
    /// [`Error::Unsupported`] for an empty map; [`Error::BufferLength`] when a view does not cover
    /// the map; a launch error.
    pub fn maxpool5(
        &self,
        stream: &CudaStream,
        shape: &MapShape,
        src: Operand<'_>,
        dst: Target<'_, '_>,
    ) -> Result<(), Error> {
        launch_map(
            &self.maxpool,
            "maxpool5",
            stream,
            (shape, (shape.h, shape.w)),
            (src, dst),
        )
    }

    /// Nearest upsample by 2: the output is `2h` by `2w`.
    ///
    /// # Errors
    ///
    /// As [`Self::maxpool5`].
    pub fn upsample2(
        &self,
        stream: &CudaStream,
        shape: &MapShape,
        src: Operand<'_>,
        dst: Target<'_, '_>,
    ) -> Result<(), Error> {
        let out = (2 * shape.h, 2 * shape.w);
        launch_map(
            &self.upsample,
            "upsample2",
            stream,
            (shape, out),
            (src, dst),
        )
    }

    /// The DFL decode: `shape.c` is `4 * reg_max` input channels of each of `h * w` pixels; the
    /// output view has four channels.
    ///
    /// # Errors
    ///
    /// [`Error::Unsupported`] for a channel count that is not `4 * reg_max`; otherwise as
    /// [`Self::maxpool5`].
    pub fn dfl(
        &self,
        stream: &CudaStream,
        shape: &MapShape,
        reg_max: usize,
        (src, dst): (Operand<'_>, Target<'_, '_>),
    ) -> Result<(), Error> {
        let context = "dfl";
        let pixels = shape.h * shape.w;
        if reg_max == 0 || shape.c != 4 * reg_max {
            return Err(unsupported(context, "the channels must be 4 * reg_max"));
        }
        check_holds(
            context,
            view_len(src.layout, shape.batch, pixels, shape.c),
            src.data.len(),
        )?;
        check_holds(
            context,
            view_len(dst.layout, shape.batch, pixels, 4),
            dst.data.len(),
        )?;
        let words = scalars_of(
            context,
            &[
                shape.batch,
                pixels,
                reg_max,
                src.layout.pix,
                src.layout.img,
                dst.layout.pix,
                dst.layout.img,
            ],
        )?;
        let grid = elements(context, shape.batch * pixels * 4)?;
        let lens = [src.data.len() as u64, dst.data.len() as u64];
        let mut launch = stream.launch_builder(&self.dfl);
        launch
            .arg(src.data)
            .arg(&lens[0])
            .arg(&mut *dst.data)
            .arg(&lens[1]);
        for word in &words {
            launch.arg(word);
        }
        // SAFETY: the kernel is `yolo_dfl_f32` of `ABI`: two slices (pointer, `u64` length) then
        // seven `u32` in the order of `words`; both views were checked against the shape; one
        // thread per `(pixel, side)`, each writing its own element.
        unsafe { launch.launch(grid) }?;
        Ok(())
    }

    /// The global average pool: each image's `h * w` pixels of `shape.c` channels become one pixel of
    /// `shape.c` channels (`dst.layout.img` apart; its pixel stride is never read).
    ///
    /// # Errors
    ///
    /// [`Error::Unsupported`] for an empty map; [`Error::BufferLength`] when a view does not cover
    /// the map or the pooled pixels; a launch error.
    pub fn avgpool(
        &self,
        stream: &CudaStream,
        shape: &MapShape,
        src: Operand<'_>,
        dst: Target<'_, '_>,
    ) -> Result<(), Error> {
        let context = "avgpool";
        let MapShape { batch, h, w, c } = *shape;
        let pixels = h * w;
        if batch * pixels * c == 0 {
            return Err(unsupported(context, "empty map"));
        }
        check_holds(
            context,
            view_len(src.layout, batch, pixels, c),
            src.data.len(),
        )?;
        check_holds(context, view_len(dst.layout, batch, 1, c), dst.data.len())?;
        let words = scalars_of(
            context,
            &[
                batch,
                pixels,
                c,
                src.layout.pix,
                src.layout.img,
                dst.layout.img,
            ],
        )?;
        let grid = LaunchConfig {
            grid_dim: (
                u32_of(context, c.div_ceil(AVGPOOL_CHANNELS))?,
                u32_of(context, batch)?,
                1,
            ),
            block_dim: (AVGPOOL_THREADS, 1, 1),
            shared_mem_bytes: 0,
        };
        let lens = [src.data.len() as u64, dst.data.len() as u64];
        let mut launch = stream.launch_builder(&self.avgpool);
        launch
            .arg(src.data)
            .arg(&lens[0])
            .arg(&mut *dst.data)
            .arg(&lens[1]);
        for word in &words {
            launch.arg(word);
        }
        // SAFETY: the kernel is `yolo_avgpool_f32` of `ABI`: two slices (pointer, `u64` length) then
        // six `u32` in the order of `words`; the views were checked to cover the input map and one
        // output pixel per image; one block per `(channel tile, image)`, the first row of threads
        // writing one element each.
        unsafe { launch.launch(grid) }?;
        Ok(())
    }

    /// Attention over `shape.tokens` tokens: `ctx` and `v_out` get `heads * head_dim` channels per
    /// token (see `yolo::attn`).
    ///
    /// # Errors
    ///
    /// [`Error::Unsupported`] for more than [`MAX_TOKENS`] tokens or a head wider than
    /// [`ATTN_THREADS`], or an empty shape; [`Error::BufferLength`] for a view that does not cover
    /// the shape; a launch error.
    pub fn attn(
        &self,
        stream: &CudaStream,
        shape: &AttnShape,
        qkv: Operand<'_>,
        (ctx, v_out): (Target<'_, '_>, Target<'_, '_>),
    ) -> Result<(), Error> {
        let context = "attn";
        let AttnShape {
            batch,
            tokens,
            heads,
            key_dim,
            head_dim,
            scale,
        } = *shape;
        if batch == 0 || tokens == 0 || heads == 0 || key_dim == 0 || head_dim == 0 {
            return Err(unsupported(context, "empty attention shape"));
        }
        if tokens > MAX_TOKENS || head_dim > ATTN_THREADS as usize {
            return Err(unsupported(
                context,
                format!(
                    "{tokens} tokens of {head_dim}-wide heads exceed {MAX_TOKENS} and {ATTN_THREADS}"
                ),
            ));
        }
        let (span, out_c) = (2 * key_dim + head_dim, heads * head_dim);
        check_holds(
            context,
            view_len(qkv.layout, batch, tokens, heads * span),
            qkv.data.len(),
        )?;
        check_holds(
            context,
            view_len(ctx.layout, batch, tokens, out_c),
            ctx.data.len(),
        )?;
        check_holds(
            context,
            view_len(v_out.layout, batch, tokens, out_c),
            v_out.data.len(),
        )?;
        let dims = scalars_of(context, &[tokens, key_dim, head_dim])?;
        let strides = scalars_of(
            context,
            &[
                qkv.layout.pix,
                qkv.layout.img,
                ctx.layout.pix,
                ctx.layout.img,
                v_out.layout.pix,
                v_out.layout.img,
            ],
        )?;
        let grid = LaunchConfig {
            grid_dim: (
                u32_of(context, tokens)?,
                u32_of(context, heads)?,
                u32_of(context, batch)?,
            ),
            block_dim: (ATTN_THREADS, 1, 1),
            shared_mem_bytes: 0,
        };
        let lens = [
            qkv.data.len() as u64,
            ctx.data.len() as u64,
            v_out.data.len() as u64,
        ];
        let mut launch = stream.launch_builder(&self.attn);
        launch
            .arg(qkv.data)
            .arg(&lens[0])
            .arg(&mut *ctx.data)
            .arg(&lens[1])
            .arg(&mut *v_out.data)
            .arg(&lens[2]);
        for word in &dims {
            launch.arg(word);
        }
        launch.arg(&scale);
        for word in &strides {
            launch.arg(word);
        }
        // SAFETY: the kernel is `yolo_attn_f32` of `ABI`: three slices (pointer, `u64` length),
        // `n`, `key_dim`, `head_dim` (`u32`), `scale` (`f32`) and six strides (`u32`), as pushed.
        // The checks above cover every element a block of the `(tokens, heads, batch)` grid reads
        // or writes; `tokens <= MAX_TOKENS` and `head_dim <= ATTN_THREADS` are the kernel's bounds.
        unsafe { launch.launch(grid) }?;
        Ok(())
    }

    /// The candidates of the second selection from the first's `(id, bits)` pairs (`sel1`, `2 * k`
    /// words per image): `cand` is `[batch][k][nc]`.
    ///
    /// # Errors
    ///
    /// [`Error::BufferLength`] for a buffer of the wrong size; [`Error::Unsupported`] for an empty
    /// shape; a launch error.
    pub fn gather_scores(
        &self,
        stream: &CudaStream,
        (cls, sel1): (&CudaView<'_, f32>, &CudaView<'_, u32>),
        cand: &mut CudaViewMut<'_, f32>,
        dims: Decode,
    ) -> Result<(), Error> {
        let context = "gather_scores";
        let Decode {
            batch,
            anchors,
            nc,
            k,
        } = dims;
        if batch * anchors * nc * k == 0 {
            return Err(unsupported(context, "empty decode shape"));
        }
        check_len(context, batch * anchors * nc, cls.len())?;
        check_len(context, 2 * batch * k, sel1.len())?;
        check_len(context, batch * k * nc, cand.len())?;
        let words = scalars_of(context, &[batch, anchors, nc, k])?;
        let grid = elements(context, batch * k * nc)?;
        let lens = [cls.len() as u64, sel1.len() as u64, cand.len() as u64];
        let mut launch = stream.launch_builder(&self.gather);
        launch
            .arg(cls)
            .arg(&lens[0])
            .arg(sel1)
            .arg(&lens[1])
            .arg(&mut *cand)
            .arg(&lens[2]);
        for word in &words {
            launch.arg(word);
        }
        // SAFETY: the kernel is `yolo_gather_scores_f32` of `ABI`: three slices (pointer, `u64`
        // length) and four `u32`; `sel1` holds an anchor index below `anchors` per rank (the
        // first selection ran over exactly `anchors` values per image), `cls` and `cand` are the
        // sizes checked above; one thread per candidate.
        unsafe { launch.launch(grid) }?;
        Ok(())
    }

    /// The output rows `[x1, y1, x2, y2, score, class]`, `out` being `[batch][k][6]`.
    ///
    /// # Errors
    ///
    /// As [`Self::gather_scores`].
    pub fn decode_rows(
        &self,
        stream: &CudaStream,
        inputs: DecodeInputs<'_>,
        dims: Decode,
        out: &mut CudaViewMut<'_, f32>,
    ) -> Result<(), Error> {
        let context = "decode_rows";
        let Decode {
            batch,
            anchors,
            nc,
            k,
        } = dims;
        let DecodeInputs {
            boxes,
            sel1,
            sel2,
            levels,
        } = inputs;
        if batch * anchors * nc * k == 0 {
            return Err(unsupported(context, "empty decode shape"));
        }
        check_len(context, batch * anchors * 4, boxes.len())?;
        check_len(context, 2 * batch * k, sel1.len())?;
        check_len(context, 2 * batch * k, sel2.len())?;
        check_len(context, batch * k * 6, out.len())?;
        let words = scalars_of(
            context,
            &[
                batch,
                anchors,
                nc,
                k,
                levels.widths[0],
                levels.widths[1],
                levels.widths[2],
                levels.offsets[1],
                levels.offsets[2],
            ],
        )?;
        let grid = elements(context, batch * k)?;
        let lens = [
            boxes.len() as u64,
            sel1.len() as u64,
            sel2.len() as u64,
            out.len() as u64,
        ];
        let mut launch = stream.launch_builder(&self.rows);
        launch
            .arg(boxes)
            .arg(&lens[0])
            .arg(sel1)
            .arg(&lens[1])
            .arg(sel2)
            .arg(&lens[2])
            .arg(&mut *out)
            .arg(&lens[3]);
        for word in &words {
            launch.arg(word);
        }
        for stride in &levels.strides {
            launch.arg(stride);
        }
        // SAFETY: the kernel is `yolo_decode_rows_f32` of `ABI`: four slices (pointer, `u64`
        // length), nine `u32` (`batch`, `anchors`, `nc`, `k`, three widths, two offsets) and three
        // `f32` strides, as pushed. The selections' ids are below `anchors` and `k * nc`
        // respectively because they ranked exactly those many values; `out` holds `batch * k`
        // rows of 6; one thread per row.
        unsafe { launch.launch(grid) }?;
        Ok(())
    }
}

/// The sizes of the end-to-end decode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Decode {
    /// Images.
    pub batch: usize,
    /// Anchors per image over the three levels.
    pub anchors: usize,
    /// Classes.
    pub nc: usize,
    /// Rows kept: `min(300, anchors)`.
    pub k: usize,
}

/// What [`Yolo::decode_rows`] reads.
#[derive(Debug, Clone, Copy)]
pub struct DecodeInputs<'a> {
    /// The flat `[batch][anchors][4]` box distances.
    pub boxes: &'a CudaView<'a, f32>,
    /// The first selection's `(id, bits)` pairs.
    pub sel1: &'a CudaView<'a, u32>,
    /// The second selection's `(id, bits)` pairs.
    pub sel2: &'a CudaView<'a, u32>,
    /// The levels' widths, offsets and strides.
    pub levels: Levels,
}

/// One launch of a pool or upsample kernel: `shape` is the input map, `out_hw` the output's.
fn launch_map(
    function: &CudaFunction,
    context: &'static str,
    stream: &CudaStream,
    (shape, out_hw): (&MapShape, (usize, usize)),
    (src, dst): (Operand<'_>, Target<'_, '_>),
) -> Result<(), Error> {
    let MapShape { batch, h, w, c } = *shape;
    if batch * h * w * c == 0 {
        return Err(unsupported(context, "empty map"));
    }
    shape
        .check_reach(POOL5_PAD)
        .map_err(|e| unsupported(context, e))?;
    check_holds(
        context,
        view_len(src.layout, batch, h * w, c),
        src.data.len(),
    )?;
    check_holds(
        context,
        view_len(dst.layout, batch, out_hw.0 * out_hw.1, c),
        dst.data.len(),
    )?;
    let words = scalars_of(
        context,
        &[
            batch,
            h,
            w,
            c,
            src.layout.pix,
            src.layout.img,
            dst.layout.pix,
            dst.layout.img,
        ],
    )?;
    let grid = elements(context, batch * out_hw.0 * out_hw.1 * c)?;
    let lens = [src.data.len() as u64, dst.data.len() as u64];
    let mut launch = stream.launch_builder(function);
    launch
        .arg(src.data)
        .arg(&lens[0])
        .arg(&mut *dst.data)
        .arg(&lens[1]);
    for word in &words {
        launch.arg(word);
    }
    // SAFETY: the kernels are `(src: &[f32], dst: DisjointSlice<f32>, batch, h, width, c,
    // src_pix, src_img, dst_pix, dst_img: u32)` of `ABI`: two slices (pointer, `u64` length) then
    // eight `u32` in the order of `words`; both views were checked to cover the input map and the
    // output map; one thread per output element, each writing its own.
    unsafe { launch.launch(grid) }?;
    Ok(())
}
