//! Launchers of the `attn` area: the half-split rotary embedding, attention with an online
//! softmax, and the row tables of a vision transformer. Host references and emulations:
//! [`crate::reference::attn`]; device code: `engine/kernels/op-nn-kernels/src/attn/`.
//!
//! Every method queues one launch on `stream` after checking each view against the shape,
//! because the kernels index unchecked beyond Rust's own slice bounds. A tensor is `u16` (FP16
//! bits) or `f32` ([`Element`]); the rotary tables are always `f32`.

use cudakit::cudarc::driver::{CudaStream, CudaView, CudaViewMut, LaunchConfig, PushKernelArg};
use cudakit::{Error, element_count};

use super::conv::{check_holds, scalars_of, view_len};
use super::launch::{ByPrecision, Element, elements, u32_of, unsupported};
use super::{NnKernels, NnRuntime};
use crate::shape::{Layout, RopeShape, RowsShape, SdpaShape};

/// The entry points the host looks up in this area.
pub const ENTRIES: &[&str] = &[
    "attn_rope_f16",
    "attn_rope_f32",
    "attn_sdpa_f16",
    "attn_sdpa_f32",
    "attn_addrows_f16",
    "attn_addrows_f32",
    "attn_setrows_f16",
    "attn_setrows_f32",
];

/// Each kernel's parameter list in the device source, with `{T}` for the element type
/// (`tests/kernel_abi.rs` compares it with the source).
pub const ABI: &[(&str, &str)] = &[
    (
        "attn_rope",
        "x: DisjointSlice<{T}>, cos: &[f32], sin: &[f32], batch: u32, n: u32, heads: u32, \
         head_dim: u32, pix: u32, img: u32",
    ),
    (
        "attn_sdpa",
        "q: &[{T}], k: &[{T}], v: &[{T}], out: DisjointSlice<{T}>, lq: u32, lk: u32, \
         head_dim: u32, scale: f32, causal: u32, q_pix: u32, q_img: u32, kv_pix: u32, kv_img: u32, o_pix: u32, \
         o_img: u32",
    ),
    (
        "attn_addrows",
        "x: DisjointSlice<{T}>, table: &[{T}], batch: u32, rows: u32, c: u32, pix: u32, img: u32",
    ),
    (
        "attn_setrows",
        "x: DisjointSlice<{T}>, table: &[{T}], batch: u32, rows: u32, c: u32, pix: u32, img: u32",
    ),
];

/// Warps per block of the attention kernel: `attn::SDPA_WARPS` of the device crate
/// (`tests/kernel_abi.rs` keeps the device and host constants equal).
pub const SDPA_WARPS: u32 = 8;
/// Query rows per warp of the attention kernel: `attn::SDPA_QUERIES` of the device crate.
pub const SDPA_QUERIES: u32 = 4;
/// Floats of each staged key and value tile of the attention kernel: `attn::SDPA_TILE_FLOATS` of
/// the device crate.
pub const SDPA_TILE_FLOATS: usize = 4096;
/// Dynamic shared memory of one attention block: the key tile then the value tile, in FP32.
pub const SDPA_SHARED_BYTES: usize = 2 * SDPA_TILE_FLOATS * size_of::<f32>();
// A staged tile holds at least one row of the widest head, and both tiles fit in the 48 KiB of
// dynamic shared memory a launch gets without opting in (CUDA C++ Programming Guide, "Shared
// Memory": more needs `cudaFuncAttributeMaxDynamicSharedMemorySize`).
const _: () = assert!(SDPA_TILE_FLOATS >= MAX_HEAD_DIM && SDPA_SHARED_BYTES <= 48 * 1024);
/// The widest attention head: `attn::MAX_HEAD_DIM` of the device crate.
pub const MAX_HEAD_DIM: usize = 128;

/// A source view: the device elements from the view's first channel and row on, and its strides.
#[derive(Debug)]
pub struct Operand<'a, T: Element> {
    /// Device elements from the view's first channel and row on.
    pub data: &'a CudaView<'a, T>,
    /// Its strides.
    pub layout: Layout,
}

/// A destination view.
#[derive(Debug)]
pub struct Target<'a, 'b, T: Element> {
    /// Device elements from the view's first channel and row on.
    pub data: &'b mut CudaViewMut<'a, T>,
    /// Its strides.
    pub layout: Layout,
}

/// The query, key and value views of an attention launch and its output.
#[derive(Debug)]
pub struct SdpaOperands<'a, 'b, T: Element> {
    /// Queries.
    pub q: Operand<'a, T>,
    /// Keys.
    pub k: Operand<'a, T>,
    /// Values: the same layout as the keys.
    pub v: Operand<'a, T>,
    /// The context, `heads * head_dim` channels per query token.
    pub out: Target<'a, 'b, T>,
}

/// Checks the four views of an attention launch against its shape: each holds `batch` images of its
/// tokens at its strides, and the keys and values share one layout (they come from one fused product).
///
/// # Errors
///
/// [`Error::BufferLength`] when a view does not cover the shape; [`Error::Unsupported`] for keys and
/// values of different layouts.
pub(super) fn check_sdpa_views<T: Element>(
    context: &'static str,
    shape: &SdpaShape,
    ops: &SdpaOperands<'_, '_, T>,
) -> Result<(), Error> {
    let SdpaShape {
        batch,
        lq,
        lk,
        heads,
        head_dim,
        ..
    } = *shape;
    let c = heads * head_dim;
    for (layout, tokens, len) in [
        (ops.q.layout, lq, ops.q.data.len()),
        (ops.k.layout, lk, ops.k.data.len()),
        (ops.v.layout, lk, ops.v.data.len()),
        (ops.out.layout, lq, ops.out.data.len()),
    ] {
        check_holds(context, view_len(layout, batch, tokens, c), len)?;
    }
    if ops.k.layout != ops.v.layout {
        return Err(unsupported(
            context,
            "the keys and the values must share one layout",
        ));
    }
    Ok(())
}

/// The `attn` kernels, loaded for one device.
#[derive(Debug)]
pub struct Attn {
    rope: ByPrecision,
    sdpa: ByPrecision,
    addrows: ByPrecision,
    setrows: ByPrecision,
}

impl Attn {
    /// Loads the `attn` area.
    ///
    /// # Errors
    ///
    /// cudakit's error when the area is not compiled in or not built for this device.
    pub fn load(runtime: &NnRuntime) -> Result<Self, Error> {
        let kernels = runtime.load_embedded(NnKernels::Attn)?;
        let pair = |base: &str| {
            ByPrecision::load(
                &kernels,
                [
                    format!("{base}_f16").as_str(),
                    format!("{base}_f32").as_str(),
                ],
            )
        };
        Ok(Self {
            rope: pair("attn_rope")?,
            sdpa: pair("attn_sdpa")?,
            addrows: pair("attn_addrows")?,
            setrows: pair("attn_setrows")?,
        })
    }

    /// Rotates the `shape.heads` heads of `x` in place with the `[token][head_dim]` tables.
    ///
    /// # Errors
    ///
    /// [`Error::Unsupported`] for an empty shape or an odd head width; [`Error::BufferLength`]
    /// when the view or a table does not cover the shape; a launch error.
    pub fn rope<T: Element>(
        &self,
        stream: &CudaStream,
        shape: &RopeShape,
        x: Target<'_, '_, T>,
        (cos, sin): (&CudaView<'_, f32>, &CudaView<'_, f32>),
    ) -> Result<(), Error> {
        let context = "rope";
        let RopeShape {
            batch,
            tokens,
            heads,
            head_dim,
        } = *shape;
        if batch == 0 || tokens == 0 || heads == 0 || head_dim == 0 || !head_dim.is_multiple_of(2) {
            return Err(unsupported(context, "empty shape or an odd head width"));
        }
        check_holds(
            context,
            view_len(x.layout, batch, tokens, heads * head_dim),
            x.data.len(),
        )?;
        let table = element_count(context, &[tokens, head_dim])?;
        check_holds(context, table, cos.len())?;
        check_holds(context, table, sin.len())?;
        let words = scalars_of(
            context,
            &[batch, tokens, heads, head_dim, x.layout.pix, x.layout.img],
        )?;
        let grid = elements(
            context,
            element_count(context, &[batch, tokens, heads, head_dim / 2])?,
        )?;
        let lens = [x.data.len() as u64, cos.len() as u64, sin.len() as u64];
        let mut launch = stream.launch_builder(self.rope.of::<T>());
        launch
            .arg(&mut *x.data)
            .arg(&lens[0])
            .arg(cos)
            .arg(&lens[1])
            .arg(sin)
            .arg(&lens[2]);
        for word in &words {
            launch.arg(word);
        }
        // SAFETY: the kernels are `attn_rope_*` of `ABI`: three slices (pointer, `u64` length)
        // then six `u32` in the order of `words`; the view and both tables were checked against
        // the shape; one thread per rotated pair, each touching only its own pair.
        unsafe { launch.launch(grid) }?;
        Ok(())
    }

    /// Attention of `shape.lq` queries over `shape.lk` keys per head; see `attn::sdpa`.
    ///
    /// # Errors
    ///
    /// [`Error::Unsupported`] for an empty shape, a head width of 0 or above 128, or keys
    /// and values of different layouts;
    /// [`Error::BufferLength`] when a view does not cover the shape; a launch error.
    pub fn sdpa<T: Element>(
        &self,
        stream: &CudaStream,
        shape: &SdpaShape,
        ops: SdpaOperands<'_, '_, T>,
    ) -> Result<(), Error> {
        let context = "sdpa";
        let SdpaShape {
            batch,
            lq,
            lk,
            heads,
            head_dim,
            scale,
            causal,
        } = *shape;
        if batch == 0 || lq == 0 || lk == 0 || heads == 0 {
            return Err(unsupported(context, "empty attention shape"));
        }
        if causal && lq != lk {
            return Err(unsupported(
                context,
                "a causal attention is self-attention: as many queries as keys",
            ));
        }
        if head_dim == 0 || head_dim > MAX_HEAD_DIM {
            return Err(unsupported(
                context,
                format!("head width {head_dim} is not 1 to {MAX_HEAD_DIM}"),
            ));
        }
        check_sdpa_views(context, shape, &ops)?;
        let dims = scalars_of(context, &[lq, lk, head_dim])?;
        let strides = scalars_of(
            context,
            &[
                ops.q.layout.pix,
                ops.q.layout.img,
                ops.k.layout.pix,
                ops.k.layout.img,
                ops.out.layout.pix,
                ops.out.layout.img,
            ],
        )?;
        let grid = LaunchConfig {
            grid_dim: (
                u32_of(context, lq.div_ceil((SDPA_WARPS * SDPA_QUERIES) as usize))?,
                u32_of(context, heads)?,
                u32_of(context, batch)?,
            ),
            block_dim: (32 * SDPA_WARPS, 1, 1),
            shared_mem_bytes: u32_of(context, SDPA_SHARED_BYTES)?,
        };
        let lens = [
            ops.q.data.len() as u64,
            ops.k.data.len() as u64,
            ops.v.data.len() as u64,
            ops.out.data.len() as u64,
        ];
        let mut launch = stream.launch_builder(self.sdpa.of::<T>());
        launch
            .arg(ops.q.data)
            .arg(&lens[0])
            .arg(ops.k.data)
            .arg(&lens[1])
            .arg(ops.v.data)
            .arg(&lens[2])
            .arg(&mut *ops.out.data)
            .arg(&lens[3]);
        for word in &dims {
            launch.arg(word);
        }
        let causal = u32::from(causal);
        launch.arg(&scale).arg(&causal);
        for word in &strides {
            launch.arg(word);
        }
        // SAFETY: the kernels are `attn_sdpa_*` of `ABI`: four slices (pointer, `u64` length),
        // three `u32` dimensions, the `f32` scale, the `u32` causal flag, then six `u32` strides, in the order pushed;
        // every view was checked against the shape; the grid is `(ceil(lq / (warps * queries)),
        // heads, batch)` blocks of `warps` warps with `SDPA_SHARED_BYTES` of dynamic shared memory
        // for the two staged tiles, each warp owning `queries` query rows and each lane writing
        // only its own channels of those rows.
        unsafe { launch.launch(grid) }?;
        Ok(())
    }

    /// Adds the `[rows][c]` table to the first `shape.rows` tokens of `x` in place.
    ///
    /// # Errors
    ///
    /// As [`Self::set_rows`].
    pub fn add_rows<T: Element>(
        &self,
        stream: &CudaStream,
        shape: &RowsShape,
        x: Target<'_, '_, T>,
        table: &CudaView<'_, T>,
    ) -> Result<(), Error> {
        rows_launch(&self.addrows, "addrows", stream, shape, x, table)
    }

    /// Writes the `[rows][c]` table into the first `shape.rows` tokens of `x`.
    ///
    /// # Errors
    ///
    /// [`Error::Unsupported`] for an empty shape; [`Error::BufferLength`] when the view or the
    /// table does not cover it; a launch error.
    pub fn set_rows<T: Element>(
        &self,
        stream: &CudaStream,
        shape: &RowsShape,
        x: Target<'_, '_, T>,
        table: &CudaView<'_, T>,
    ) -> Result<(), Error> {
        rows_launch(&self.setrows, "setrows", stream, shape, x, table)
    }
}

fn rows_launch<T: Element>(
    kernel: &ByPrecision,
    context: &'static str,
    stream: &CudaStream,
    shape: &RowsShape,
    x: Target<'_, '_, T>,
    table: &CudaView<'_, T>,
) -> Result<(), Error> {
    let RowsShape { batch, rows, c } = *shape;
    if batch == 0 || rows == 0 || c == 0 {
        return Err(unsupported(context, "empty shape"));
    }
    check_holds(context, view_len(x.layout, batch, rows, c), x.data.len())?;
    check_holds(context, element_count(context, &[rows, c])?, table.len())?;
    let words = scalars_of(context, &[batch, rows, c, x.layout.pix, x.layout.img])?;
    let grid = elements(context, element_count(context, &[batch, rows, c])?)?;
    let lens = [x.data.len() as u64, table.len() as u64];
    let mut launch = stream.launch_builder(kernel.of::<T>());
    launch
        .arg(&mut *x.data)
        .arg(&lens[0])
        .arg(table)
        .arg(&lens[1]);
    for word in &words {
        launch.arg(word);
    }
    // SAFETY: the kernels are `attn_addrows_*` and `attn_setrows_*` of `ABI`: two slices (pointer,
    // `u64` length) then five `u32` in the order of `words`; the view and the table were checked
    // against the shape; one thread per element, each touching only its own.
    unsafe { launch.launch(grid) }?;
    Ok(())
}
