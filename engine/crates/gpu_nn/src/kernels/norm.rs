//! Launchers of the `norm` area: layer norm, softmax, arg-max and top-k over the rows of a
//! row-major matrix. Host references: [`crate::reference::norm`], [`crate::reference::select`]
//! and [`crate::reference::emulate`]; device code: `engine/kernels/op-nn-kernels/src/norm/`.
//!
//! One thread block per row ([`ROW_THREADS`] threads), so a row's result does not depend on how
//! many rows share the launch.

use cudakit::cudarc::driver::{
    CudaFunction, CudaStream, CudaView, CudaViewMut, LaunchConfig, PushKernelArg,
};
use cudakit::{Error, check_len, element_count, to_c_int};

use super::launch::{ByPrecision, Element, u32_of, unsupported};
use super::{NnKernels, NnRuntime};

/// The entry points the host looks up in this area.
pub const ENTRIES: &[&str] = &[
    "norm_layernorm_f16",
    "norm_layernorm_f32",
    "norm_l2_f16",
    "norm_l2_f32",
    "norm_softmax_f16",
    "norm_softmax_f32",
    "norm_argmax_f16",
    "norm_argmax_f32",
    "norm_topk_chunks",
    "norm_topk_merge",
];

/// Each kernel's parameter list in the device source, with `{T}` for the element type;
/// `tests/kernel_abi.rs` compares it with the source. The `norm_topk_*` kernels take FP32 only.
pub const ABI: &[(&str, &str)] = &[
    (
        "norm_layernorm",
        "x: &[{T}], w: &[{T}], b: &[{T}], out: DisjointSlice<{T}>, d: u32, eps: f32",
    ),
    (
        "norm_l2",
        "x: &[{T}], out: DisjointSlice<{T}>, d: u32, eps: f32",
    ),
    ("norm_softmax", "x: &[{T}], out: DisjointSlice<{T}>, d: u32"),
    (
        "norm_argmax",
        "x: &[{T}], index: DisjointSlice<u32>, value: DisjointSlice<f32>, d: u32",
    ),
];

/// The FP32-only kernels' parameter lists.
pub const ABI_F32_ONLY: &[(&str, &str)] = &[
    (
        "norm_topk_chunks",
        "scores: &[f32], n: u32, chunks: u32, k: u32, partial: DisjointSlice<u64>",
    ),
    (
        "norm_topk_merge",
        "scores: &[f32], n: u32, chunks: u32, k: u32, partial: &[u64], out: DisjointSlice<u32>",
    ),
];

/// Threads per block of every kernel here: `norm::ROW_THREADS` of the device crate, and
/// [`crate::reference::emulate::ROW_THREADS`] on the host (`tests/kernel_abi.rs` keeps the three equal).
pub const ROW_THREADS: u32 = 256;
/// Scores per top-k chunk (`norm::select::CHUNK`).
pub const TOPK_CHUNK: usize = 2048;
/// The largest `k` of the top-k kernels (`norm::select::MAX_K`).
pub const MAX_K: usize = 512;
/// Most rows one top-k launch takes: the grid's y dimension.
pub const TOPK_MAX_ROWS: usize = 65_535;

/// A layer norm's FP16 or FP32 gain and bias, `[d]` each, and its epsilon.
#[derive(Debug, Clone, Copy)]
pub struct LayerNormParams<'a, T: Element> {
    /// The gain.
    pub w: &'a CudaView<'a, T>,
    /// The bias.
    pub b: &'a CudaView<'a, T>,
    /// Added to the variance before the square root.
    pub eps: f32,
}

/// The scratch and output sizes of a top-k launch.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TopkSizes {
    /// Chunks per row: `ceil(n / TOPK_CHUNK)`.
    pub chunks: usize,
    /// Keys the first pass writes: `rows * chunks * k` (the `partial` buffer, `u64`).
    pub partial: usize,
    /// Words the second pass writes: `2 * rows * k` (the `out` buffer, `u32`): per rank the index
    /// then the score's bits.
    pub out: usize,
}

impl TopkSizes {
    /// The sizes for `rows` rows of `n` scores and the `k` best of each.
    ///
    /// # Errors
    ///
    /// [`Error::Unsupported`] for `n == 0`, `k == 0`, `k > MAX_K` or more than [`TOPK_MAX_ROWS`]
    /// rows; [`Error::DimensionOverflow`] when a size overflows.
    pub fn new(rows: usize, n: usize, k: usize) -> Result<Self, Error> {
        let context = "topk";
        if n == 0 || k == 0 || k > MAX_K {
            return Err(unsupported(
                context,
                format!("n {n} and k {k} need n >= 1 and 1 <= k <= {MAX_K}"),
            ));
        }
        if rows > TOPK_MAX_ROWS {
            return Err(unsupported(
                context,
                format!("{rows} rows past the {TOPK_MAX_ROWS} one launch takes"),
            ));
        }
        let chunks = n.div_ceil(TOPK_CHUNK);
        Ok(Self {
            chunks,
            partial: element_count(context, &[rows, chunks, k])?,
            out: element_count(context, &[2, rows, k])?,
        })
    }
}

/// The whole rows of width `d` in a buffer of `len` elements.
fn rows_of(context: &'static str, len: usize, d: usize) -> Result<usize, Error> {
    if d == 0 {
        return Err(unsupported(context, "a row has no elements"));
    }
    if !len.is_multiple_of(d) {
        return Err(Error::BufferLength {
            context,
            expected: len.div_ceil(d) * d,
            actual: len,
        });
    }
    Ok(len / d)
}

/// One block per row, [`ROW_THREADS`] threads.
fn row_grid(context: &'static str, rows: usize) -> Result<LaunchConfig, Error> {
    Ok(LaunchConfig {
        grid_dim: (u32::try_from(to_c_int(context, rows)?).unwrap_or(1), 1, 1),
        block_dim: (ROW_THREADS, 1, 1),
        shared_mem_bytes: 0,
    })
}

/// The `norm` kernels, loaded for one device.
#[derive(Debug)]
pub struct Norm {
    layernorm: ByPrecision,
    l2: ByPrecision,
    softmax: ByPrecision,
    argmax: ByPrecision,
    topk_chunks: CudaFunction,
    topk_merge: CudaFunction,
}

impl Norm {
    /// Loads the `norm` area.
    ///
    /// # Errors
    ///
    /// cudakit's error when the area is not compiled in or not built for this device.
    pub fn load(runtime: &NnRuntime) -> Result<Self, Error> {
        let kernels = runtime.load_embedded(NnKernels::Norm)?;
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
            layernorm: pair("norm_layernorm")?,
            l2: pair("norm_l2")?,
            softmax: pair("norm_softmax")?,
            argmax: pair("norm_argmax")?,
            topk_chunks: kernels.function("norm_topk_chunks")?,
            topk_merge: kernels.function("norm_topk_merge")?,
        })
    }

    /// Layer norm of every row of `x` (`[rows, d]`, `d` = `params.w.len()`) into `out`.
    ///
    /// # Errors
    ///
    /// [`Error::BufferLength`] for mismatched buffers; [`Error::Unsupported`] for an empty row; a
    /// launch error.
    pub fn layernorm<T: Element>(
        &self,
        stream: &CudaStream,
        x: &CudaView<'_, T>,
        params: LayerNormParams<'_, T>,
        out: &mut CudaViewMut<'_, T>,
    ) -> Result<(), Error> {
        let context = "layernorm";
        let d = params.w.len();
        let rows = rows_of(context, x.len(), d)?;
        check_len(context, d, params.b.len())?;
        check_len(context, x.len(), out.len())?;
        if rows == 0 {
            return Ok(());
        }
        let (x_len, d_len, out_len) = (x.len() as u64, d as u64, out.len() as u64);
        let d32 = u32_of(context, d)?;
        let grid = row_grid(context, rows)?;
        let mut launch = stream.launch_builder(self.layernorm.of::<T>());
        launch
            .arg(x)
            .arg(&x_len)
            .arg(params.w)
            .arg(&d_len)
            .arg(params.b)
            .arg(&d_len)
            .arg(out)
            .arg(&out_len)
            .arg(&d32)
            .arg(&params.eps);
        // SAFETY: the kernels are `(x: &[T], w: &[T], b: &[T], out: DisjointSlice<T>, d: u32,
        // eps: f32)`, each slice a pointer and a `u64` length, as pushed. `x` and `out` are `rows`
        // whole rows of `d`, `w` and `b` one row; one block of ROW_THREADS (a multiple of 32) per
        // row, each thread writing only the elements of its row it reads.
        unsafe { launch.launch(grid) }?;
        Ok(())
    }

    /// L2 normalisation of every row of `x` (`[rows, d]`) into `out`: `x / max(||x||, eps)`.
    ///
    /// # Errors
    ///
    /// [`Error::BufferLength`] for mismatched buffers; [`Error::Unsupported`] for an empty row; a
    /// launch error.
    pub fn l2norm<T: Element>(
        &self,
        stream: &CudaStream,
        x: &CudaView<'_, T>,
        d: usize,
        eps: f32,
        out: &mut CudaViewMut<'_, T>,
    ) -> Result<(), Error> {
        let context = "l2norm";
        let rows = rows_of(context, x.len(), d)?;
        check_len(context, x.len(), out.len())?;
        if rows == 0 {
            return Ok(());
        }
        let (x_len, out_len) = (x.len() as u64, out.len() as u64);
        let d32 = u32_of(context, d)?;
        let grid = row_grid(context, rows)?;
        let mut launch = stream.launch_builder(self.l2.of::<T>());
        launch
            .arg(x)
            .arg(&x_len)
            .arg(out)
            .arg(&out_len)
            .arg(&d32)
            .arg(&eps);
        // SAFETY: the kernels are `(x: &[T], out: DisjointSlice<T>, d: u32, eps: f32)`, pointers
        // and `u64` lengths as pushed; `x` and `out` are `rows` whole rows of `d`; one block of
        // ROW_THREADS per row.
        unsafe { launch.launch(grid) }?;
        Ok(())
    }

    /// Softmax of every row of `x` (`[rows, d]`) into `out`.
    ///
    /// # Errors
    ///
    /// [`Error::BufferLength`] for mismatched buffers; [`Error::Unsupported`] for an empty row; a
    /// launch error.
    pub fn softmax<T: Element>(
        &self,
        stream: &CudaStream,
        x: &CudaView<'_, T>,
        d: usize,
        out: &mut CudaViewMut<'_, T>,
    ) -> Result<(), Error> {
        let context = "softmax";
        let rows = rows_of(context, x.len(), d)?;
        check_len(context, x.len(), out.len())?;
        if rows == 0 {
            return Ok(());
        }
        let (x_len, out_len) = (x.len() as u64, out.len() as u64);
        let d32 = u32_of(context, d)?;
        let grid = row_grid(context, rows)?;
        let mut launch = stream.launch_builder(self.softmax.of::<T>());
        launch.arg(x).arg(&x_len).arg(out).arg(&out_len).arg(&d32);
        // SAFETY: the kernels are `(x: &[T], out: DisjointSlice<T>, d: u32)`, pointers and `u64`
        // lengths as pushed; `x` and `out` are `rows` whole rows of `d`; one block of ROW_THREADS
        // per row.
        unsafe { launch.launch(grid) }?;
        Ok(())
    }

    /// The best score of every row of `x` (`[rows, d]`): its lowest index into `index`, its value
    /// (FP32) into `value`. A row with nothing selectable answers `(u32::MAX, -inf)`.
    ///
    /// # Errors
    ///
    /// [`Error::BufferLength`] when `index` or `value` is not one slot per row; a launch error.
    pub fn argmax<T: Element>(
        &self,
        stream: &CudaStream,
        x: &CudaView<'_, T>,
        d: usize,
        index: &mut CudaViewMut<'_, u32>,
        value: &mut CudaViewMut<'_, f32>,
    ) -> Result<(), Error> {
        let context = "argmax";
        let rows = rows_of(context, x.len(), d)?;
        check_len(context, rows, index.len())?;
        check_len(context, rows, value.len())?;
        if rows == 0 {
            return Ok(());
        }
        let (x_len, rows_len) = (x.len() as u64, rows as u64);
        let d32 = u32_of(context, d)?;
        let grid = row_grid(context, rows)?;
        let mut launch = stream.launch_builder(self.argmax.of::<T>());
        launch
            .arg(x)
            .arg(&x_len)
            .arg(index)
            .arg(&rows_len)
            .arg(value)
            .arg(&rows_len)
            .arg(&d32);
        // SAFETY: the kernels are `(x: &[T], index: DisjointSlice<u32>, value: DisjointSlice<f32>,
        // d: u32)`, pointers and `u64` lengths as pushed; `x` is `rows` whole rows of `d`, and
        // `index` and `value` one slot per row; one block of ROW_THREADS per row, thread 0
        // writing the row's slots.
        unsafe { launch.launch(grid) }?;
        Ok(())
    }

    /// The `k` best scores of every row of `scores` (`[rows, n]`), best first, ties by the lower
    /// index: `out[2 * (row * k + rank)]` is the index and the next word the score's bits, padded
    /// with `(u32::MAX, -inf)`. `partial` is scratch; both sizes come from [`TopkSizes::new`].
    ///
    /// # Errors
    ///
    /// [`Error::Unsupported`] for a shape [`TopkSizes::new`] refuses; [`Error::BufferLength`] when
    /// `partial` or `out` is not its size; a launch error.
    pub fn topk(
        &self,
        stream: &CudaStream,
        scores: &CudaView<'_, f32>,
        n: usize,
        k: usize,
        partial: &mut CudaViewMut<'_, u64>,
        out: &mut CudaViewMut<'_, u32>,
    ) -> Result<(), Error> {
        let context = "topk";
        let rows = rows_of(context, scores.len(), n)?;
        let sizes = TopkSizes::new(rows, n, k)?;
        check_len(context, sizes.partial, partial.len())?;
        check_len(context, sizes.out, out.len())?;
        if rows == 0 {
            return Ok(());
        }
        let (scores_len, partial_len, out_len) =
            (scores.len() as u64, partial.len() as u64, out.len() as u64);
        let (n32, chunks32, k32) = (
            u32_of(context, n)?,
            u32_of(context, sizes.chunks)?,
            u32_of(context, k)?,
        );
        let first = LaunchConfig {
            grid_dim: (chunks32, u32_of(context, rows)?, 1),
            block_dim: (ROW_THREADS, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut launch = stream.launch_builder(&self.topk_chunks);
        launch
            .arg(scores)
            .arg(&scores_len)
            .arg(&n32)
            .arg(&chunks32)
            .arg(&k32)
            .arg(&mut *partial)
            .arg(&partial_len);
        // SAFETY: the kernel is `(scores: &[f32], n: u32, chunks: u32, k: u32, partial:
        // DisjointSlice<u64>)`, pointers and `u64` lengths as pushed. `scores` is `rows` rows of
        // `n`; `partial` holds `rows * chunks * k` keys and `k <= MAX_K`; the grid is
        // `(chunks, rows)` blocks of ROW_THREADS, the shape the kernel documents.
        unsafe { launch.launch(first) }?;
        let second = row_grid(context, rows)?;
        let mut launch = stream.launch_builder(&self.topk_merge);
        launch
            .arg(scores)
            .arg(&scores_len)
            .arg(&n32)
            .arg(&chunks32)
            .arg(&k32)
            .arg(&mut *partial)
            .arg(&partial_len)
            .arg(out)
            .arg(&out_len);
        // SAFETY: the kernel is `(scores: &[f32], n: u32, chunks: u32, k: u32, partial: &[u64],
        // out: DisjointSlice<u32>)`, pointers and `u64` lengths as pushed; it runs after the first
        // pass on the same stream with the same `n`, `chunks` and `k`, `out` holds `2 * rows * k`
        // words, and one block of ROW_THREADS per row writes that row's `2 * k` words.
        unsafe { launch.launch(second) }?;
        Ok(())
    }
}
