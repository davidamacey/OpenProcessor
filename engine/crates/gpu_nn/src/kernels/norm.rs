//! Launchers of the `norm` area: layer norm, softmax, arg-max and top-k over the rows of a
//! row-major matrix. Host references: [`crate::reference::norm`], [`crate::reference::select`]
//! and [`crate::reference::emulate`]; device code: `engine/kernels/op-nn-kernels/src/norm/`.
//!
//! One thread block per row ([`ROW_THREADS`] threads), so a row's result does not depend on how
//! many rows share the launch. The arg-max of a narrow row ([`ARGMAX_NARROW_MAX`]) is one thread
//! per row instead: each thread reads its own row only, so the same holds.

use cudakit::cudarc::driver::{
    CudaFunction, CudaStream, CudaView, CudaViewMut, LaunchConfig, PushKernelArg,
};
use cudakit::{Error, check_len, element_count, to_c_int};

use super::launch::{ByPrecision, Element, Precision, elements, u32_of, unsupported};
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
    "norm_argmax_small_f32",
    "norm_topk_select",
    "norm_rows_above_f32",
    "norm_finite_flag_f32",
];

/// Each kernel's parameter list in the device source, with `{T}` for the element type;
/// `tests/kernel_abi.rs` compares it with the source. `norm_topk_select` takes FP32 only.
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
#[cfg(any(test, feature = "test-support"))]
pub const ABI_F32_ONLY: &[(&str, &str)] = &[
    (
        "norm_argmax_small_f32",
        "x: &[f32], index: DisjointSlice<u32>, value: DisjointSlice<f32>, d: u32",
    ),
    (
        "norm_topk_select",
        "scores: &[f32], n: u32, k: u32, partial: DisjointSlice<u64>, out: DisjointSlice<u32>",
    ),
    (
        "norm_rows_above_f32",
        "src: &[f32], rows: u32, width: u32, key: u32, floor: f32, cap: u32, \
         out: DisjointSlice<f32>, counts: &[DeviceAtomicU32]",
    ),
    (
        "norm_finite_flag_f32",
        "x: &[f32], per_image: u32, flags: &[DeviceAtomicU32]",
    ),
];

/// Threads per block of every kernel here: `norm::ROW_THREADS` of the device crate, and
/// [`crate::reference::emulate::ROW_THREADS`] on the host (`tests/kernel_abi.rs` keeps the three equal).
pub const ROW_THREADS: u32 = 256;
/// The longest row [`Norm::argmax`] reads with one thread (`norm_argmax_small_f32`, FP32): a longer row
/// takes one block, as the text recogniser's 18,712 classes do. The two entries write the same bytes, so
/// the value moves time only.
pub const ARGMAX_NARROW_MAX: usize = 256;
/// The largest `k` of the top-k kernels (`norm::select::MAX_K`).
pub const MAX_K: usize = 512;
/// The largest row the top-k kernel takes (`norm::select::MAX_N`).
pub const MAX_N: usize = 65_536;

/// The shape of a row-compaction launch: `batch` images of `rows` rows of `width` floats.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RowsShape {
    /// Images.
    pub batch: usize,
    /// Rows per image.
    pub rows: usize,
    /// Floats per row.
    pub width: usize,
}

/// The largest batch of a row-compaction launch: the grid's y limit.
pub const MAX_GRID_Y: usize = 65_535;

/// Blocks per image of a non-finite scan at most: each block strides over the image.
pub const FINITE_MAX_BLOCKS: usize = 256;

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
    /// Keys of the scratch: `rows * k` (the `partial` buffer, `u64`): the kernel stages the `k`
    /// selected keys of each row in its own `k` of them.
    pub partial: usize,
    /// Words the kernel writes: `2 * rows * k` (the `out` buffer, `u32`): per rank the index then
    /// the score's bits.
    pub out: usize,
}

impl TopkSizes {
    /// Words of one image's top-k scratch in a program buffer (two per `u64` key): `2 * k`.
    #[must_use]
    pub const fn words_per_image(k: usize) -> usize {
        2 * k
    }

    /// The sizes for `rows` rows of `n` scores and the `k` best of each.
    ///
    /// # Errors
    ///
    /// [`Error::Unsupported`] for `n == 0`, `n > MAX_N`, `k == 0` or `k > MAX_K`; [`Error::DimensionOverflow`]
    /// when a size overflows.
    pub fn new(rows: usize, n: usize, k: usize) -> Result<Self, Error> {
        let context = "topk";
        if n == 0 || n > MAX_N || k == 0 || k > MAX_K {
            return Err(unsupported(
                context,
                format!("n {n} and k {k} need 1 <= n <= {MAX_N} and 1 <= k <= {MAX_K}"),
            ));
        }
        Ok(Self {
            partial: element_count(context, &[rows, k])?,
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

/// Launches an arg-max entry over the rows of `x`: with `per_row` one thread per row, else one block.
fn launch_argmax<T: Element>(
    stream: &CudaStream,
    (kernel, per_row): (&CudaFunction, bool),
    x: &CudaView<'_, T>,
    d: usize,
    (index, value): (&mut CudaViewMut<'_, u32>, &mut CudaViewMut<'_, f32>),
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
    let grid = if per_row {
        elements(context, rows)?
    } else {
        row_grid(context, rows)?
    };
    let mut launch = stream.launch_builder(kernel);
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
    // `index` and `value` one slot per row. The block entries take one block of ROW_THREADS per
    // row, thread 0 writing the row's slots; `norm_argmax_small_f32` takes one thread per row, each
    // writing its own row's slots, and the threads past `rows` return.
    unsafe { launch.launch(grid) }?;
    Ok(())
}

/// The `norm` kernels, loaded for one device.
#[derive(Debug)]
pub struct Norm {
    layernorm: ByPrecision,
    l2: ByPrecision,
    softmax: ByPrecision,
    argmax: ByPrecision,
    argmax_small: CudaFunction,
    topk: CudaFunction,
    rows_above: CudaFunction,
    finite: CudaFunction,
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
            argmax_small: kernels.function("norm_argmax_small_f32")?,
            topk: kernels.function("norm_topk_select")?,
            rows_above: kernels.function("norm_rows_above_f32")?,
            finite: kernels.function("norm_finite_flag_f32")?,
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
    /// (FP32) into `value`. A row with nothing selectable answers `(u32::MAX, -inf)`. An FP32 row of
    /// at most [`ARGMAX_NARROW_MAX`] is read by one thread, a longer one by a block; the answer is
    /// the same bytes.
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
        let narrow = matches!(T::PRECISION, Precision::F32) && d <= ARGMAX_NARROW_MAX;
        let kernel = if narrow {
            &self.argmax_small
        } else {
            self.argmax.of::<T>()
        };
        launch_argmax(stream, (kernel, narrow), x, d, (index, value))
    }

    /// [`Self::argmax`] of FP32 rows by the block-per-row entry whatever their length: what a device
    /// test compares the narrow entry with.
    ///
    /// # Errors
    ///
    /// As [`Self::argmax`].
    #[cfg(any(test, feature = "test-support"))]
    pub fn argmax_by_blocks(
        &self,
        stream: &CudaStream,
        x: &CudaView<'_, f32>,
        d: usize,
        index: &mut CudaViewMut<'_, u32>,
        value: &mut CudaViewMut<'_, f32>,
    ) -> Result<(), Error> {
        let kernel = self.argmax.of::<f32>();
        launch_argmax(stream, (kernel, false), x, d, (index, value))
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
        let (n32, k32) = (u32_of(context, n)?, u32_of(context, k)?);
        let grid = row_grid(context, rows)?;
        let mut launch = stream.launch_builder(&self.topk);
        launch
            .arg(scores)
            .arg(&scores_len)
            .arg(&n32)
            .arg(&k32)
            .arg(&mut *partial)
            .arg(&partial_len)
            .arg(out)
            .arg(&out_len);
        // SAFETY: the kernel is `(scores: &[f32], n: u32, k: u32, partial: DisjointSlice<u64>,
        // out: DisjointSlice<u32>)`, pointers and `u64` lengths as pushed. `scores` is `rows` rows
        // of `n`; `partial` holds at least `rows * k` keys and
        // `out` `2 * rows * k` words, `1 <= k <= MAX_K`; the grid is one block of ROW_THREADS per
        // row, each block writing only its row's keys and `2 * k` words.
        unsafe { launch.launch(grid) }?;
        Ok(())
    }

    /// The rows of every image of `src` (`[batch, rows, width]`) whose column `key` is at or above
    /// `floor`, at most `cap` per image, copied to `out` (`[batch, cap, width + 1]`: the row's
    /// index as the bits of an `f32`, then its `width` values). `counts` (`[batch]`, zeroed by the
    /// caller on this stream first) gets the
    /// number of rows at or above the floor, `cap` or not; a count above `cap` means `out` holds
    /// only some of them and the caller reads the image whole. The rows of an image come in no
    /// fixed order; sort by the index. A NaN key is never kept. See `norm::rows`.
    ///
    /// # Errors
    ///
    /// [`Error::Unsupported`] for an empty shape, `key >= width`, `cap == 0`, a NaN floor or a batch
    /// past the grid's limit; [`Error::BufferLength`] when a buffer is not its size; a launch error.
    pub fn rows_above(
        &self,
        stream: &CudaStream,
        src: &CudaView<'_, f32>,
        shape: RowsShape,
        (key, floor, cap): (usize, f32, usize),
        out: &mut CudaViewMut<'_, f32>,
        counts: &mut CudaViewMut<'_, u32>,
    ) -> Result<(), Error> {
        let context = "rows_above";
        let RowsShape { batch, rows, width } = shape;
        if batch == 0 || rows == 0 || width == 0 || cap == 0 || key >= width || floor.is_nan() {
            return Err(unsupported(
                context,
                "a non-empty shape, a key column inside the row, a cap of at least one and a floor that is a number",
            ));
        }
        if batch > MAX_GRID_Y {
            return Err(unsupported(
                context,
                format!("batch {batch} is past {MAX_GRID_Y}"),
            ));
        }
        check_len(
            context,
            element_count(context, &[batch, rows, width])?,
            src.len(),
        )?;
        check_len(
            context,
            element_count(context, &[batch, cap, width + 1])?,
            out.len(),
        )?;
        check_len(context, batch, counts.len())?;
        let (src_len, out_len, counts_len) =
            (src.len() as u64, out.len() as u64, counts.len() as u64);
        let (rows32, width32, key32, cap32) = (
            u32_of(context, rows)?,
            u32_of(context, width)?,
            u32_of(context, key)?,
            u32_of(context, cap)?,
        );
        let config = LaunchConfig {
            grid_dim: (
                u32_of(context, rows.div_ceil(ROW_THREADS as usize))?,
                u32_of(context, batch)?,
                1,
            ),
            block_dim: (ROW_THREADS, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut launch = stream.launch_builder(&self.rows_above);
        launch
            .arg(src)
            .arg(&src_len)
            .arg(&rows32)
            .arg(&width32)
            .arg(&key32)
            .arg(&floor)
            .arg(&cap32)
            .arg(&mut *out)
            .arg(&out_len)
            .arg(&mut *counts)
            .arg(&counts_len);
        // SAFETY: the kernel is `(src: &[f32], rows: u32, width: u32, key: u32, floor: f32, cap: u32,
        // out: DisjointSlice<f32>, counts: &[DeviceAtomicU32])`, pointers and `u64` lengths as
        // pushed. `src` is `batch * rows * width`, `out` `batch * cap * (width + 1)` and `counts`
        // `batch` words the caller zeroed on this stream; `key < width`; a thread writes only the slot
        // its counter gave it, `slot < cap`, and counts with an atomic add.
        unsafe { launch.launch(config) }?;
        Ok(())
    }

    /// Sets `flags[i]` to 1 for every image `i` of `x` (`[flags.len(), per_image]` floats) that
    /// holds a NaN or an infinity; an image with none keeps its flag, so the caller zeroes `flags`
    /// on this stream first. The flag is `0` or `1` whatever the order the warps run in
    /// (bit-exact). See `norm::finite`.
    ///
    /// # Errors
    ///
    /// [`Error::Unsupported`] for an empty image or batch or a batch past the grid's limit;
    /// [`Error::BufferLength`] when `x` is not `flags.len()` images of `per_image`; a launch error.
    pub fn finite_flags(
        &self,
        stream: &CudaStream,
        x: &CudaView<'_, f32>,
        per_image: usize,
        flags: &mut CudaViewMut<'_, u32>,
    ) -> Result<(), Error> {
        let context = "finite_flags";
        let batch = flags.len();
        if batch == 0 || per_image == 0 {
            return Err(unsupported(
                context,
                format!("a batch of {batch} images of {per_image} values needs both above zero"),
            ));
        }
        if batch > MAX_GRID_Y {
            return Err(unsupported(
                context,
                format!("batch {batch} is past {MAX_GRID_Y}"),
            ));
        }
        check_len(
            context,
            element_count(context, &[batch, per_image])?,
            x.len(),
        )?;
        let (x_len, flags_len) = (x.len() as u64, flags.len() as u64);
        let per_image32 = u32_of(context, per_image)?;
        let config = LaunchConfig {
            grid_dim: (
                u32_of(
                    context,
                    per_image
                        .div_ceil(ROW_THREADS as usize)
                        .min(FINITE_MAX_BLOCKS),
                )?,
                u32_of(context, batch)?,
                1,
            ),
            block_dim: (ROW_THREADS, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut launch = stream.launch_builder(&self.finite);
        launch
            .arg(x)
            .arg(&x_len)
            .arg(&per_image32)
            .arg(&mut *flags)
            .arg(&flags_len);
        // SAFETY: the kernel is `(x: &[f32], per_image: u32, flags: &[DeviceAtomicU32])`, pointers
        // and `u64` lengths as pushed. `x` is `batch * per_image` floats and `flags` `batch` words
        // the caller zeroed on this stream; a thread reads `x` inside its image and stores 1 into
        // its image's flag with an atomic or.
        unsafe { launch.launch(config) }?;
        Ok(())
    }
}
