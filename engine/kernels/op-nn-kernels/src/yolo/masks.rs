// SPDX-License-Identifier: AGPL-3.0-or-later
//! Instance masks from mask coefficients and prototypes (card P4.1, K11), Ultralytics 8.4.220
//! `utils/ops.py` `process_mask(protos, masks_in, bboxes, shape, upsample=True)`, the call of the
//! segmentation predictor and of the exported model's consumers:
//!
//! 1. [`yolo_mask_logits_f32`]: `masks_in @ protos.view(c, -1)`, one `[mh * mw]` map of logits per
//!    detection;
//! 2. [`yolo_masks_f32`]: `F.interpolate(masks, shape, mode="bilinear")` (`align_corners=False`),
//!    `> 0` (the sigmoid's 0.5), `crop_mask` (zero outside the box, `x1 <= column < x2`, `y1 <= row < y2`
//!    with the box in input pixels), written as `uint8` four to a word, little-endian.
//!
//! Ultralytics binarizes the logits (`gt_(0.0)`), so no sigmoid is evaluated: `sigmoid(v) > 0.5` is
//! `v > 0`. A detection with a score of zero (the padding of the suppression's fixed-size output) has
//! an empty mask. Bilinear source index of output `o` along an axis of `n_in` over `n_out`:
//! `max((o + 0.5) * (n_in / n_out) - 0.5, 0)`, between its floor and the next, the last repeating
//! (PyTorch `area_pixel_compute_source_index`, `align_corners=False`, no cubic).
//!
//! [`yolo_mask_grid_u8`] is the other mask form (plan 34, "The mask form"): a [`MASK_GRID`] x [`MASK_GRID`]
//! grid of bits laid over each asked row's own box, sampled from the prototypes as PyTorch's
//! `grid_sample(mode="bilinear", padding_mode="border", align_corners=False)` does, with no logits buffer.

use cuda_device::{DisjointSlice, kernel, thread};

/// The side of the mask grid of one row, in points.
pub const MASK_GRID: usize = 160;
/// Bytes of one row's mask grid: one bit a point.
pub const MASK_GRID_BYTES: usize = MASK_GRID * MASK_GRID / 8;
/// Bytes of one row of points: a byte never holds points of two rows.
const GRID_ROW_BYTES: usize = MASK_GRID / 8;

/// `logits[n][r][t] = sum_m coeff(n, r, m) * protos[n][t][m]` over the prototype texels `t`; the
/// coefficients are columns `6..6 + nm` of row `r` of the answer rows. One thread per
/// `(image, rank, texel)`, `batch * k * texels` threads; the sum runs over `m` ascending.
#[kernel]
#[expect(
    clippy::too_many_arguments,
    reason = "a kernel's parameter list is its launch ABI, mirrored by its launcher"
)]
pub fn yolo_mask_logits_f32(
    protos: &[f32],
    rows: &[f32],
    mut logits: DisjointSlice<f32>,
    batch: u32,
    k: u32,
    texels: u32,
    nm: u32,
    row_stride: u32,
    proto_pix: u32,
    proto_img: u32,
) {
    let i = thread::index_1d().get();
    let (k, texels, nm) = (k as usize, texels as usize, nm as usize);
    if i >= batch as usize * k * texels {
        return;
    }
    let (t, rest) = (i % texels, i / texels);
    let (rank, image) = (rest % k, rest / k);
    let coeff = (image * k + rank) * row_stride as usize + 6;
    let proto = image * proto_img as usize + t * proto_pix as usize;
    let mut acc = 0.0f32;
    let mut m = 0;
    while m < nm {
        acc += rows[coeff + m] * protos[proto + m];
        m += 1;
    }
    // SAFETY: `i` is below the `batch * k * texels` logits the launcher sized `logits` for; this
    // thread owns element `i`.
    unsafe { *logits.as_mut_ptr().add(i) = acc };
}

/// The source taps of output index `o`: `(low, high, weight of high)`.
#[inline(always)]
fn taps(o: usize, n_in: usize, n_out: usize) -> (usize, usize, f32) {
    let scale = n_in as f32 / n_out as f32;
    let source = ((o as f32 + 0.5) * scale - 0.5).max(0.0);
    let low = (source as usize).min(n_in - 1);
    (low, (low + 1).min(n_in - 1), source - low as f32)
}

/// One thread per `(image, rank, word)`: the four masks pixels `4 * word .. 4 * word + 4` of the
/// `out_h * out_w` map, packed little-endian; `words` words per mask. `rows` are the answer rows
/// (`[x1, y1, x2, y2, score, ...]`); the words are written at column `word_col` of the answer's rows.
#[kernel]
#[expect(
    clippy::too_many_arguments,
    reason = "a kernel's parameter list is its launch ABI, mirrored by its launcher"
)]
pub fn yolo_masks_f32(
    logits: &[f32],
    rows: &[f32],
    mut out: DisjointSlice<u32>,
    batch: u32,
    k: u32,
    mh: u32,
    mw: u32,
    out_h: u32,
    out_w: u32,
    words: u32,
    row_stride: u32,
    word_col: u32,
) {
    let i = thread::index_1d().get();
    let (k, words) = (k as usize, words as usize);
    if i >= batch as usize * k * words {
        return;
    }
    let (word, rest) = (i % words, i / words);
    let (rank, image) = (rest % k, rest / k);
    let (mh, mw, out_h, out_w) = (mh as usize, mw as usize, out_h as usize, out_w as usize);
    let row = (image * k + rank) * row_stride as usize;
    let score = rows[row + 4];
    let (x1, y1, x2, y2) = (rows[row], rows[row + 1], rows[row + 2], rows[row + 3]);
    let map = (image * k + rank) * mh * mw;
    let mut packed = 0u32;
    let mut lane = 0;
    while lane < 4 {
        let p = word * 4 + lane;
        if score > 0.0 && p < out_h * out_w {
            let (y, x) = (p / out_w, p % out_w);
            let (fx, fy) = (x as f32, y as f32);
            if fx >= x1 && fx < x2 && fy >= y1 && fy < y2 {
                let (y0, y1i, ly) = taps(y, mh, out_h);
                let (x0, x1i, lx) = taps(x, mw, out_w);
                let top =
                    (1.0 - lx) * logits[map + y0 * mw + x0] + lx * logits[map + y0 * mw + x1i];
                let bottom =
                    (1.0 - lx) * logits[map + y1i * mw + x0] + lx * logits[map + y1i * mw + x1i];
                if (1.0 - ly) * top + ly * bottom > 0.0 {
                    packed |= 1u32 << (8 * lane);
                }
            }
        }
        lane += 1;
    }
    // SAFETY: `i` is below the `batch * k * words` words the launcher sized `out` for (rows of
    // `row_stride` words from column `word_col`); this thread owns word `(image, rank, word)`.
    unsafe {
        *out.as_mut_ptr()
            .add((image * k + rank) * row_stride as usize + word_col as usize + word) = packed;
    }
}

/// `(low, high, weight of high)` of grid point `at` along one axis of a box that starts at input pixel
/// `from` and whose points are `step` pixels apart, on a prototype map of `n_map` texels with `scale` texels
/// per input pixel: `grid_taps` of the host reference (`gpu_nn::reference::segpose`), operation for
/// operation. The point is a continuous coordinate already, so [`taps`], which adds the half pixel to a
/// pixel index, is not used.
#[inline(always)]
fn grid_taps(at: usize, from: f32, step: f32, scale: f32, n_map: usize) -> (usize, usize, f32) {
    let point = (at as f32 + 0.5).mul_add(step, from);
    let mut source = point.mul_add(scale, -0.5);
    let last = (n_map - 1) as f32;
    // Two `if`s, not `max` and `min`: the reference's clamp, which passes a NaN on to a clear bit.
    if source < 0.0 {
        source = 0.0;
    }
    if source > last {
        source = last;
    }
    let low = (source as usize).min(n_map - 1);
    (low, (low + 1).min(n_map - 1), source - low as f32)
}

/// The mask grids of the `(image, rank)` pairs of `pairs` (two words each), [`MASK_GRID_BYTES`] bytes per
/// pair in the pairs' order. Point `(i, j)` is bit `p % 8` of byte `p / 8` of its grid, `p = i * 160 + j`,
/// set where the sample is above zero. `rows` are the answer rows `[batch][k]` of `row_stride` columns: the
/// box `x1, y1, x2, y2` in pixels of the `input_h` x `input_w` input, and from column 6 the `nm`
/// coefficients. `protos` is the FP32 prototype map of `mh` x `mw` texels of `nm` channels.
///
/// **One thread per output byte**, `pairs * MASK_GRID_BYTES` of them. A row of points is 20 whole bytes, so
/// the thread's eight points share their row taps, and no two threads write one byte: no atomic, no shared
/// word and no reduction whose order could vary.
///
/// The bytes are `gpu_nn::reference::segpose::mask_grids` of `f32` to the bit (tolerance class `exact`). So
/// the multiply-adds are written as `mul_add` (`fma.rn.f32`), the divisions stay divisions (`div.rn.f32`)
/// and no product feeds a `+` or `-`, which the compiler may fuse. The four texel logits of a point are
/// summed side by side in registers, each over `m` ascending; the taps are then added in the order (row,
/// column) = (low, low), (low, high), (high, low), (high, high).
#[kernel]
#[expect(
    clippy::too_many_arguments,
    reason = "a kernel's parameter list is its launch ABI, mirrored by its launcher"
)]
pub fn yolo_mask_grid_u8(
    protos: &[f32],
    rows: &[f32],
    pairs: &[u32],
    mut grids: DisjointSlice<u8>,
    k: u32,
    mh: u32,
    mw: u32,
    input_h: u32,
    input_w: u32,
    nm: u32,
    row_stride: u32,
    proto_pix: u32,
    proto_img: u32,
) {
    let i = thread::index_1d().get();
    let (pair, byte) = (i / MASK_GRID_BYTES, i % MASK_GRID_BYTES);
    if pair >= pairs.len() / 2 {
        return;
    }
    let (image, rank) = (pairs[2 * pair] as usize, pairs[2 * pair + 1] as usize);
    let (mh, mw, nm) = (mh as usize, mw as usize, nm as usize);
    let proto_pix = proto_pix as usize;
    let row = (image * k as usize + rank) * row_stride as usize;
    let (x1, y1, x2, y2) = (rows[row], rows[row + 1], rows[row + 2], rows[row + 3]);
    let coeff = row + 6;

    let side = MASK_GRID as f32;
    let (step_x, step_y) = ((x2 - x1) / side, (y2 - y1) / side);
    let (scale_x, scale_y) = (mw as f32 / input_w as f32, mh as f32 / input_h as f32);
    let (ylo, yhi, wy) = grid_taps(byte / GRID_ROW_BYTES, y1, step_y, scale_y, mh);
    let uy = 1.0 - wy;
    let first = byte % GRID_ROW_BYTES * 8;
    let map = image * proto_img as usize;

    let mut bits = 0u32;
    let mut bit = 0;
    while bit < 8 {
        let (xlo, xhi, wx) = grid_taps(first + bit, x1, step_x, scale_x, mw);
        let ux = 1.0 - wx;
        let at00 = map + (ylo * mw + xlo) * proto_pix;
        let at01 = map + (ylo * mw + xhi) * proto_pix;
        let at10 = map + (yhi * mw + xlo) * proto_pix;
        let at11 = map + (yhi * mw + xhi) * proto_pix;
        let (mut l00, mut l01, mut l10, mut l11) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
        let mut m = 0;
        while m < nm {
            let c = rows[coeff + m];
            l00 = c.mul_add(protos[at00 + m], l00);
            l01 = c.mul_add(protos[at01 + m], l01);
            l10 = c.mul_add(protos[at10 + m], l10);
            l11 = c.mul_add(protos[at11 + m], l11);
            m += 1;
        }
        let mut value = (uy * ux).mul_add(l00, 0.0);
        value = (uy * wx).mul_add(l01, value);
        value = (wy * ux).mul_add(l10, value);
        value = (wy * wx).mul_add(l11, value);
        if value > 0.0 {
            bits |= 1u32 << bit;
        }
        bit += 1;
    }
    // SAFETY: `pair` is below the pairs' count, so `i` is below the `pairs * MASK_GRID_BYTES` bytes the
    // launcher checked `grids` for; this thread owns byte `i`.
    unsafe { *grids.as_mut_ptr().add(i) = bits as u8 };
}
