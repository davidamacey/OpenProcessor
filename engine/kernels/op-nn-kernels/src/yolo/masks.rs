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

use cuda_device::{DisjointSlice, kernel, thread};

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
