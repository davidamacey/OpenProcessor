//! Host side of the segmentation and pose kernels of the `yolo` area (`engine/kernels/op-nn-kernels/src/yolo/{convt,
//! rows_extra,kpts,masks}.rs`, card P4.1, K11).
//!
//! Like [`super::yolo`], the bodies are generic over [`Real`]: `f64` is the oracle, `f32` the kernel as
//! written. Sources, Ultralytics 8.4.220: `nn/modules/block.py` `Proto` (the transposed convolution),
//! `nn/modules/head.py` `Pose.kpts_decode` and `Pose26.kpts_decode` (the export branch) and
//! `Detect.postprocess` (the extras gathered with the box), `utils/ops.py` `process_mask` with
//! `upsample=True` and `crop_mask`; `PyTorch` `F.interpolate(mode="bilinear", align_corners=False)`. The mask
//! grid (`mask_grids`, plan 34) follows `PyTorch` `F.grid_sample(mode="bilinear", padding_mode="border",
//! align_corners=False)`.

use super::real::Real;
use super::select::NONE;
use super::yolo::Ranked;
use crate::shape::{KeypointForm, Layout, Levels, MapShape};

/// `ConvTranspose2d(c, c, 2, 2)` of `src` (`yolo_convt2_f32`): `weight` is `[tap][o][wc]` with
/// `tap = a * 2 + b`, `bias` `[o]`; dense output `[batch][2h][2w][c_out]`. The channel sum runs in
/// ascending order and the bias is added last.
pub fn convt2<R: Real>(
    shape: &MapShape,
    src: &[R],
    layout: Layout,
    (weight, bias): (&[R], &[R]),
    (c_out, wc): (usize, usize),
) -> Vec<R> {
    let MapShape { batch, h, w, c } = *shape;
    let mut out = Vec::with_capacity(batch * 4 * h * w * c_out);
    for n in 0..batch {
        for y in 0..2 * h {
            for x in 0..2 * w {
                let tap = (y % 2) * 2 + x % 2;
                for o in 0..c_out {
                    let sum = (0..c).fold(R::ZERO, |a, ch| {
                        a + src[layout.at(n, (y / 2) * w + x / 2, ch)]
                            * weight[(tap * c_out + o) * wc + ch]
                    });
                    out.push(sum + bias[o]);
                }
            }
        }
    }
    out
}

/// The anchor's level: `(x, y, stride)` of its cell.
fn cell(levels: &Levels, a: usize) -> (usize, usize, f32) {
    let level = (0..3).rev().find(|l| a >= levels.offsets[*l]).unwrap_or(0);
    let local = a - levels.offsets[level];
    (
        local % levels.widths[level],
        local / levels.widths[level],
        levels.strides[level],
    )
}

/// Decoded keypoints `[batch][anchors][nk]` from the raw ones (`yolo_kpts_f32`), keypoint-major
/// (`x, y[, v]` per keypoint); `dims` is 2 or 3.
pub fn keypoints<R: Real>(
    raw: &[R],
    (batch, anchors, nk): (usize, usize, usize),
    (dims, form): (usize, KeypointForm),
    levels: &Levels,
) -> Vec<R> {
    let half = R::from_f32(0.5);
    let two = R::from_f32(2.0);
    let mut out = Vec::with_capacity(batch * anchors * nk);
    for n in 0..batch {
        for a in 0..anchors {
            let (x, y, stride) = cell(levels, a);
            let stride = R::from_f32(stride);
            for j in 0..nk {
                let v = raw[(n * anchors + a) * nk + j];
                out.push(match j % dims {
                    2 => R::ONE / (R::ONE + (-v).exp()),
                    axis => {
                        let anchor =
                            R::from_f32(if axis == 0 { x as f32 } else { y as f32 }) + half;
                        match form {
                            KeypointForm::Plain => (v + anchor) * stride,
                            KeypointForm::Scaled => (v * two + (anchor - half)) * stride,
                        }
                    }
                });
            }
        }
    }
    out
}

/// The one-to-one rows with `e` extra columns (`yolo_rows_extra_f32`): the first six columns of
/// `rows6` (`[batch][k][6]`) and `extra[batch][anchor][e]` of the rank's anchor; dense
/// `[batch][k][6 + e]`. A rank with no candidate ([`NONE`]) has zero extras.
pub fn rows_extra(
    (rows6, extra): (&[f32], &[f32]),
    (anchors, nc, k, e): (usize, usize, usize, usize),
    (first, second): (&[Ranked], &[Ranked]),
) -> Vec<f32> {
    let mut out = Vec::with_capacity(first.len() * k * (6 + e));
    for (n, (anchor_rank, picks)) in first.iter().zip(second).enumerate() {
        for (rank, (candidate, _)) in picks.iter().enumerate() {
            out.extend_from_slice(&rows6[(n * k + rank) * 6..(n * k + rank) * 6 + 6]);
            if *candidate == NONE.0 {
                out.extend(std::iter::repeat_n(0.0, e));
                continue;
            }
            let anchor = anchor_rank[*candidate as usize / nc].0 as usize;
            out.extend_from_slice(
                &extra[(n * anchors + anchor) * e..(n * anchors + anchor + 1) * e],
            );
        }
    }
    out
}

/// The logits of every mask (`yolo_mask_logits_f32`): `protos` is the prototype map's buffer
/// (`texels` pixels of `nm` channels, `proto` its strides), `rows` the answer rows of `row_stride` columns
/// whose columns `6..6 + nm` are the coefficients; dense `[batch][k][texels]`. The sum over the
/// prototypes runs in ascending order.
pub fn mask_logits<R: Real>(
    (protos, proto): (&[R], Layout),
    (rows, row_stride): (&[R], usize),
    (batch, k, texels, nm): (usize, usize, usize, usize),
) -> Vec<R> {
    let mut out = Vec::with_capacity(batch * k * texels);
    for n in 0..batch {
        for r in 0..k {
            let coeff = (n * k + r) * row_stride + 6;
            for t in 0..texels {
                out.push((0..nm).fold(R::ZERO, |a, m| {
                    a + rows[coeff + m] * protos[proto.at(n, t, m)]
                }));
            }
        }
    }
    out
}

/// `(low, high, weight of high)` of output index `o` along an axis of `n_in` resized to `n_out`
/// (`PyTorch` `area_pixel_compute_source_index`, `align_corners=False`).
fn taps<R: Real>(o: usize, n_in: usize, n_out: usize) -> (usize, usize, R) {
    let scale = R::from_f32(n_in as f32) / R::from_f32(n_out as f32);
    let mut source = (R::from_f32(o as f32) + R::from_f32(0.5)) * scale - R::from_f32(0.5);
    if source < R::ZERO {
        source = R::ZERO;
    }
    let low = (source.floor().to_f64() as usize).min(n_in - 1);
    (
        low,
        (low + 1).min(n_in - 1),
        source - R::from_f32(low as f32),
    )
}

/// The value [`masks`] thresholds at output pixel `(y, x)`: `map`, `proto_hw` pixels, resized bilinearly
/// to `out_hw`. The weights are not negative, so of two maps it keeps the order at every pixel.
#[must_use]
pub fn mask_value<R: Real>(
    map: &[R],
    (mh, mw): (usize, usize),
    (out_h, out_w): (usize, usize),
    (y, x): (usize, usize),
) -> R {
    let (ylo, yhi, ly) = taps::<R>(y, mh, out_h);
    let (xlo, xhi, lx) = taps::<R>(x, mw, out_w);
    let at = |yy: usize, xx: usize| map[yy * mw + xx];
    let top = (R::ONE - lx) * at(ylo, xlo) + lx * at(ylo, xhi);
    let bottom = (R::ONE - lx) * at(yhi, xlo) + lx * at(yhi, xhi);
    (R::ONE - ly) * top + ly * bottom
}

/// The packed `uint8` masks `[batch][k][words]` (`yolo_masks_f32`): bilinear resize of the logits to
/// `(out_h, out_w)`, `> 0`, zero outside the box of the row (`x1 <= column < x2`, `y1 <= row < y2`) and
/// for a row whose score is not above zero; four pixels to a word, the first in the low byte.
pub fn masks<R: Real>(
    logits: &[R],
    (rows, row_stride): (&[R], usize),
    (batch, k): (usize, usize),
    (proto_hw, out_hw): ((usize, usize), (usize, usize)),
) -> Vec<u32> {
    let ((mh, mw), (out_h, out_w)) = (proto_hw, out_hw);
    let words = (out_h * out_w).div_ceil(4);
    let mut out = Vec::with_capacity(batch * k * words);
    for n in 0..batch {
        for r in 0..k {
            let row = (n * k + r) * row_stride;
            let score = rows[row + 4];
            let (x1, y1, x2, y2) = (rows[row], rows[row + 1], rows[row + 2], rows[row + 3]);
            let map = &logits[(n * k + r) * mh * mw..(n * k + r + 1) * mh * mw];
            for word in 0..words {
                let mut packed = 0u32;
                for lane in 0..4 {
                    let p = word * 4 + lane;
                    if score > R::ZERO && p < out_h * out_w {
                        let (y, x) = (p / out_w, p % out_w);
                        let (fx, fy) = (R::from_f32(x as f32), R::from_f32(y as f32));
                        if fx >= x1
                            && fx < x2
                            && fy >= y1
                            && fy < y2
                            && mask_value(map, proto_hw, out_hw, (y, x)) > R::ZERO
                        {
                            packed |= 1 << (8 * lane);
                        }
                    }
                }
                out.push(packed);
            }
        }
    }
    out
}

/// The mask of rank `r` of image `n` as `out_h * out_w` bytes (0 or 1), unpacked from `words`.
#[must_use]
pub fn unpack(words: &[u32], pixels: usize) -> Vec<u8> {
    (0..pixels)
        .map(|p| ((words[p / 4] >> (8 * (p % 4))) & 0xff) as u8)
        .collect()
}

/// The side of the mask grid of one row, in points: the grid lies over the row's own box.
#[cfg(any(test, feature = "test-support"))]
pub const MASK_GRID: usize = 160;

/// Bytes of one row's mask grid: one bit a point.
#[cfg(any(test, feature = "test-support"))]
pub const MASK_GRID_BYTES: usize = MASK_GRID * MASK_GRID / 8;

/// `(low, high, weight of high)` of grid point `at` along one axis of a box from `from` to `to` (input
/// pixels), on a prototype map of `n_map` texels laid over `n_input` pixels.
///
/// The point is the continuous input coordinate `fma(at + 0.5, (to - from) / 160, from)`. Its prototype
/// coordinate is `fma(point, n_map / n_input, -0.5)`, clamped to `0..=n_map - 1` (`grid_sample` with
/// `align_corners=False` and border padding). The point is continuous already, so `taps`, which adds the half
/// pixel to a pixel index, is not used here.
#[cfg(any(test, feature = "test-support"))]
fn grid_taps<R: Real>(
    at: usize,
    (from, to): (R, R),
    (n_map, n_input): (usize, usize),
) -> (usize, usize, R) {
    let step = (to - from) / R::from_f32(MASK_GRID as f32);
    let point = (R::from_f32(at as f32) + R::from_f32(0.5)).mul_add(step, from);
    let scale = R::from_f32(n_map as f32) / R::from_f32(n_input as f32);
    let mut source = point.mul_add(scale, -R::from_f32(0.5));
    let last = R::from_f32((n_map - 1) as f32);
    if source < R::ZERO {
        source = R::ZERO;
    }
    if source > last {
        source = last;
    }
    let low = (source.floor().to_f64() as usize).min(n_map - 1);
    (
        low,
        (low + 1).min(n_map - 1),
        source - R::from_f32(low as f32),
    )
}

/// The mask grids of the pairs `(image, rank)`, the truth `yolo_mask_grid_u8` is to match bit for bit:
/// [`MASK_GRID_BYTES`] bytes per pair, in the order of `pairs`. Point `(i, j)` (row `i`, column `j`) is bit
/// `p % 8` of byte `p / 8`, `p = i * 160 + j`, the least significant bit first.
///
/// `protos` is the prototype map's buffer (`proto` its strides) of `proto_hw` texels of `nm` channels. `rows`
/// are the answer rows `[batch][k]` of `row_stride` columns: the box `x1, y1, x2, y2` in pixels of
/// `input_hw`, and from column 6 the `nm` coefficients. The bit is set where the value is above zero (an exact
/// zero is clear, as Ultralytics' `gt_(0.0)`). The value comes from these operations, in FP32 for the kernel
/// as written:
///
/// 1. the logit of a texel: `sum = fma(coefficient[m], proto[m], sum)` from zero, `m` ascending;
/// 2. per axis the sample position of `grid_taps`: `low = floor`, `high = min(low + 1, last)`, `w` the rest;
/// 3. the tap weights `(1 - wy) * (1 - wx)`, `(1 - wy) * wx`, `wy * (1 - wx)`, `wy * wx`;
/// 4. `value = fma(weight, logit, value)` from zero over the taps in that order, which is (row, column) =
///    (low, low), (low, high), (high, low), (high, high).
///
/// The fused multiply-adds and the order are fixed because the kernel is checked `exact` against this: a
/// compiler may or may not contract `a * b + c`, and an FP32 sum in another order rounds differently. A kernel
/// that makes the four logits of a point afresh, and not the whole map first as here, does the same operations
/// and gets the same bits.
#[cfg(any(test, feature = "test-support"))]
pub fn mask_grids<R: Real>(
    (protos, proto): (&[R], Layout),
    (rows, row_stride): (&[R], usize),
    (k, nm): (usize, usize),
    (proto_hw, input_hw): ((usize, usize), (usize, usize)),
    pairs: &[(usize, usize)],
) -> Vec<u8> {
    let ((mh, mw), (in_h, in_w)) = (proto_hw, input_hw);
    let mut grids = vec![0u8; pairs.len() * MASK_GRID_BYTES];
    for (grid, &(image, rank)) in grids.chunks_mut(MASK_GRID_BYTES).zip(pairs) {
        let row = &rows[(image * k + rank) * row_stride..][..6 + nm];
        let logits: Vec<R> = (0..mh * mw)
            .map(|texel| {
                row[6..]
                    .iter()
                    .enumerate()
                    .fold(R::ZERO, |sum, (m, coefficient)| {
                        coefficient.mul_add(protos[proto.at(image, texel, m)], sum)
                    })
            })
            .collect();
        for i in 0..MASK_GRID {
            let (ylo, yhi, wy) = grid_taps(i, (row[1], row[3]), (mh, in_h));
            for j in 0..MASK_GRID {
                let (xlo, xhi, wx) = grid_taps(j, (row[0], row[2]), (mw, in_w));
                let (uy, ux) = (R::ONE - wy, R::ONE - wx);
                let value = [
                    (ylo * mw + xlo, uy * ux),
                    (ylo * mw + xhi, uy * wx),
                    (yhi * mw + xlo, wy * ux),
                    (yhi * mw + xhi, wy * wx),
                ]
                .into_iter()
                .fold(R::ZERO, |sum, (texel, weight)| {
                    weight.mul_add(logits[texel], sum)
                });
                if value > R::ZERO {
                    let point = i * MASK_GRID + j;
                    grid[point / 8] |= 1 << (point % 8);
                }
            }
        }
    }
    grids
}
