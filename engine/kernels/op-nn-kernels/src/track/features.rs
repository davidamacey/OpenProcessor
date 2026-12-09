// SPDX-License-Identifier: AGPL-3.0-or-later
//! Search-region crop, resample and feature channels.
//!
//! Target `t` has the region `boxes[4t..4t+4] = [left, top, width, height]` in frame pixels. Feature
//! pixel `(x, y)` of the `n x n` feature image is the mean colour of its cell of the region, a
//! `width / n` by `height / n` rectangle at `left + x * width / n`: `kx x ky` bilinear samples at the
//! centres of equal sub-cells (`kx`, `ky` the cell's size rounded up, 1 to 8, so a region much larger
//! than the feature image is box-filtered, not aliased, and one smaller is plain bilinear). Frame
//! coordinates are pixel centres at integers, clamped to the frame, so the border is replicated.
//! The channels, in order:
//!
//! - `use_cn`: ten soft colour-name memberships summing to 1, the inverse squared distance of the
//!   RGB sample (0 to 1) to the ten prototypes of `consts[0..30]`, `1 / (d2 + 0.01)^2` normalised;
//! - `use_hog`: eighteen half-wave rectified directional derivatives of the luma, `max(+g . u_k, 0)`
//!   and `max(-g . u_k, 0)` for the nine unit vectors `u_k` of `consts[30..48]`, `g` the central
//!   difference of the luma one feature pixel either side.
//!
//! Every channel is multiplied by `window` (`n * n`) and stored as a complex sample at
//! `out[((t * channels + c) * n * n + y * n + x) * 2]`, imaginary part zero.

use cuda_device::{DisjointSlice, kernel, thread};

/// The bilinear sample of colour channel `c` (0 to 255) at frame coordinate `(x, y)`, clamped.
fn sample(frame: &[u8], dims: (usize, usize, usize), x: f32, y: f32, c: usize) -> f32 {
    let (width, height, pitch) = dims;
    let xc = x.max(0.0).min((width - 1) as f32);
    let yc = y.max(0.0).min((height - 1) as f32);
    let x0 = xc as usize;
    let y0 = yc as usize;
    let x1 = if x0 + 1 < width { x0 + 1 } else { x0 };
    let y1 = if y0 + 1 < height { y0 + 1 } else { y0 };
    let fx = xc - x0 as f32;
    let fy = yc - y0 as f32;
    let p00 = f32::from(frame[y0 * pitch + x0 * 3 + c]);
    let p10 = f32::from(frame[y0 * pitch + x1 * 3 + c]);
    let p01 = f32::from(frame[y1 * pitch + x0 * 3 + c]);
    let p11 = f32::from(frame[y1 * pitch + x1 * 3 + c]);
    let top = p00 + (p10 - p00) * fx;
    let bottom = p01 + (p11 - p01) * fx;
    top + (bottom - top) * fy
}

/// Sub-samples per axis for a cell of `step` frame pixels: its size rounded up, 1 to 8. (No `ceil`:
/// that is a libdevice call and this area has none.)
fn taps(step: f32) -> usize {
    let whole = step as usize;
    let up = if (whole as f32) < step { whole + 1 } else { whole };
    if up < 1 {
        1
    } else if up > 8 {
        8
    } else {
        up
    }
}

/// The mean colour (0 to 255 per channel) of the cell of `step` frame pixels whose top-left corner is
/// `cell`, over `taps.0 x taps.1` sub-cell centres, rows first.
fn cell_rgb(
    frame: &[u8],
    dims: (usize, usize, usize),
    cell: (f32, f32),
    (step, taps): ((f32, f32), (usize, usize)),
) -> [f32; 3] {
    let (sub_x, sub_y) = (step.0 / taps.0 as f32, step.1 / taps.1 as f32);
    let (mut r, mut g, mut b) = (0.0f32, 0.0f32, 0.0f32);
    let mut j = 0usize;
    while j < taps.1 {
        let y = cell.1 + (j as f32 + 0.5) * sub_y - 0.5;
        let mut i = 0usize;
        while i < taps.0 {
            let x = cell.0 + (i as f32 + 0.5) * sub_x - 0.5;
            r += sample(frame, dims, x, y, 0);
            g += sample(frame, dims, x, y, 1);
            b += sample(frame, dims, x, y, 2);
            i += 1;
        }
        j += 1;
    }
    let count = (taps.0 * taps.1) as f32;
    [r / count, g / count, b / count]
}

/// The luma (0 to 1) of the cell at `cell`.
fn luma(
    frame: &[u8],
    dims: (usize, usize, usize),
    cell: (f32, f32),
    cell_shape: ((f32, f32), (usize, usize)),
) -> f32 {
    let [r, g, b] = cell_rgb(frame, dims, cell, cell_shape);
    (0.299 * r + 0.587 * g + 0.114 * b) * (1.0 / 255.0)
}

/// One thread per `(target, feature pixel)` over a 1-D grid of `targets * n * n` threads.
#[kernel]
#[expect(
    clippy::too_many_arguments,
    reason = "a kernel's parameter list is its launch ABI, mirrored by its launcher"
)]
pub fn track_features_f32(
    frame: &[u8],
    boxes: &[f32],
    consts: &[f32],
    window: &[f32],
    mut out: DisjointSlice<f32>,
    targets: u32,
    n: u32,
    width: u32,
    height: u32,
    pitch: u32,
    use_cn: u32,
    use_hog: u32,
) {
    let i = thread::index_1d().get();
    let n = n as usize;
    let plane = n * n;
    if i >= targets as usize * plane {
        return;
    }
    let (t, p) = (i / plane, i % plane);
    let (px, py) = (p % n, p / n);
    let dims = (width as usize, height as usize, pitch as usize);
    let (left, top) = (boxes[4 * t], boxes[4 * t + 1]);
    let step_x = boxes[4 * t + 2] / n as f32;
    let step_y = boxes[4 * t + 3] / n as f32;
    let cell = (left + px as f32 * step_x, top + py as f32 * step_y);
    let shape = ((step_x, step_y), (taps(step_x), taps(step_y)));
    let channels = 10 * use_cn as usize + 18 * use_hog as usize;
    let win = window[p];
    let base = t * channels * plane + p;
    let mut c = 0usize;
    if use_cn != 0 {
        let mean = cell_rgb(frame, dims, cell, shape);
        let r = mean[0] * (1.0 / 255.0);
        let g = mean[1] * (1.0 / 255.0);
        let b = mean[2] * (1.0 / 255.0);
        let mut total = 0.0f32;
        let mut k = 0usize;
        while k < 10 {
            let dr = r - consts[3 * k];
            let dg = g - consts[3 * k + 1];
            let db = b - consts[3 * k + 2];
            let q = dr * dr + dg * dg + db * db + 0.01;
            total += 1.0 / (q * q);
            k += 1;
        }
        k = 0;
        while k < 10 {
            let dr = r - consts[3 * k];
            let dg = g - consts[3 * k + 1];
            let db = b - consts[3 * k + 2];
            let q = dr * dr + dg * dg + db * db + 0.01;
            let member = 1.0 / (q * q) / total;
            // SAFETY: the launcher sizes `out` for `targets * channels * n * n` complex samples;
            // this thread owns the sample of channel `c` at its own feature pixel.
            unsafe {
                *out.as_mut_ptr().add((base + c * plane) * 2) = member * win;
                *out.as_mut_ptr().add((base + c * plane) * 2 + 1) = 0.0;
            }
            c += 1;
            k += 1;
        }
    }
    if use_hog != 0 {
        let gx = luma(frame, dims, (cell.0 + step_x, cell.1), shape)
            - luma(frame, dims, (cell.0 - step_x, cell.1), shape);
        let gy = luma(frame, dims, (cell.0, cell.1 + step_y), shape)
            - luma(frame, dims, (cell.0, cell.1 - step_y), shape);
        let mut k = 0usize;
        while k < 9 {
            let along = gx * consts[30 + 2 * k] + gy * consts[31 + 2 * k];
            let plus = along.max(0.0);
            let minus = (-along).max(0.0);
            // SAFETY: as above, for channels `c` and `c + 9`.
            unsafe {
                *out.as_mut_ptr().add((base + c * plane) * 2) = plus * win;
                *out.as_mut_ptr().add((base + c * plane) * 2 + 1) = 0.0;
                *out.as_mut_ptr().add((base + (c + 9) * plane) * 2) = minus * win;
                *out.as_mut_ptr().add((base + (c + 9) * plane) * 2 + 1) = 0.0;
            }
            c += 1;
            k += 1;
        }
    }
}
