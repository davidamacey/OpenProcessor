//! Host side of the `track` area: the correlation-filter visual tracker's kernels
//! (`engine/kernels/op-nn-kernels/src/track/`) and the host tables they take as parameters.
//!
//! Like [`super::obb`], the kernel bodies are generic over [`Real`]: `f64` is the oracle, `f32` the
//! kernel as written, the same loops in the same order. Sources, for the algorithm:
//! D. Bolme et al., "Visual Object Tracking using Adaptive Correlation Filters" (CVPR 2010; the
//! `A`, `B` moving averages and the regularised division), M. Danelljan et al., "Adaptive Color
//! Attributes for Real-Time Visual Tracking" (CVPR 2014; multi-channel correlation filters on
//! colour-name features) and A. Lukezic et al., "Discriminative Correlation Filter with Channel and
//! Spatial Reliability" (CVPR 2017; per-channel reliability weights); the sizes, window offset,
//! learning rates and sigma follow NVIDIA's Gst-nvtracker documentation, "`NvDCF` Visual Tracker"
//! (`DeepStream` 9.2). The feature channels are this engine's own (the documentation names the
//! channel counts, ten colour and eighteen gradient channels, not the lookup tables).

use super::real::Real;

/// Colour prototypes (RGB, 0 to 1) of the ten soft colour names: black, white, grey, red, green,
/// blue, yellow, orange, brown, purple. Row `k` is `consts[3k..3k+3]`.
pub const COLOR_PROTOTYPES: [[f32; 3]; 10] = [
    [0.05, 0.05, 0.05],
    [0.95, 0.95, 0.95],
    [0.50, 0.50, 0.50],
    [0.85, 0.10, 0.10],
    [0.10, 0.60, 0.15],
    [0.10, 0.20, 0.85],
    [0.95, 0.90, 0.15],
    [0.95, 0.55, 0.10],
    [0.45, 0.28, 0.12],
    [0.55, 0.20, 0.65],
];

/// Length of the constants table the feature kernel reads: ten RGB prototypes, nine direction
/// vectors.
pub const CONSTS_LEN: usize = 30 + 18;

/// The feature kernel's constants table: the colour prototypes, then `(cos, sin)` of `k * pi / 9`
/// for `k` below 9.
#[must_use]
pub fn constants() -> Vec<f32> {
    let mut table: Vec<f32> = COLOR_PROTOTYPES.iter().flatten().copied().collect();
    for k in 0..9 {
        let angle = f64::from(k) * std::f64::consts::PI / 9.0;
        table.push(angle.cos() as f32);
        table.push(angle.sin() as f32);
    }
    table
}

/// Feature image side for `featureImgSizeLevel` 1 to 5. The documentation's sides are 12, 18, 24,
/// 30 and 36; a radix-2 transform needs a power of two, so each level takes the nearest one
/// (levels 1 and 2 give 16, 3 to 5 give 32).
///
/// # Panics
///
/// When `level` is outside 1 to 5.
#[must_use]
pub fn feature_side(level: u32) -> usize {
    match level {
        1 | 2 => 16,
        3..=5 => 32,
        other => panic!("featureImgSizeLevel {other} is outside 1 to 5"),
    }
}

/// The attention window, `n * n` row-major: the product of a Hann window over the columns and a
/// Hann window over the rows whose centre is moved down by `offset_y * n` (negative moves it up);
/// zero outside the window's span.
#[must_use]
pub fn window(n: usize, offset_y: f32) -> Vec<f32> {
    let hann = |u: f64| {
        if u > 0.0 && u < 1.0 {
            0.5 * (1.0 - (2.0 * std::f64::consts::PI * u).cos())
        } else {
            0.0
        }
    };
    let side = n as f64;
    let mut out = Vec::with_capacity(n * n);
    for y in 0..n {
        let wy = hann((y as f64 + 0.5 - f64::from(offset_y) * side) / side);
        for x in 0..n {
            out.push((wy * hann((x as f64 + 0.5) / side)) as f32);
        }
    }
    out
}

/// The twiddle table of the transform: `cos(2 pi k / n)` and `sin(2 pi k / n)` interleaved for `k`
/// below `n / 2`.
#[must_use]
pub fn twiddles(n: usize) -> Vec<f32> {
    (0..n / 2)
        .flat_map(|k| {
            let angle = 2.0 * std::f64::consts::PI * k as f64 / n as f64;
            [angle.cos() as f32, angle.sin() as f32]
        })
        .collect()
}

/// The spectrum of the desired response, `n * n` complex interleaved: a Gaussian of standard
/// deviation `sigma` (feature pixels, peak 1) at the origin, wrapped on the circle, transformed.
#[must_use]
pub fn desired_spectrum(n: usize, sigma: f32) -> Vec<f32> {
    let wrap = |p: usize| p.min(n - p) as f64;
    let s = f64::from(sigma);
    let mut data = Vec::with_capacity(n * n * 2);
    for y in 0..n {
        for x in 0..n {
            let d2 = wrap(y).powi(2) + wrap(x).powi(2);
            data.push((-d2 / (2.0 * s * s)).exp());
            data.push(0.0);
        }
    }
    let tw: Vec<f64> = twiddles(n).into_iter().map(f64::from).collect();
    fft2(&mut data, &tw, n, false);
    data.into_iter().map(|v| v as f32).collect()
}

/// A frame the feature kernel reads: interleaved RGB, `pitch` bytes per row.
#[derive(Debug, Clone, Copy)]
pub struct Frame<'a> {
    /// The pixels, `height * pitch` bytes at least.
    pub data: &'a [u8],
    /// Width in pixels.
    pub width: usize,
    /// Height in pixels.
    pub height: usize,
    /// Bytes per row.
    pub pitch: usize,
}

/// What a feature batch is made of.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FeatureShape {
    /// Targets in the batch.
    pub targets: usize,
    /// Feature image side (a power of two).
    pub n: usize,
    /// The ten colour channels are on.
    pub use_cn: bool,
    /// The eighteen gradient channels are on.
    pub use_hog: bool,
}

impl FeatureShape {
    /// Channels per target.
    #[must_use]
    pub const fn channels(&self) -> usize {
        10 * self.use_cn as usize + 18 * self.use_hog as usize
    }

    /// `log2` of the side.
    #[must_use]
    pub const fn log2n(&self) -> u32 {
        self.n.trailing_zeros()
    }
}

fn max<R: Real>(a: R, b: R) -> R {
    if a > b { a } else { b }
}

fn min<R: Real>(a: R, b: R) -> R {
    if a < b { a } else { b }
}

fn k<R: Real>(value: f32) -> R {
    R::from_f32(value)
}

/// The bilinear sample of colour channel `c` (0 to 255) at frame coordinate `(x, y)`, clamped.
fn sample<R: Real>(frame: &Frame<'_>, x: R, y: R, c: usize) -> R {
    let xc = min(max(x, R::ZERO), R::from_f32((frame.width - 1) as f32));
    let yc = min(max(y, R::ZERO), R::from_f32((frame.height - 1) as f32));
    let x0 = xc.floor().to_f64() as usize;
    let y0 = yc.floor().to_f64() as usize;
    let x1 = if x0 + 1 < frame.width { x0 + 1 } else { x0 };
    let y1 = if y0 + 1 < frame.height { y0 + 1 } else { y0 };
    let fx = xc - R::from_f32(x0 as f32);
    let fy = yc - R::from_f32(y0 as f32);
    let at =
        |yy: usize, xx: usize| R::from_f32(f32::from(frame.data[yy * frame.pitch + xx * 3 + c]));
    let (p00, p10, p01, p11) = (at(y0, x0), at(y0, x1), at(y1, x0), at(y1, x1));
    let top = p00 + (p10 - p00) * fx;
    let bottom = p01 + (p11 - p01) * fx;
    top + (bottom - top) * fy
}

/// Sub-samples per axis for a cell of `step` frame pixels: its size rounded up, 1 to 8. Decided in
/// FP32 from the FP32 step, as the kernel does, so the oracle takes the same number of samples.
fn taps(step: f32) -> usize {
    let whole = step as usize;
    let up = if (whole as f32) < step {
        whole + 1
    } else {
        whole
    };
    up.clamp(1, 8)
}

/// The mean colour (0 to 255 per channel) of the cell whose top-left corner is `cell`, `step` frame
/// pixels each way, over `taps` sub-cell centres, rows first.
fn cell_rgb<R: Real>(
    frame: &Frame<'_>,
    cell: (R, R),
    (step, taps): ((R, R), (usize, usize)),
) -> [R; 3] {
    let (sub_x, sub_y) = (
        step.0 / k::<R>(taps.0 as f32),
        step.1 / k::<R>(taps.1 as f32),
    );
    let mut sum = [R::ZERO; 3];
    for j in 0..taps.1 {
        let y = cell.1 + (k::<R>(j as f32) + k(0.5)) * sub_y - k(0.5);
        for i in 0..taps.0 {
            let x = cell.0 + (k::<R>(i as f32) + k(0.5)) * sub_x - k(0.5);
            for (c, total) in sum.iter_mut().enumerate() {
                *total = *total + sample(frame, x, y, c);
            }
        }
    }
    let count = k::<R>((taps.0 * taps.1) as f32);
    sum.map(|total| total / count)
}

fn luma<R: Real>(frame: &Frame<'_>, cell: (R, R), shape: ((R, R), (usize, usize))) -> R {
    let [r, g, b] = cell_rgb(frame, cell, shape);
    (k::<R>(0.299) * r + k::<R>(0.587) * g + k::<R>(0.114) * b) * k::<R>(1.0 / 255.0)
}

/// The feature batch (`track_features_f32`): `[target][channel][n * n]` complex, interleaved.
/// `boxes` holds `[left, top, width, height]` per target in frame pixels.
///
/// # Panics
///
/// When `boxes`, `window` or `consts` is shorter than the shape reads, or the frame is empty.
#[must_use]
pub fn features<R: Real>(
    frame: &Frame<'_>,
    boxes: &[f32],
    (consts, window): (&[f32], &[f32]),
    shape: &FeatureShape,
) -> Vec<R> {
    let n = shape.n;
    let plane = n * n;
    let channels = shape.channels();
    let mut out = vec![R::ZERO; shape.targets * channels * plane * 2];
    for t in 0..shape.targets {
        let (left, top) = (k::<R>(boxes[4 * t]), k::<R>(boxes[4 * t + 1]));
        let (fx, fy) = (boxes[4 * t + 2] / n as f32, boxes[4 * t + 3] / n as f32);
        let (step_x, step_y) = (k::<R>(fx), k::<R>(fy));
        let cell_shape = ((step_x, step_y), (taps(fx), taps(fy)));
        for p in 0..plane {
            let (px, py) = (p % n, p / n);
            let cell = (
                left + k::<R>(px as f32) * step_x,
                top + k::<R>(py as f32) * step_y,
            );
            let win = k::<R>(window[p]);
            let mut c = 0;
            let mut put =
                |c: usize, value: R| out[((t * channels + c) * plane + p) * 2] = value * win;
            if shape.use_cn {
                let scale = k::<R>(1.0 / 255.0);
                let mean = cell_rgb(frame, cell, cell_shape);
                let rgb = [mean[0] * scale, mean[1] * scale, mean[2] * scale];
                let weight = |m: usize| {
                    let d = |i: usize| rgb[i] - k::<R>(consts[3 * m + i]);
                    let q = d(0) * d(0) + d(1) * d(1) + d(2) * d(2) + k(0.01);
                    R::ONE / (q * q)
                };
                let mut total = R::ZERO;
                for m in 0..10 {
                    total = total + weight(m);
                }
                for m in 0..10 {
                    put(c, weight(m) / total);
                    c += 1;
                }
            }
            if shape.use_hog {
                let gx = luma(frame, (cell.0 + step_x, cell.1), cell_shape)
                    - luma(frame, (cell.0 - step_x, cell.1), cell_shape);
                let gy = luma(frame, (cell.0, cell.1 + step_y), cell_shape)
                    - luma(frame, (cell.0, cell.1 - step_y), cell_shape);
                for m in 0..9 {
                    let along = gx * k(consts[30 + 2 * m]) + gy * k(consts[31 + 2 * m]);
                    put(c, max(along, R::ZERO));
                    put(c + 9, max(-along, R::ZERO));
                    c += 1;
                }
            }
        }
    }
    out
}

fn reverse_bits(i: usize, log2n: u32) -> usize {
    (0..log2n)
        .fold((0, i), |(r, v), _| ((r << 1) | (v & 1), v >> 1))
        .0
}

/// One pass of the transform over every row (`axis` 0) or column (`axis` 1) of `items` images of
/// `n x n` complex samples (`track_fft2_f32` runs both passes in one block per image).
///
/// # Panics
///
/// When `data` or `tw` is shorter than the pass reads, or `n` is not `1 << log2n`.
pub fn fft_lines<R: Real>(
    data: &mut [R],
    tw: &[R],
    (n, log2n): (usize, u32),
    axis: u32,
    inverse: bool,
) {
    assert_eq!(n, 1 << log2n, "the side is a power of two");
    let sign = if inverse { R::ONE } else { -R::ONE };
    let items = data.len() / (2 * n * n);
    for l in 0..items * n {
        let (item, idx) = (l / n, l % n);
        let (start, stride) = if axis == 0 {
            (item * n * n + idx * n, 1)
        } else {
            (item * n * n + idx, n)
        };
        let at = |i: usize| (start + i * stride) * 2;
        for i in 0..n {
            let j = reverse_bits(i, log2n);
            if i < j {
                data.swap(at(i), at(j));
                data.swap(at(i) + 1, at(j) + 1);
            }
        }
        let mut len = 2;
        while len <= n {
            let (half, step) = (len / 2, n / len);
            let mut block = 0;
            while block < n {
                for j in 0..half {
                    let (wr, wi) = (tw[2 * j * step], sign * tw[2 * j * step + 1]);
                    let (p, q) = (at(block + j), at(block + j + half));
                    let (qr, qi) = (data[q], data[q + 1]);
                    let (vr, vi) = (qr * wr - qi * wi, qr * wi + qi * wr);
                    let (ur, ui) = (data[p], data[p + 1]);
                    data[p] = ur + vr;
                    data[p + 1] = ui + vi;
                    data[q] = ur - vr;
                    data[q + 1] = ui - vi;
                }
                block += len;
            }
            len *= 2;
        }
        if inverse {
            let scale = R::ONE / R::from_f32(n as f32);
            for i in 0..n {
                data[at(i)] = data[at(i)] * scale;
                data[at(i) + 1] = data[at(i) + 1] * scale;
            }
        }
    }
}

/// The 2-D transform of `data` in place: rows, then columns.
///
/// # Panics
///
/// As [`fft_lines`].
pub fn fft2<R: Real>(data: &mut [R], tw: &[R], n: usize, inverse: bool) {
    let log2n = n.trailing_zeros();
    fft_lines(data, tw, (n, log2n), 0, inverse);
    fft_lines(data, tw, (n, log2n), 1, inverse);
}

/// The filter state of `slots` slots: `A` and `B` of every channel, the regularisers and the
/// channel weights.
#[derive(Debug, Clone, PartialEq)]
pub struct FilterState<R> {
    /// Channels per slot.
    pub channels: usize,
    /// Feature image side.
    pub n: usize,
    /// `A`, `[slot][channel][n * n]` complex.
    pub a: Vec<R>,
    /// `B`, `[slot][channel][n * n]` real.
    pub b: Vec<R>,
    /// `lambda`, `[slot][channel]`.
    pub lambda: Vec<R>,
    /// The channel weights, `[slot][channel]`.
    pub weights: Vec<R>,
}

impl<R: Real> FilterState<R> {
    /// `slots` zeroed slots.
    #[must_use]
    pub fn new(slots: usize, channels: usize, n: usize) -> Self {
        let plane = n * n;
        Self {
            channels,
            n,
            a: vec![R::ZERO; slots * channels * plane * 2],
            b: vec![R::ZERO; slots * channels * plane],
            lambda: vec![R::ZERO; slots * channels],
            weights: vec![R::ZERO; slots * channels],
        }
    }
}

/// Lanes of a warp.
const WARP: usize = 32;

/// Threads per block of `track_train_f32` (`op-nn-kernels` `track::filter::TRAIN_THREADS`;
/// `tests/kernel_abi.rs` keeps the two equal).
pub const TRAIN_THREADS: usize = 256;

/// What every lane holds after the xor butterfly `v + shuffle_xor(v, offset)`, `offset` from 16
/// down to 1, over the 32 lanes of a warp.
fn butterfly<R: Real>(mut lanes: [R; WARP]) -> R {
    let mut offset = WARP / 2;
    while offset > 0 {
        let previous = lanes;
        for (lane, slot) in lanes.iter_mut().enumerate() {
            *slot = previous[lane] + previous[lane ^ offset];
        }
        offset /= 2;
    }
    lanes[0]
}

/// The sum of `term(i)` for `i` below `count` as one warp adds it (`track_weights_f32`): lane `l`
/// adds the terms `l, l + 32, ...` in that order, then the xor butterfly sums the lanes.
fn warp_sum<R: Real>(count: usize, term: impl Fn(usize) -> R) -> R {
    let mut lanes = [R::ZERO; WARP];
    for (lane, slot) in lanes.iter_mut().enumerate() {
        for i in (lane..count).step_by(WARP) {
            *slot = *slot + term(i);
        }
    }
    butterfly(lanes)
}

/// The sum of `term(i)` for `i` below `count` as `track_train_f32`'s block adds it
/// (`common::block_sum`): thread `t` of [`TRAIN_THREADS`] adds `t, t + TRAIN_THREADS, ...`, each
/// warp's butterfly sums its lanes, one more butterfly sums the warps' partials (missing warps add 0).
fn block_sum<R: Real>(count: usize, term: impl Fn(usize) -> R) -> R {
    let mut partials = [R::ZERO; WARP];
    for (warp, partial) in partials.iter_mut().enumerate().take(TRAIN_THREADS / WARP) {
        let mut lanes = [R::ZERO; WARP];
        for (lane, slot) in lanes.iter_mut().enumerate() {
            for i in (warp * WARP + lane..count).step_by(TRAIN_THREADS) {
                *slot = *slot + term(i);
            }
        }
        *partial = butterfly(lanes);
    }
    butterfly(partials)
}

/// The filter update (`track_train_f32`): `x` is `[target][channel][n * n]` complex, `y` the
/// desired spectrum, `rates` the `(filter, weights)` rate pairs. `reg` scales the regulariser.
///
/// # Panics
///
/// When an operand is shorter than the batch reads or a slot is outside the state.
pub fn train<R: Real>(
    state: &mut FilterState<R>,
    (x, y): (&[R], &[R]),
    (slots, rates): (&[u32], &[f32]),
    reg: f32,
) {
    let (channels, plane) = (state.channels, state.n * state.n);
    for (t, &slot) in slots.iter().enumerate() {
        let slot = slot as usize;
        let rate = R::from_f32(rates[2 * t]);
        let keep = R::ONE - rate;
        for c in 0..channels {
            let xs = (t * channels + c) * plane;
            let at = (slot * channels + c) * plane;
            for i in 0..plane {
                let (xr, xi) = (x[(xs + i) * 2], x[(xs + i) * 2 + 1]);
                let (yr, yi) = (y[2 * i], y[2 * i + 1]);
                let (new_re, new_im) = (yr * xr + yi * xi, yi * xr - yr * xi);
                let new_b = xr * xr + xi * xi;
                let (pa, pb) = ((at + i) * 2, at + i);
                if rates[2 * t] >= 1.0 {
                    state.a[pa] = new_re;
                    state.a[pa + 1] = new_im;
                    state.b[pb] = new_b;
                } else {
                    state.a[pa] = keep * state.a[pa] + rate * new_re;
                    state.a[pa + 1] = keep * state.a[pa + 1] + rate * new_im;
                    state.b[pb] = keep * state.b[pb] + rate * new_b;
                }
            }
            let sum = block_sum(plane, |i| state.b[at + i]);
            state.lambda[slot * channels + c] =
                R::from_f32(reg) * (sum / R::from_f32(plane as f32)) + R::from_f32(1.0e-20);
        }
    }
}

/// The weighted response spectra of a batch (`track_respond_f32`): `[target][n * n]` complex.
///
/// # Panics
///
/// When an operand is shorter than the batch reads or a slot is outside the state.
#[must_use]
pub fn respond<R: Real>(state: &FilterState<R>, x: &[R], slots: &[u32]) -> Vec<R> {
    let (channels, plane) = (state.channels, state.n * state.n);
    let mut out = vec![R::ZERO; slots.len() * plane * 2];
    for (t, &slot) in slots.iter().enumerate() {
        let slot = slot as usize;
        for k in 0..plane {
            let (mut re, mut im) = (R::ZERO, R::ZERO);
            for c in 0..channels {
                let xs = (t * channels + c) * plane + k;
                let at = (slot * channels + c) * plane + k;
                let (xr, xi) = (x[xs * 2], x[xs * 2 + 1]);
                let (ar, ai) = (state.a[at * 2], state.a[at * 2 + 1]);
                let scale = state.weights[slot * channels + c]
                    / (state.b[at] + state.lambda[slot * channels + c]);
                re = re + (xr * ar - xi * ai) * scale;
                im = im + (xr * ai + xi * ar) * scale;
            }
            out[(t * plane + k) * 2] = re;
            out[(t * plane + k) * 2 + 1] = im;
        }
    }
    out
}

fn reliability<R: Real>(state: &FilterState<R>, x: &[R], (t, slot, c): (usize, usize, usize)) -> R {
    let (channels, plane) = (state.channels, state.n * state.n);
    let xs = (t * channels + c) * plane;
    let at = (slot * channels + c) * plane;
    let sum = warp_sum(plane, |k| {
        let (xr, xi) = (x[(xs + k) * 2], x[(xs + k) * 2 + 1]);
        let (ar, ai) = (state.a[(at + k) * 2], state.a[(at + k) * 2 + 1]);
        (xr * ar - xi * ai) / (state.b[at + k] + state.lambda[slot * channels + c])
    });
    max(sum / R::from_f32(plane as f32), R::ZERO)
}

/// The channel-weight update (`track_weights_f32`) after [`train`] on the same batch.
///
/// # Panics
///
/// When an operand is shorter than the batch reads or a slot is outside the state.
pub fn update_weights<R: Real>(
    state: &mut FilterState<R>,
    x: &[R],
    (slots, rates): (&[u32], &[f32]),
) {
    let channels = state.channels;
    for (t, &slot) in slots.iter().enumerate() {
        let slot = slot as usize;
        let rate = R::from_f32(rates[2 * t + 1]);
        let mut total = R::ZERO;
        for c in 0..channels {
            total = total + reliability(state, x, (t, slot, c));
        }
        for c in 0..channels {
            let fresh = if total > R::ZERO {
                reliability(state, x, (t, slot, c)) / total
            } else {
                R::ONE / R::from_f32(channels as f32)
            };
            let at = slot * channels + c;
            state.weights[at] = if rates[2 * t + 1] >= 1.0 {
                fresh
            } else {
                (R::ONE - rate) * state.weights[at] + rate * fresh
            };
        }
    }
}

/// The parabola's vertex offset and rise, as the kernel computes them.
fn vertex<R: Real>(before: R, centre: R, after: R) -> (R, R) {
    let curvature = before - k::<R>(2.0) * centre + after;
    if curvature < R::ZERO {
        let offset = min(
            max(k::<R>(0.5) * (before - after) / curvature, k(-0.5)),
            k(0.5),
        );
        (
            offset,
            k::<R>(0.5) * (after - before) * offset + k::<R>(0.5) * curvature * offset * offset,
        )
    } else {
        (R::ZERO, R::ZERO)
    }
}

/// The response maximum of each target (`track_peak_f32`): `[dx, dy, peak, 0]` per target, the
/// displacement in feature pixels and the interpolated maximum. `resp` is `[target][n * n]` complex.
///
/// # Panics
///
/// When `resp` is shorter than `targets * n * n` complex samples.
#[must_use]
pub fn peaks<R: Real>(resp: &[R], targets: usize, n: usize) -> Vec<R> {
    let mut out = Vec::with_capacity(targets * 4);
    for t in 0..targets {
        let real = |y: usize, x: usize| resp[(t * n * n + y * n + x) * 2];
        let mut best = real(0, 0);
        let (mut by, mut bx) = (0, 0);
        for y in 0..n {
            for x in 0..n {
                if real(y, x) > best {
                    best = real(y, x);
                    (by, bx) = (y, x);
                }
            }
        }
        let (left, right) = ((bx + n - 1) % n, (bx + 1) % n);
        let (up, down) = ((by + n - 1) % n, (by + 1) % n);
        let (fx, rise_x) = vertex(real(by, left), best, real(by, right));
        let (fy, rise_y) = vertex(real(up, bx), best, real(down, bx));
        let wrapped = |p: usize| {
            if p > n / 2 {
                p as f32 - n as f32
            } else {
                p as f32
            }
        };
        out.extend([
            k::<R>(wrapped(bx)) + fx,
            k::<R>(wrapped(by)) + fy,
            best + rise_x + rise_y,
            R::ZERO,
        ]);
    }
    out
}

/// [`peaks`] with the real half of each target's response map behind its peak (`track_peak_f32` with
/// a stride of `4 + n * n`): per target `[dx, dy, peak, 0]` and then the `n * n` real samples in
/// row-major order.
///
/// # Panics
///
/// When `resp` is shorter than `targets * n * n` complex samples.
#[must_use]
#[cfg(any(test, feature = "test-support"))]
pub fn peak_maps<R: Real>(resp: &[R], targets: usize, n: usize) -> Vec<R> {
    let plane = n * n;
    let mut out = Vec::with_capacity(targets * (4 + plane));
    for t in 0..targets {
        let target = &resp[t * plane * 2..(t + 1) * plane * 2];
        out.extend(peaks(target, 1, n));
        out.extend(target.as_chunks::<2>().0.iter().map(|sample| sample[0]));
    }
    out
}
