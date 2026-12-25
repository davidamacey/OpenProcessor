//! Pixel geometry and resampling weights, numerically identical to the Python engine's:
//! `src/domain/image_geometry.py` (letterbox, whole square, un-map, crop rectangle) and
//! `frame_engine/prep_geometry.py` (`blur_rect`, `filter_weights`, `stored_box_rects`) with the
//! packing of `frame_engine/prep_kernels.py` (`_weights`). Goldens generated from those
//! functions (`tests/golden/`, `scripts/codegen/frame_engine_goldens.py`) hold every function
//! here to them bit for bit.
//!
//! What makes the numbers equal: Python's `round` is round half to even
//! ([`f64::round_ties_even`]); `//` is floor division (`div_euclid` by a positive number); the
//! weights are float64 arithmetic with numpy's pairwise row sum and a cast to float32 at the end.

use std::fmt;

/// An image of no area, or a window outside the filter: the Python functions raise here.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GeometryError {
    /// A side that is not positive.
    DegenerateSize {
        /// Width in pixels.
        w: i64,
        /// Height in pixels.
        h: i64,
    },
    /// No output index in the window asked of a filter.
    EmptyWindow,
}

impl fmt::Display for GeometryError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DegenerateSize { w, h } => write!(f, "degenerate image size: ({w}, {h})"),
            Self::EmptyWindow => f.write_str("the window holds no output index"),
        }
    }
}

impl std::error::Error for GeometryError {}

/// The aspect-preserving fit of a frame into a square, pasted at an integer offset.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Letterbox {
    /// Width of the scaled frame, pixels.
    pub new_w: i64,
    /// Height of the scaled frame, pixels.
    pub new_h: i64,
    /// Pixels of padding left of the scaled frame in the square.
    pub left: i64,
    /// Pixels of padding above the scaled frame in the square.
    pub top: i64,
    /// Ratio of network pixels to frame pixels, the same on both axes.
    pub scale: f64,
    /// `left` as a float, the horizontal offset removed when mapping a box back.
    pub pad_w: f64,
    /// `top` as a float, the vertical offset removed when mapping a box back.
    pub pad_h: f64,
}

/// `letterbox_geometry`: the frame of `w` x `h` fitted into a `target` square. A margin of an odd
/// number of pixels puts the extra one on the right or bottom.
///
/// # Errors
///
/// `w` or `h` is not positive.
pub fn letterbox_geometry(w: i64, h: i64, target: i64) -> Result<Letterbox, GeometryError> {
    letterbox_rect(w, h, target, target)
}

/// [`letterbox_geometry`] into a canvas of `target_w` x `target_h`: one scale for both axes (the
/// smaller of the two fits), and the margin of each axis split on its own side of the canvas. A
/// square canvas is the same arithmetic as before, bit for bit.
///
/// # Errors
///
/// `w` or `h` is not positive.
pub fn letterbox_rect(
    w: i64,
    h: i64,
    target_w: i64,
    target_h: i64,
) -> Result<Letterbox, GeometryError> {
    if w <= 0 || h <= 0 {
        return Err(GeometryError::DegenerateSize { w, h });
    }
    let (tw, th) = (target_w as f64, target_h as f64);
    let scale = (th / h as f64).min(tw / w as f64);
    let new_w = 1.max((w as f64 * scale).round_ties_even() as i64);
    let new_h = 1.max((h as f64 * scale).round_ties_even() as i64);
    let left = (target_w - new_w).div_euclid(2);
    let top = (target_h - new_h).div_euclid(2);
    Ok(Letterbox {
        new_w,
        new_h,
        left,
        top,
        scale,
        pad_w: left as f64,
        pad_h: top as f64,
    })
}

/// The fixed input shapes a detector is lowered and captured at for video: the square the model
/// was converted at and the two rectangles that waste less compute on a wide or a tall frame. A
/// video's shape depends on its own geometry only ([`Self::of_frame`]); there is no least-recently-used
/// set and no fallback that depends on what else runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DetShape {
    /// `side` x `side`: every frame that is neither wide nor tall.
    Square,
    /// `side` wide and `short_side(side)` high: frames of aspect 5:3 or wider.
    Wide,
    /// `short_side(side)` wide and `side` high: frames of aspect 3:5 or taller.
    Tall,
}

impl DetShape {
    /// Every shape of the set, the square first.
    pub const ALL: [Self; 3] = [Self::Square, Self::Wide, Self::Tall];

    /// The shape of a frame of `w` x `h`: wide when `w / h >= 5 / 3`, tall when `w / h <= 3 / 5`,
    /// else square (integer arithmetic, so the boundaries are exact). A side that is not positive
    /// is square: the letterbox refuses it.
    pub fn of_frame(w: i64, h: i64) -> Self {
        if w > 0 && h > 0 && 3 * w >= 5 * h {
            Self::Wide
        } else if w > 0 && h > 0 && 5 * w <= 3 * h {
            Self::Tall
        } else {
            Self::Square
        }
    }

    /// The input of a detector converted at `side`, as `(height, width)`.
    pub fn hw(self, side: usize) -> (usize, usize) {
        let short = short_side(side);
        match self {
            Self::Square => (side, side),
            Self::Wide => (short, side),
            Self::Tall => (side, short),
        }
    }

    /// The input of a detector converted at `side` as `(width, height)`, the order of a canvas.
    pub fn wh(self, side: usize) -> (usize, usize) {
        let (h, w) = self.hw(side);
        (w, h)
    }
}

/// The short side of the rectangles of a detector converted at `side`: three fifths of it, down to
/// a multiple of 32 (the largest stride of the detectors), so 640 gives 384.
pub fn short_side(side: usize) -> usize {
    side * 3 / 5 / 32 * 32
}

/// The whole-frame embedding input: shorter edge to the target, centre crop.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Square {
    /// Width of the frame scaled so its shorter side is the target, pixels.
    pub new_w: i64,
    /// Height of the frame scaled so its shorter side is the target, pixels.
    pub new_h: i64,
    /// Pixels cropped from the left of the scaled frame.
    pub left: i64,
    /// Pixels cropped from the top of the scaled frame.
    pub top: i64,
}

/// `whole_square_geometry`.
///
/// # Errors
///
/// `w` or `h` is not positive.
pub fn whole_square_geometry(w: i64, h: i64, target: i64) -> Result<Square, GeometryError> {
    if w <= 0 || h <= 0 {
        return Err(GeometryError::DegenerateSize { w, h });
    }
    let scale = target as f64 / h.min(w) as f64;
    let new_w = target.max((w as f64 * scale).round_ties_even() as i64);
    let new_h = target.max((h as f64 * scale).round_ties_even() as i64);
    Ok(Square {
        new_w,
        new_h,
        left: (new_w - target).div_euclid(2),
        top: (new_h - target).div_euclid(2),
    })
}

/// The square a classifier reads from a `w x h` rectangle, as torchvision's `Resize(target)` then
/// `CenterCrop(target)` place it (the transforms of an Ultralytics classification model): the
/// shorter side to the target, the longer side cut to a whole number (not rounded), and the
/// centred window rounded half to even. [`whole_square_geometry`] rounds the other way in both.
///
/// # Errors
///
/// `w` or `h` is not positive.
pub fn classifier_square_geometry(w: i64, h: i64, target: i64) -> Result<Square, GeometryError> {
    if w <= 0 || h <= 0 {
        return Err(GeometryError::DegenerateSize { w, h });
    }
    let long = target * w.max(h) / w.min(h);
    let (new_w, new_h) = if w <= h {
        (target, long)
    } else {
        (long, target)
    };
    let offset = |new: i64| ((new - target) as f64 / 2.0).round_ties_even() as i64;
    Ok(Square {
        new_w,
        new_h,
        left: offset(new_w),
        top: offset(new_h),
    })
}

/// `undo_letterbox`: a box in network pixels back to the frame's pixels.
pub fn undo_letterbox(bbox: [f64; 4], scale: f64, pad: (f64, f64)) -> [f64; 4] {
    let (pad_w, pad_h) = pad;
    let s = scale.max(1e-6);
    let [x1, y1, x2, y2] = bbox;
    [
        (x1 - pad_w) / s,
        (y1 - pad_h) / s,
        (x2 - pad_w) / s,
        (y2 - pad_h) / s,
    ]
}

/// `crop_rect`: the integer rectangle `(x1, y1, x2, y2)` (the last two exclusive) that holds a
/// box: rounded, cut to the frame, at least one pixel wide and high.
pub fn crop_rect(bbox: [f64; 4], width: i64, height: i64) -> [i64; 4] {
    let [x1, y1, x2, y2] = bbox;
    let w = width.max(1);
    let h = height.max(1);
    let x1i = (x1.round_ties_even() as i64).max(0).min(w - 1);
    let y1i = (y1.round_ties_even() as i64).max(0).min(h - 1);
    [
        x1i,
        y1i,
        (x2.round_ties_even() as i64).max(x1i + 1).min(w),
        (y2.round_ties_even() as i64).max(y1i + 1).min(h),
    ]
}

/// `stored_box_rects`: the rectangle of each stored `bbox_norm` row (`x1, y1, x2, y2` in `[0, 1]`
/// of the oriented frame): scaled to pixels in float64, then [`crop_rect`].
pub fn stored_box_rects(boxes_norm: &[[f64; 4]], w: i64, h: i64) -> Vec<[i64; 4]> {
    boxes_norm
        .iter()
        .map(|[x1, y1, x2, y2]| {
            crop_rect(
                [x1 * w as f64, y1 * h as f64, x2 * w as f64, y2 * h as f64],
                w,
                h,
            )
        })
        .collect()
}

/// `blur_rect`: the clamped rectangle the blur sums read, or `None` when it is empty.
pub fn blur_rect(bbox: [f64; 4], w: i64, h: i64) -> Option<[i64; 4]> {
    let [bx1, by1, bx2, by2] = bbox.map(|v| v.round_ties_even() as i64);
    let (x1, x2) = (bx1.min(w).max(0), bx2.min(w).max(0));
    let (y1, y2) = (by1.min(h).max(0), by2.min(h).max(0));
    (x2 > x1 && y2 > y1).then_some([x1, y1, x2, y2])
}

/// `_round_aspect`: the floor or the ceiling of `number`, whichever `key` ranks lower (the floor
/// on a tie, as Python's `min` keeps the first), at least 1.
fn round_aspect(number: f64, key: impl Fn(f64) -> f64) -> i64 {
    let (lo, hi) = (number.floor(), number.ceil());
    let pick = if key(hi) < key(lo) { hi } else { lo };
    (pick as i64).max(1)
}

/// `fit_size`: `Image.thumbnail((side, side))`'s output size for a `width x height` image (the
/// long side fits `side`, the aspect is kept, never enlarged).
pub fn fit_size(width: i64, height: i64, side: i64) -> (i64, i64) {
    if width <= side && height <= side {
        return (width, height);
    }
    let aspect = width as f64 / height as f64;
    let s = side as f64;
    if aspect >= 1.0 {
        let key = |n: f64| {
            if n == 0.0 {
                0.0
            } else {
                (aspect - s / n).abs()
            }
        };
        (side, round_aspect(s / aspect, key))
    } else {
        (
            round_aspect(s * aspect, |n: f64| (aspect - n / s).abs()),
            side,
        )
    }
}

/// numpy's `@TYPE@_pairwise_sum` as `ndarray.sum(axis=-1)` uses it on a contiguous row, for
/// float64 (`DOUBLE`, the weights' row sums) and float32 (`FLOAT`, the OCR line's mean
/// probability): eight running sums for 8 to 128 values, halves (a multiple of 8 apart) above
/// that, in the element type throughout.
pub fn pairwise_sum<T>(a: &[T]) -> T
where
    T: Copy + Default + std::ops::Add<Output = T> + std::ops::AddAssign,
{
    let n = a.len();
    if n < 8 {
        let mut r = T::default();
        for x in a {
            r += *x;
        }
        r
    } else if n <= 128 {
        let mut r = [T::default(); 8];
        r.copy_from_slice(&a[..8]);
        let mut i = 8;
        while i < n - (n % 8) {
            for (acc, x) in r.iter_mut().zip(&a[i..i + 8]) {
                *acc += *x;
            }
            i += 8;
        }
        let mut res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        for x in &a[i..] {
            res += *x;
        }
        res
    } else {
        let mut half = n / 2;
        half -= half % 8;
        pairwise_sum(&a[..half]) + pairwise_sum(&a[half..])
    }
}

/// `filter_weights` for the triangle filter: per output index the first source tap, the tap
/// count, and the normalised weights `[out_size, kmax]` (float32, row after row).
#[derive(Debug, Clone, PartialEq)]
pub struct FilterWeights {
    /// Index of the first source tap of each output index.
    pub first: Vec<i32>,
    /// Number of source taps of each output index.
    pub count: Vec<i32>,
    /// The largest tap count, the row width of `weights`.
    pub kmax: usize,
    /// Normalised tap weights, `kmax` per output index, zero past that index's count.
    pub weights: Vec<f32>,
}

/// `filter_weights(in_size, out_size, antialias=...)`: a triangle centred on `(i + 0.5) * in / out`
/// whose support widens with the downscale factor when `antialias` (Pillow `BILINEAR`), plain
/// bilinear otherwise (OpenCV `INTER_LINEAR`).
///
/// # Errors
///
/// `out_size` is not positive.
pub fn filter_weights(
    in_size: i64,
    out_size: i64,
    antialias: bool,
) -> Result<FilterWeights, GeometryError> {
    let scale = in_size as f64 / out_size as f64;
    let stretch = if antialias { scale.max(1.0) } else { 1.0 };
    weights_of(in_size, out_size, stretch, 1.0, |u| {
        (1.0 - u.abs()).max(0.0)
    })
}

/// `np.sinc`: `sin(pi y) / (pi y)` with `y` replaced by `1e-20` at 0, as numpy computes it.
fn sinc(x: f64) -> f64 {
    let y = std::f64::consts::PI * if x == 0.0 { 1.0e-20 } else { x };
    y.sin() / y
}

/// `filter_weights(in_size, out_size, lanczos=True)`: Pillow's `LANCZOS` (`a = 3`), antialiased,
/// the weight `sinc(u) * sinc(u / 3)` inside the radius (the renditions' filter).
///
/// # Errors
/// An output size that is not positive.
pub fn lanczos_filter_weights(in_size: i64, out_size: i64) -> Result<FilterWeights, GeometryError> {
    let stretch = (in_size as f64 / out_size as f64).max(1.0);
    weights_of(in_size, out_size, stretch, 3.0, |u| {
        if u.abs() < 3.0 {
            sinc(u) * sinc(u / 3.0)
        } else {
            0.0
        }
    })
}

/// The body of `filter_weights`: taps within `radius * stretch` of each output centre, the kernel
/// at `(x - centre + 0.5) / stretch`, normalised by numpy's pairwise row sum, cast to float32.
fn weights_of(
    in_size: i64,
    out_size: i64,
    stretch: f64,
    radius: f64,
    kernel: impl Fn(f64) -> f64,
) -> Result<FilterWeights, GeometryError> {
    let n = usize::try_from(out_size).map_err(|_| GeometryError::EmptyWindow)?;
    if n == 0 {
        return Err(GeometryError::EmptyWindow);
    }
    let scale = in_size as f64 / out_size as f64;
    let support = radius * stretch;
    let centers: Vec<f64> = (0..n).map(|i| (i as f64 + 0.5) * scale).collect();
    let first: Vec<i64> = centers
        .iter()
        .map(|c| (c - support + 0.5).floor().max(0.0) as i64)
        .collect();
    let count: Vec<i64> = centers
        .iter()
        .zip(&first)
        .map(|(c, f)| ((c + support + 0.5).floor().min(in_size as f64) as i64 - f).max(0))
        .collect();
    let kmax = usize::try_from(count.iter().copied().max().unwrap_or(0).max(1)).unwrap_or(1);
    let mut w = vec![0f64; n * kmax];
    for i in 0..n {
        let row = &mut w[i * kmax..(i + 1) * kmax];
        for (k, slot) in row.iter_mut().enumerate() {
            let xs = (first[i] + k as i64) as f64;
            let u = (xs - centers[i] + 0.5) / stretch;
            *slot = if (k as i64) >= count[i] {
                0.0
            } else {
                kernel(u)
            };
        }
        let total = pairwise_sum(row);
        for v in row.iter_mut() {
            *v = if total == 0.0 { 0.0 } else { *v / total };
        }
    }
    Ok(FilterWeights {
        first: first.iter().map(|v| *v as i32).collect(),
        count: count.iter().map(|v| *v as i32).collect(),
        kmax,
        weights: w.iter().map(|v| *v as f32).collect(),
    })
}

/// One axis's filter packed as the kernels read it (`prep_kernels._weights`):
/// `first int32[n] | count int32[n] | weights float32[n * kmax]`, little endian, for the `take`
/// outputs from `left`, with what the caller sizes its scratch from.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Weights {
    /// The packed little-endian bytes the kernels read.
    pub blob: Vec<u8>,
    /// Number of output indexes in the slice.
    pub n: usize,
    /// Weights per output index.
    pub kmax: usize,
    /// The first source index any output of the slice reads.
    pub lo: i64,
    /// One past the last source index any output of the slice reads.
    pub hi: i64,
}

/// `_weights(n_in, n_out, left, take, antialias, lanczos=False)`.
///
/// # Errors
///
/// `out_size` is not positive or the slice `left .. left + take` holds no output index.
pub fn weights(
    n_in: i64,
    n_out: i64,
    left: i64,
    take: i64,
    antialias: bool,
) -> Result<Weights, GeometryError> {
    pack(&filter_weights(n_in, n_out, antialias)?, left, take)
}

/// `_weights(n_in, n_out, left, take, antialias=True, lanczos=True)`.
///
/// # Errors
/// An output size that is not positive, or a window holding no output.
pub fn lanczos_weights(
    n_in: i64,
    n_out: i64,
    left: i64,
    take: i64,
) -> Result<Weights, GeometryError> {
    pack(&lanczos_filter_weights(n_in, n_out)?, left, take)
}

/// The `take` outputs from `left` of `all`, packed.
fn pack(all: &FilterWeights, left: i64, take: i64) -> Result<Weights, GeometryError> {
    let total = all.first.len();
    let a = usize::try_from(left).unwrap_or(usize::MAX).min(total);
    let b = usize::try_from(left.saturating_add(take))
        .unwrap_or(total)
        .min(total);
    if a >= b {
        return Err(GeometryError::EmptyWindow);
    }
    let kmax = all.kmax;
    let n = b - a;
    let mut blob = Vec::with_capacity(n * (8 + 4 * kmax));
    for f in &all.first[a..b] {
        blob.extend_from_slice(&f.to_le_bytes());
    }
    for c in &all.count[a..b] {
        blob.extend_from_slice(&c.to_le_bytes());
    }
    for w in &all.weights[a * kmax..b * kmax] {
        blob.extend_from_slice(&w.to_le_bytes());
    }
    let lo = i64::from(all.first[a]);
    let hi = (a..b)
        .map(|i| i64::from(all.first[i]) + i64::from(all.count[i]))
        .max()
        .unwrap_or(lo);
    Ok(Weights {
        blob,
        n,
        kmax,
        lo,
        hi,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_wide_photo_is_fitted_and_centred_with_the_odd_pixel_below() {
        let lb = letterbox_geometry(640, 480, 640).expect("geometry");
        assert_eq!((lb.new_w, lb.new_h, lb.left, lb.top), (640, 480, 0, 80));
        assert_eq!((lb.scale, lb.pad_w, lb.pad_h), (1.0, 0.0, 80.0));
        let odd = letterbox_geometry(100, 99, 224).expect("geometry");
        assert_eq!((odd.new_w, odd.new_h, odd.left, odd.top), (224, 222, 0, 1));
        assert_eq!(
            letterbox_geometry(0, 5, 224),
            Err(GeometryError::DegenerateSize { w: 0, h: 5 })
        );
        assert_eq!(
            letterbox_geometry(5, -1, 224),
            Err(GeometryError::DegenerateSize { w: 5, h: -1 })
        );
    }

    /// A frame box mapped into the canvas the way the resample places the frame.
    fn into_canvas(b: [f64; 4], lb: &Letterbox) -> [f64; 4] {
        [
            b[0] * lb.scale + lb.pad_w,
            b[1] * lb.scale + lb.pad_h,
            b[2] * lb.scale + lb.pad_w,
            b[3] * lb.scale + lb.pad_h,
        ]
    }

    fn assert_close(got: [f64; 4], want: [f64; 4], what: &str) {
        for (g, w) in got.iter().zip(want) {
            assert!((g - w).abs() < 1e-9, "{what}: {got:?} against {want:?}");
        }
    }

    #[test]
    fn a_landscape_frame_in_a_wide_canvas_keeps_the_width_and_pads_above_and_below() {
        let lb = letterbox_rect(1920, 1080, 640, 384).expect("geometry");
        assert_eq!((lb.new_w, lb.new_h, lb.left, lb.top), (640, 360, 0, 12));
        assert_eq!(lb.scale, 640.0 / 1920.0);
        assert_eq!((lb.pad_w, lb.pad_h), (0.0, 12.0));
        let frame = [100.0, 200.0, 900.0, 700.0];
        assert_close(
            undo_letterbox(into_canvas(frame, &lb), lb.scale, (lb.pad_w, lb.pad_h)),
            frame,
            "landscape",
        );
    }

    #[test]
    fn a_portrait_frame_in_a_tall_canvas_keeps_the_height_and_pads_left_and_right() {
        let lb = letterbox_rect(1080, 1920, 384, 640).expect("geometry");
        assert_eq!((lb.new_w, lb.new_h, lb.left, lb.top), (360, 640, 12, 0));
        assert_eq!((lb.pad_w, lb.pad_h), (12.0, 0.0));
        let frame = [10.0, 20.0, 700.0, 1500.0];
        assert_close(
            undo_letterbox(into_canvas(frame, &lb), lb.scale, (lb.pad_w, lb.pad_h)),
            frame,
            "portrait",
        );
    }

    #[test]
    fn the_axis_that_does_not_fit_is_the_one_that_is_padded_and_an_odd_margin_goes_below_or_right()
    {
        // 4:3 in 640 x 384: the height binds, the width has 128 pixels of margin
        let lb = letterbox_rect(1000, 750, 640, 384).expect("geometry");
        assert_eq!((lb.new_w, lb.new_h, lb.left, lb.top), (512, 384, 64, 0));
        // 1000 x 501: the height rounds to 321 of 384, 63 pixels of margin, the extra one below
        let odd = letterbox_rect(1000, 501, 640, 384).expect("geometry");
        assert_eq!((odd.new_w, odd.new_h, odd.left, odd.top), (640, 321, 0, 31));
        // 501 x 1000 in 384 x 640: the same on the other axis
        let tall = letterbox_rect(501, 1000, 384, 640).expect("geometry");
        assert_eq!(
            (tall.new_w, tall.new_h, tall.left, tall.top),
            (321, 640, 31, 0)
        );
    }

    #[test]
    fn a_square_canvas_through_the_rect_form_is_the_square_form_to_the_bit() {
        for (w, h, t) in [(640, 480, 640), (100, 99, 224), (2, 1, 5), (1, 1, 32)] {
            assert_eq!(
                letterbox_rect(w, h, t, t).expect("rect"),
                letterbox_geometry(w, h, t).expect("square")
            );
        }
    }

    #[test]
    fn every_frame_fits_its_canvas_and_maps_back_on_all_three_shapes() {
        for (tw, th) in [(640, 640), (640, 384), (384, 640)] {
            for (w, h) in [
                (1920, 1080),
                (1080, 1920),
                (3840, 2160),
                (1001, 563),
                (563, 1001),
                (640, 640),
                (17, 3),
                (3, 17),
                (4, 3),
            ] {
                let lb = letterbox_rect(w, h, tw, th).expect("geometry");
                assert!(lb.new_w <= tw && lb.new_h <= th, "{w}x{h} in {tw}x{th}");
                assert!(lb.left >= 0 && lb.top >= 0);
                assert!(
                    lb.new_w == tw || lb.new_h == th || lb.new_w == 1 || lb.new_h == 1,
                    "one axis fills the canvas: {w}x{h} in {tw}x{th}"
                );
                let frame = [0.0, 0.0, w as f64, h as f64];
                assert_close(
                    undo_letterbox(into_canvas(frame, &lb), lb.scale, (lb.pad_w, lb.pad_h)),
                    frame,
                    "round trip",
                );
            }
        }
    }

    #[test]
    fn a_frames_shape_depends_on_its_own_aspect_only_with_exact_boundaries() {
        let of = DetShape::of_frame;
        assert_eq!(of(1920, 1080), DetShape::Wide);
        assert_eq!(of(1080, 1920), DetShape::Tall);
        assert_eq!(of(1000, 750), DetShape::Square);
        assert_eq!(of(640, 640), DetShape::Square);
        // exactly 5:3 is wide, exactly 3:5 is tall; one pixel inside either is square
        assert_eq!(of(500, 300), DetShape::Wide);
        assert_eq!(of(499, 300), DetShape::Square);
        assert_eq!(of(300, 500), DetShape::Tall);
        assert_eq!(of(301, 500), DetShape::Square);
        assert_eq!(of(0, 5), DetShape::Square);
        assert_eq!(of(5, -1), DetShape::Square);
        // the answer is a function of the frame alone: asking in any order, or after other frames,
        // gives the same shape
        let frames = [
            (1920, 1080),
            (1080, 1920),
            (1000, 750),
            (3840, 1080),
            (9, 16),
        ];
        let first: Vec<_> = frames.iter().map(|&(w, h)| of(w, h)).collect();
        let backwards: Vec<_> = frames.iter().rev().map(|&(w, h)| of(w, h)).collect();
        let mut again = backwards;
        again.reverse();
        assert_eq!(first, again);
    }

    #[test]
    fn the_shape_set_of_a_detector_is_the_square_and_the_two_rectangles_of_three_fifths() {
        assert_eq!(DetShape::Square.hw(640), (640, 640));
        assert_eq!(DetShape::Wide.hw(640), (384, 640));
        assert_eq!(DetShape::Tall.hw(640), (640, 384));
        assert_eq!(DetShape::Wide.wh(640), (640, 384));
        assert_eq!(short_side(1280), 768);
        for side in [320, 480, 640, 960, 1280] {
            for shape in DetShape::ALL {
                let (h, w) = shape.hw(side);
                assert!(h % 32 == 0 && w % 32 == 0, "{shape:?} at {side}: {h}x{w}");
            }
        }
    }

    #[test]
    fn rounding_is_to_even_as_pythons_round_is() {
        // 2 x 1 into 5: scale 2.5, so the height is 2.5 pixels and Python's round gives 2
        let lb = letterbox_geometry(2, 1, 5).expect("geometry");
        assert_eq!(
            (lb.new_w, lb.new_h, lb.left, lb.top, lb.scale),
            (5, 2, 0, 1, 2.5)
        );
        let tiny = letterbox_geometry(5, 1, 2).expect("geometry");
        assert_eq!(
            (tiny.new_w, tiny.new_h),
            (2, 1),
            "a side never falls below one pixel"
        );
        assert_eq!(2.5f64.round_ties_even(), 2.0);
        assert_eq!(3.5f64.round_ties_even(), 4.0);
        assert_eq!((-0.5f64).round_ties_even(), 0.0);
    }

    #[test]
    fn the_square_takes_the_shorter_edge_and_centres_the_longer() {
        let sq = whole_square_geometry(640, 480, 336).expect("geometry");
        assert_eq!((sq.new_w, sq.new_h, sq.left, sq.top), (448, 336, 56, 0));
        assert_eq!(
            whole_square_geometry(1, 1, 336).expect("geometry").new_w,
            336
        );
        assert!(whole_square_geometry(0, 1, 336).is_err());
    }

    /// Reference values: torchvision 0.29 `Resize(size)` then `CenterCrop(size)` of a `w x h`
    /// picture.
    #[test]
    fn the_classifiers_square_is_torchvisions() {
        // (w, h, size) -> (new_w, new_h, left, top)
        let cases = [
            ((100, 133, 224), (224, 297, 0, 36)),
            ((300, 200, 224), (336, 224, 56, 0)),
            ((224, 299, 224), (224, 299, 0, 38)),
            ((640, 480, 224), (298, 224, 37, 0)),
            ((57, 91, 224), (224, 357, 0, 66)),
            ((3, 1000, 32), (32, 10666, 0, 5317)),
        ];
        for ((w, h, size), want) in cases {
            let sq = classifier_square_geometry(w, h, size).expect("geometry");
            assert_eq!((sq.new_w, sq.new_h, sq.left, sq.top), want, "{w}x{h}");
        }
        assert!(classifier_square_geometry(4, 0, 224).is_err());
    }

    #[test]
    fn a_box_is_unmapped_and_cut_to_the_frame() {
        assert_eq!(
            undo_letterbox([100.0, 180.0, 200.0, 280.0], 0.5, (0.0, 80.0)),
            [200.0, 200.0, 400.0, 400.0]
        );
        assert_eq!(
            undo_letterbox([1.0, 1.0, 2.0, 2.0], 0.0, (0.0, 0.0)),
            [1e6, 1e6, 2e6, 2e6]
        );
        assert_eq!(crop_rect([-3.0, 10.4, 5.5, 10.5], 100, 50), [0, 10, 6, 11]);
        assert_eq!(
            crop_rect([99.6, 49.6, 200.0, 200.0], 100, 50),
            [99, 49, 100, 50]
        );
        assert_eq!(crop_rect([0.0, 0.0, 0.0, 0.0], 0, 0), [0, 0, 1, 1]);
        assert_eq!(
            stored_box_rects(&[[0.1, 0.2, 0.3, 0.4]], 100, 50),
            vec![[10, 10, 30, 20]]
        );
        assert_eq!(blur_rect([-5.0, 2.4, 50.0, 2.4], 10, 10), None);
        assert_eq!(
            blur_rect([-5.0, 2.4, 50.0, 8.6], 10, 10),
            Some([0, 2, 10, 9])
        );
    }

    #[test]
    fn a_two_to_one_downscale_has_the_triangle_filters_taps() {
        let f = filter_weights(4, 2, true).expect("weights");
        assert_eq!(
            (f.kmax, f.first.as_slice(), f.count.as_slice()),
            (3, [0, 1].as_slice(), [3, 3].as_slice())
        );
        assert_eq!(
            f.weights[..3],
            [0.428_571_43_f32, 0.428_571_43, 0.142_857_15]
        );
        assert_eq!(
            f.weights[3..],
            [0.142_857_15_f32, 0.428_571_43, 0.428_571_43]
        );
        let plain = filter_weights(4, 2, false).expect("weights");
        assert_eq!(
            (plain.kmax, plain.first.as_slice()),
            (2, [0, 2].as_slice()),
            "the support does not widen"
        );
        assert_eq!(filter_weights(4, 0, true), Err(GeometryError::EmptyWindow));
    }

    #[test]
    fn the_packed_set_is_first_count_then_weights_for_the_asked_window() {
        let w = weights(10, 5, 1, 3, true).expect("weights");
        assert_eq!((w.n, w.kmax), (3, 4));
        assert_eq!(w.blob.len(), 3 * 4 + 3 * 4 + 3 * 4 * 4);
        assert_eq!(
            i32::from_le_bytes(w.blob[0..4].try_into().expect("4 bytes")),
            w.lo as i32
        );
        assert!(w.hi > w.lo);
        assert_eq!(weights(10, 5, 5, 3, true), Err(GeometryError::EmptyWindow));
        assert_eq!(weights(10, 5, 4, 100, true).expect("clamped").n, 1);
    }

    #[test]
    fn the_pairwise_sum_matches_a_plain_sum_on_exact_values_and_splits_long_rows() {
        let ones: Vec<f64> = vec![1.0; 300];
        assert_eq!(pairwise_sum(&ones), 300.0);
        assert_eq!(pairwise_sum(&ones[..7]), 7.0);
        assert_eq!(pairwise_sum(&ones[..100]), 100.0);
        assert_eq!(pairwise_sum::<f64>(&[]), 0.0);
    }
}
