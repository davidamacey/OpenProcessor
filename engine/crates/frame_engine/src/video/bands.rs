//! The pad bands of a model input: the bytes no resample writes, which alone need the input's
//! fill (plan 06b section 9.2, test 16). A letterboxed frame leaves a band above and below it
//! (landscape) or left and right of it (portrait); filling only those, instead of the whole input
//! before the resamples overwrite most of it, saves a write of the input per call.
//!
//! The input is planar `uint8` (`[batch, channels, height, width]`); a resample writes its window
//! into three consecutive planes. A band is a rectangle of rows `pitch` bytes apart, so a band
//! that is not contiguous (left or right of a portrait frame) is one 2D fill, and bands that
//! continue one another across planes are merged.

use crate::branches::InputSpec;
use crate::kernels::Resample;

/// The planes a resample writes: red, green and blue.
const RESAMPLE_PLANES: usize = 3;

/// A rectangle of an input's bytes: `height` rows of `width` bytes, `pitch` bytes apart, from
/// `offset`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Band {
    /// The first byte, from the input's start.
    pub offset: usize,
    /// Bytes from one row to the next.
    pub pitch: usize,
    /// Bytes of a row.
    pub width: usize,
    /// Rows.
    pub height: usize,
}

/// The bands of `input` that none of `resamples` writes. When a resample does not write whole
/// planes of the input's own layout, the whole input is one band (filled as before).
#[must_use]
pub fn pad_bands(input: &InputSpec, resamples: &[Resample]) -> Vec<Band> {
    let [n, c, h, w] = input.shape.map(|d| usize::try_from(d).unwrap_or(0));
    let whole = vec![Band {
        offset: 0,
        pitch: w.max(1),
        width: w.max(1),
        height: n * c * h,
    }];
    let plane = h * w;
    if plane == 0 {
        return Vec::new();
    }
    let Some(covered) = windows(resamples, n * c, plane, w) else {
        return whole;
    };
    let mut bands = Vec::new();
    for (p, rects) in covered.iter().enumerate() {
        uncovered(rects, w, h, p * plane, &mut bands);
    }
    merge(bands)
}

/// The windows the resamples write, per plane as `[x0, y0, x1, y1]`; `None` when one does not
/// write the input's planes in its layout.
fn windows(
    resamples: &[Resample],
    planes: usize,
    plane: usize,
    w: usize,
) -> Option<Vec<Vec<[usize; 4]>>> {
    let mut covered = vec![Vec::new(); planes];
    for r in resamples {
        let [_, _, rw, rh] = r.window.map(|d| usize::try_from(d).ok());
        let (rw, rh) = (rw?, rh?);
        if usize::try_from(r.plane).ok()? != plane || usize::try_from(r.row_stride).ok()? != w {
            return None;
        }
        let (first, at) = (r.dst_offset / plane, r.dst_offset % plane);
        let (x0, y0) = (at % w, at / w);
        if x0 + rw > w || y0 * w + rh * w > plane || first + RESAMPLE_PLANES > planes {
            return None;
        }
        for rects in &mut covered[first..first + RESAMPLE_PLANES] {
            rects.push([x0, y0, x0 + rw, y0 + rh]);
        }
    }
    Some(covered)
}

/// The bands of one `w` x `h` plane at `base` outside `rects`: the plane cut into runs of rows
/// at every rectangle's top and bottom, each run's uncovered columns one band.
fn uncovered(rects: &[[usize; 4]], w: usize, h: usize, base: usize, out: &mut Vec<Band>) {
    let mut cuts: Vec<usize> = rects.iter().flat_map(|r| [r[1], r[3]]).collect();
    cuts.extend([0, h]);
    cuts.sort_unstable();
    cuts.dedup();
    for run in cuts.windows(2) {
        let (top, bottom) = (run[0], run[1]);
        let mut spans: Vec<(usize, usize)> = rects
            .iter()
            .filter(|r| r[1] <= top && r[3] >= bottom && r[0] < r[2])
            .map(|r| (r[0], r[2]))
            .collect();
        spans.sort_unstable();
        let mut x = 0;
        for (a, b) in spans.into_iter().chain([(w, w)]) {
            if a > x {
                out.push(Band {
                    offset: base + top * w + x,
                    pitch: w,
                    width: a - x,
                    height: bottom - top,
                });
            }
            x = x.max(b);
        }
    }
}

/// `bands` with every band that the next continues (same column, width and pitch, starting one
/// pitch after its last row) joined to it.
fn merge(mut bands: Vec<Band>) -> Vec<Band> {
    bands.sort_unstable_by_key(|b| (b.pitch, b.offset % b.pitch, b.width, b.offset));
    let mut out: Vec<Band> = Vec::with_capacity(bands.len());
    for b in bands {
        match out.last_mut() {
            Some(last)
                if last.pitch == b.pitch
                    && last.width == b.width
                    && last.offset + last.pitch * last.height == b.offset =>
            {
                last.height += b.height;
            }
            _ => out.push(b),
        }
    }
    out
}

#[cfg(test)]
mod tests;
