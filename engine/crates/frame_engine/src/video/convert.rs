//! Decoded frame to RGB: the numbers the conversion kernels (`gpu_nn`'s `vprep`) are given and a host reference of their
//! arithmetic, line for line.
//!
//! A frame arrives as the planes NVDEC wrote: luma, then interleaved Cb Cr at half the width and
//! height. [`Conversion`] holds the studio-swing or full-swing scaling and the matrix of the
//! stream's [`ColourSpec`] (ITU-T H.273 and the Rec. 601, 709 and 2020 primaries' luma weights); the
//! kernel and `to_rgb_host` apply it the same way, so the card's output is judged against the
//! host's. A 10-bit stream is P016: the sample sits in the high bits of 16, so dividing by 256
//! puts it on the 8-bit scale and the same coefficients serve both.
//!
//! HDR streams (PQ, HLG) are converted with their own matrix and no tone mapping, as the C++
//! engine's `nvvideoconvert` did: their stills look flat, and the detectors' scores on them are
//! the model's concern.

use gpu_nn::reference::vprep::Coefficients;
use gpu_video::session::{ColourSpec, Matrix, PixelFormat};

#[cfg(any(test, feature = "test-support"))]
use super::sampling::Geometry;

/// The coefficients the kernel takes, in its argument order after the geometry.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Conversion {
    /// Luma code of black (16 for studio swing, 0 for full).
    pub y_off: f32,
    /// Scale from the luma excursion to 0 to 255.
    pub y_mul: f32,
    /// Scale from the chroma excursion to a signed 0 to 255 swing.
    pub c_mul: f32,
    /// R from Cr.
    pub rv: f32,
    /// G from Cb.
    pub gu: f32,
    /// G from Cr.
    pub gv: f32,
    /// B from Cb.
    pub bu: f32,
}

/// The luma weights of red and blue of a matrix (green is the rest).
fn weights(matrix: Matrix) -> (f64, f64) {
    match matrix {
        Matrix::Bt601 => (0.299, 0.114),
        Matrix::Bt709 => (0.2126, 0.0722),
        Matrix::Bt2020 => (0.2627, 0.0593),
    }
}

impl Conversion {
    /// The coefficients of a stream's matrix and range.
    #[must_use]
    pub fn of(spec: ColourSpec) -> Self {
        let (kr, kb) = weights(spec.matrix);
        let c = Coefficients::new(kr, kb, spec.full_range);
        Self {
            y_off: c.y_off,
            y_mul: c.y_mul,
            c_mul: c.c_mul,
            rv: c.rv,
            gu: c.gu,
            gv: c.gv,
            bu: c.bu,
        }
    }

    /// The coefficients in the order of the kernel's arguments.
    #[must_use]
    pub fn as_args(&self) -> [f32; 7] {
        [
            self.y_off, self.y_mul, self.c_mul, self.rv, self.gu, self.gv, self.bu,
        ]
    }
}

/// The source pixel, in the cut-out, of pixel `(ox, oy)` of the cut turned clockwise by `turns`
/// quarter turns: the kernel's `source_of`.
#[must_use]
pub fn source_of(ox: u32, oy: u32, turns: u32, cut_w: u32, cut_h: u32) -> (u32, u32) {
    match turns % 4 {
        1 => (oy, cut_h - 1 - ox),
        2 => (cut_w - 1 - ox, cut_h - 1 - oy),
        3 => (cut_w - 1 - oy, ox),
        _ => (ox, oy),
    }
}

/// Quarter turns of a clockwise rotation in degrees (a multiple of 90, as the request check keeps).
#[must_use]
pub fn quarter_turns(rotation_deg: i32) -> u32 {
    u32::try_from(rotation_deg.rem_euclid(360) / 90).unwrap_or(0)
}

/// How the planes of a frame lie in memory.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Planes {
    /// NV12 (bytes) or P016 (16-bit samples).
    pub format: PixelFormat,
    /// Bytes from one row to the next, of both planes.
    pub pitch: usize,
    /// Columns of the coded picture.
    pub coded_width: u32,
    /// Rows of the coded picture.
    pub coded_height: u32,
}

impl Planes {
    /// Bytes from the first luma row to the first chroma row.
    #[must_use]
    pub fn chroma_offset(&self) -> usize {
        self.pitch * self.coded_height as usize
    }

    /// Bytes of both planes.
    #[must_use]
    pub fn bytes(&self) -> usize {
        self.chroma_offset() + self.pitch * (self.coded_height as usize).div_ceil(2)
    }
}

#[cfg(any(test, feature = "test-support"))]
fn sample(planes: &[u8], format: PixelFormat, byte_offset: usize, index: usize) -> f32 {
    match format {
        PixelFormat::Nv12 => f32::from(planes[byte_offset + index]),
        PixelFormat::P016 => {
            let at = byte_offset + index * 2;
            f32::from(u16::from_le_bytes([planes[at], planes[at + 1]])) * (1.0 / 256.0)
        }
    }
}

#[cfg(any(test, feature = "test-support"))]
fn clamp_index(v: i64, hi: usize) -> usize {
    usize::try_from(v.clamp(0, hi as i64 - 1)).unwrap_or(0)
}

/// The RGB of one output pixel, as the `vprep` kernels compute it.
#[cfg(any(test, feature = "test-support"))]
fn pixel(
    planes: &[u8],
    layout: &Planes,
    cut: &Geometry,
    turns: u32,
    (ox, oy): (u32, u32),
    c: &Conversion,
) -> [u8; 3] {
    let (sx, sy) = source_of(ox, oy, turns, cut.width, cut.height);
    let (ax, ay) = (cut.left + sx, cut.top + sy);
    let row = |y: u32| y as usize * layout.pitch;
    let y = (sample(planes, layout.format, row(ay), ax as usize) - c.y_off) * c.y_mul;

    let cw = (layout.coded_width as usize).div_ceil(2);
    let ch = (layout.coded_height as usize).div_ceil(2);
    let fx = (ax as f32 + 0.5) * 0.5 - 0.5;
    let fy = (ay as f32 + 0.5) * 0.5 - 0.5;
    let (x0, y0) = (fx.floor(), fy.floor());
    let (wx, wy) = (fx - x0, fy - y0);
    let (x1, y1) = (
        clamp_index(x0 as i64 + 1, cw),
        clamp_index(y0 as i64 + 1, ch),
    );
    let (x0, y0) = (clamp_index(x0 as i64, cw), clamp_index(y0 as i64, ch));
    let base = layout.chroma_offset();
    let tap = |yy: usize, xx: usize, k: usize| {
        sample(planes, layout.format, base + yy * layout.pitch, 2 * xx + k)
    };
    let blend = |k: usize| {
        let t0 = tap(y0, x0, k) * (1.0 - wx) + tap(y0, x1, k) * wx;
        let t1 = tap(y1, x0, k) * (1.0 - wx) + tap(y1, x1, k) * wx;
        t0 * (1.0 - wy) + t1 * wy
    };
    let cb = (blend(0) - 128.0) * c.c_mul;
    let cr = (blend(1) - 128.0) * c.c_mul;
    let to_u8 = |v: f32| v.round_ties_even().clamp(0.0, 255.0) as u8;
    [
        to_u8(y + c.rv * cr),
        to_u8(y - c.gu * cb - c.gv * cr),
        to_u8(y + c.bu * cb),
    ]
}

/// The displayed frame of `planes` as interleaved RGB: the host reference of the `vprep` kernels.
///
/// `cut` is the crop (left, top, width, height) and `turns` the clockwise quarter turns; the
/// output is `cut.shown` wide and high.
#[must_use]
#[cfg(any(test, feature = "test-support"))]
pub fn to_rgb_host(
    planes: &[u8],
    layout: &Planes,
    cut: &Geometry,
    turns: u32,
    spec: ColourSpec,
) -> Vec<u8> {
    let c = Conversion::of(spec);
    let (w, h) = (cut.shown.width, cut.shown.height);
    let mut out = Vec::with_capacity(w as usize * h as usize * 3);
    for oy in 0..h {
        for ox in 0..w {
            out.extend(pixel(planes, layout, cut, turns, (ox, oy), &c));
        }
    }
    out
}

#[cfg(test)]
mod tests;
