//! Host form of the video-prep kernels (plan 06 K4, `engine/kernels/op-nn-kernels/src/vprep/`): the
//! conversion of a decoded NV12 or P016 frame to interleaved RGB, as the kernels compute it.
//!
//! The arithmetic is the kernels': the colour is `y + coefficient * chroma` with the product not
//! rounded first (`f32::mul_add`, as the cubin of `video.cu` and the kernels fuse it), the green
//! one the chain `(y - gu * cb) - gv * cr`; everything before it is exact in FP32 or a plain
//! subtraction then multiplication. The sample positions of the chroma are the floor and the
//! fraction of `a / 2 - 0.25` in integers, which is what the FP32 expression
//! `(a + 0.5) * 0.5 - 0.5` gives for every coordinate below 2^22.

/// The sample format of the two planes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Format {
    /// 8-bit luma, then interleaved 8-bit Cb Cr at half the width and height.
    Nv12,
    /// The same with 16-bit little-endian samples, the value in the high bits.
    P016,
}

impl Format {
    /// Bytes of one sample.
    #[must_use]
    pub const fn bytes(self) -> usize {
        match self {
            Self::Nv12 => 1,
            Self::P016 => 2,
        }
    }
}

/// How the planes of a frame lie in memory.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Layout {
    /// The sample format.
    pub format: Format,
    /// Bytes from one row to the next, of both planes.
    pub pitch: usize,
    /// Columns of the coded picture.
    pub coded_width: u32,
    /// Rows of the coded picture.
    pub coded_height: u32,
}

impl Layout {
    /// Bytes from the first luma row to the first chroma row.
    #[must_use]
    pub const fn chroma_offset(&self) -> usize {
        self.pitch * self.coded_height as usize
    }

    /// Bytes of both planes.
    #[must_use]
    pub const fn bytes(&self) -> usize {
        self.chroma_offset() + self.pitch * (self.coded_height as usize).div_ceil(2)
    }
}

/// The crop of the coded picture that is shown: left, top, width and height in samples.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Cut {
    /// First column.
    pub left: u32,
    /// First row.
    pub top: u32,
    /// Width.
    pub width: u32,
    /// Height.
    pub height: u32,
}

impl Cut {
    /// The size of the output when the cut is turned clockwise by `turns` quarter turns: width and
    /// height, swapped for an odd number.
    #[must_use]
    pub const fn shown(&self, turns: u32) -> (u32, u32) {
        if turns % 2 == 1 {
            (self.height, self.width)
        } else {
            (self.width, self.height)
        }
    }
}

/// The colour coefficients the kernels take, in their argument order after the geometry.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Coefficients {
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

impl Coefficients {
    /// The coefficients of a matrix given by the luma weights of red and blue (ITU-T H.273: Rec. 601
    /// 0.299 and 0.114, Rec. 709 0.2126 and 0.0722, Rec. 2020 0.2627 and 0.0593) and a range.
    #[must_use]
    pub fn new(kr: f64, kb: f64, full_range: bool) -> Self {
        let kg = 1.0 - kr - kb;
        let (y_off, y_mul, c_mul) = if full_range {
            (0.0, 1.0, 1.0)
        } else {
            (16.0, 255.0 / 219.0, 255.0 / 224.0)
        };
        Self {
            y_off,
            y_mul: y_mul as f32,
            c_mul: c_mul as f32,
            rv: (2.0 * (1.0 - kr)) as f32,
            gu: (2.0 * kb * (1.0 - kb) / kg) as f32,
            gv: (2.0 * kr * (1.0 - kr) / kg) as f32,
            bu: (2.0 * (1.0 - kb)) as f32,
        }
    }

    /// The seven values in the order of the kernels' arguments.
    #[must_use]
    pub fn as_args(&self) -> [f32; 7] {
        [
            self.y_off, self.y_mul, self.c_mul, self.rv, self.gu, self.gv, self.bu,
        ]
    }
}

/// The source pixel, in the cut-out, of output pixel `(ox, oy)`: the cut turned clockwise by `turns`
/// quarter turns (0 to 3).
#[must_use]
pub const fn source_of(ox: u32, oy: u32, turns: u32, cut_w: u32, cut_h: u32) -> (u32, u32) {
    match turns {
        1 => (oy, cut_h - 1 - ox),
        2 => (cut_w - 1 - ox, cut_h - 1 - oy),
        3 => (cut_w - 1 - oy, ox),
        _ => (ox, oy),
    }
}

/// `2^23 + 2^22`: added to a value of magnitude below `2^22` and subtracted again it rounds the value
/// to the nearest integer, ties to even, in the FP32 adder.
const ROUND_MAGIC: f32 = 12_582_912.0;

/// `v` rounded to the nearest integer (ties to even) and clamped to 0 to 255, by the kernels' means;
/// NaN is 0.
#[must_use]
pub fn to_u8(v: f32) -> u8 {
    if v.is_nan() || v <= 0.0 {
        0
    } else if v >= 255.0 {
        255
    } else {
        ((v + ROUND_MAGIC) - ROUND_MAGIC) as u8
    }
}

fn clamp_to(v: i64, hi: usize) -> usize {
    usize::try_from(v.clamp(0, hi as i64 - 1)).unwrap_or(0)
}

/// The sample at element `index` of the row starting `byte` bytes into `planes`, on the 8-bit scale
/// of the raw value (FP32 of the byte, or of the 16 bits).
fn raw(planes: &[u8], format: Format, byte: usize, index: usize) -> f32 {
    match format {
        Format::Nv12 => f32::from(planes[byte + index]),
        Format::P016 => {
            let at = byte + 2 * index;
            f32::from(u16::from_le_bytes([planes[at], planes[at + 1]]))
        }
    }
}

/// The RGB of one output pixel.
fn pixel(
    planes: &[u8],
    layout: &Layout,
    cut: &Cut,
    turns: u32,
    (ox, oy): (u32, u32),
    c: &Coefficients,
) -> [u8; 3] {
    let scale = match layout.format {
        Format::Nv12 => 1.0f32,
        Format::P016 => 1.0 / 256.0,
    };
    let (sx, sy) = source_of(ox, oy, turns, cut.width, cut.height);
    let (ax, ay) = (cut.left + sx, cut.top + sy);
    let luma = raw(
        planes,
        layout.format,
        ay as usize * layout.pitch,
        ax as usize,
    );
    let y = (luma * scale - c.y_off) * c.y_mul;

    let (cw, ch) = (
        (layout.coded_width as usize).div_ceil(2),
        (layout.coded_height as usize).div_ceil(2),
    );
    let (x0, y0) = ((i64::from(ax) - 1) >> 1, (i64::from(ay) - 1) >> 1);
    let wx = if ax % 2 == 0 { 0.75f32 } else { 0.25 };
    let wy = if ay % 2 == 0 { 0.75f32 } else { 0.25 };
    let (x1, y1) = (clamp_to(x0 + 1, cw), clamp_to(y0 + 1, ch));
    let (x0, y0) = (clamp_to(x0, cw), clamp_to(y0, ch));
    let base = layout.chroma_offset();
    let component = |k: usize| {
        let tap =
            |yy: usize, xx: usize| raw(planes, layout.format, base + yy * layout.pitch, 2 * xx + k);
        let t0 = tap(y0, x0) * (1.0 - wx) + tap(y0, x1) * wx;
        let t1 = tap(y1, x0) * (1.0 - wx) + tap(y1, x1) * wx;
        t0 * (1.0 - wy) + t1 * wy
    };
    let cb = (component(0) * scale - 128.0) * c.c_mul;
    let cr = (component(1) * scale - 128.0) * c.c_mul;
    [
        to_u8(cr.mul_add(c.rv, y)),
        to_u8((-cr).mul_add(c.gv, (-cb).mul_add(c.gu, y))),
        to_u8(cb.mul_add(c.bu, y)),
    ]
}

/// The shown frame of `planes` as interleaved RGB: `cut` turned clockwise by `turns` quarter turns
/// (0 to 3), `cut.shown(turns)` wide and high.
///
/// # Panics
///
/// When the planes are shorter than `layout.bytes()` or the cut leaves the coded picture.
#[must_use]
pub fn convert(planes: &[u8], layout: &Layout, cut: &Cut, turns: u32, c: &Coefficients) -> Vec<u8> {
    assert!(
        planes.len() >= layout.bytes(),
        "the planes hold the picture"
    );
    assert!(
        cut.left + cut.width <= layout.coded_width && cut.top + cut.height <= layout.coded_height,
        "the cut lies inside the coded picture"
    );
    let (w, h) = cut.shown(turns);
    let mut out = Vec::with_capacity(w as usize * h as usize * 3);
    for oy in 0..h {
        for ox in 0..w {
            out.extend(pixel(planes, layout, cut, turns, (ox, oy), c));
        }
    }
    out
}

/// A weight set as the frame engine packs it: `first i32[n] | count i32[n] | weights f32[n * kmax]`,
/// little endian, indexed by the output column (or row) of the window.
#[derive(Debug, Clone, Copy)]
pub struct WeightBlob<'a> {
    /// The packed bytes.
    pub blob: &'a [u8],
    /// Output indexes in the set.
    pub n: usize,
    /// Weights per output index.
    pub kmax: usize,
}

impl WeightBlob<'_> {
    /// Bytes a set of `n` outputs and `kmax` weights occupies.
    #[must_use]
    pub const fn len(n: usize, kmax: usize) -> usize {
        8 * n + 4 * n * kmax
    }

    fn word(&self, at: usize) -> [u8; 4] {
        [
            self.blob[at],
            self.blob[at + 1],
            self.blob[at + 2],
            self.blob[at + 3],
        ]
    }

    /// The first source index output `i` reads, relative to the rectangle.
    #[must_use]
    pub fn first(&self, i: usize) -> i64 {
        i64::from(i32::from_le_bytes(self.word(4 * i)))
    }

    /// How many weights output `i` has.
    #[must_use]
    pub fn count(&self, i: usize) -> usize {
        i32::from_le_bytes(self.word(4 * (self.n + i))) as usize
    }

    /// Weight `k` of output `i`.
    #[must_use]
    pub fn weight(&self, i: usize, k: usize) -> f32 {
        f32::from_le_bytes(self.word(8 * self.n + 4 * (i * self.kmax + k)))
    }
}

/// One model-input canvas: a planar `u8` tensor `[3][height][width]` whose window holds the frame
/// resampled and whose rest is `fill`.
#[derive(Debug, Clone, Copy)]
pub struct Canvas<'a> {
    /// Width in pixels (a row is `width` bytes).
    pub width: usize,
    /// Height in pixels.
    pub height: usize,
    /// `left, top, width, height` of the window in the canvas.
    pub window: [usize; 4],
    /// The byte outside the window.
    pub fill: u8,
    /// `x0, y0` of the frame rectangle that is resampled.
    pub roi: [i64; 2],
    /// The horizontal weights, `window[2]` outputs.
    pub x: WeightBlob<'a>,
    /// The vertical weights, `window[3]` outputs.
    pub y: WeightBlob<'a>,
}

/// The canvas as `vprep_letterbox_u8` writes it, planar, from an interleaved RGB frame of
/// `frame_size` (width, height): for every window pixel the weighted rows of the weighted columns
/// (a row outside the frame adds nothing, a column outside it adds nothing), each product folded with
/// a fused multiply-add in ascending order, then rounded half to even and clamped, NaN to 0.
///
/// # Panics
///
/// When the frame is shorter than its size says or a weight set is shorter than its counts say.
#[must_use]
pub fn letterbox(frame: &[u8], frame_size: (usize, usize), canvas: &Canvas<'_>) -> Vec<u8> {
    let (fw, fh) = frame_size;
    assert!(frame.len() >= fw * fh * 3, "the frame holds its pixels");
    let [left, top, win_w, win_h] = canvas.window;
    let plane = canvas.width * canvas.height;
    let mut out = vec![canvas.fill; 3 * plane];
    for oy in 0..win_h {
        for ox in 0..win_w {
            let mut sums = [0.0f32; 3];
            for r in 0..canvas.y.count(oy) {
                let sy = canvas.roi[1] + canvas.y.first(oy) + r as i64;
                let mut row = [0.0f32; 3];
                if sy >= 0 && (sy as usize) < fh {
                    for c in 0..canvas.x.count(ox) {
                        let sx = canvas.roi[0] + canvas.x.first(ox) + c as i64;
                        if sx >= 0 && (sx as usize) < fw {
                            let wk = canvas.x.weight(ox, c);
                            let at = (sy as usize * fw + sx as usize) * 3;
                            for (channel, sum) in row.iter_mut().enumerate() {
                                *sum = wk.mul_add(f32::from(frame[at + channel]), *sum);
                            }
                        }
                    }
                }
                let wr = canvas.y.weight(oy, r);
                for channel in 0..3 {
                    sums[channel] = wr.mul_add(row[channel], sums[channel]);
                }
            }
            let at = (top + oy) * canvas.width + left + ox;
            for (channel, sum) in sums.iter().enumerate() {
                out[channel * plane + at] = to_u8(*sum);
            }
        }
    }
    out
}
