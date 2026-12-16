//! The colours of the `signals` picture: which of the eleven basic colours (or none) each pixel is,
//! counted into `colour_counts` (lane L-COL).
//!
//! The naming model is `lch3` of `src/domain/colours.py` (read its header and
//! `docs/design/colour_naming_v2_plan.md` section 2.1 for the sources): a crisp model in CIE LCh with
//! an achromatic centre, hue sectors whose split depends on the lightness plane, and an unnamed
//! class for muted cells. LCh is of CIELAB D50 (the CSS Color 4 sample code: D65 matrix, Bradford to
//! D50, `epsilon = 216/24389`, `kappa = 24389/27`). The class of every cell of a table of
//! [`TABLE_BITS`] bits per channel is found once ([`class_table`], judged at the whole level
//! `4 * cell + 2`, so the decode is [`srgb_decode_table`]), and a pixel is a table read: the card and
//! `host_counts` answer the same integers, with no floating point per pixel.
//! `tests/golden_colours.rs` holds the parameters, the table, the centre box and the counts to the
//! numbers the Python module makes (`scripts/codegen/frame_engine_colour_goldens.py`).
//!
//! `colour_counts` is INT64 `[2, CLASSES]`: row 0 the whole picture, row 1 its centre box
//! ([`centre_box`]). The order of [`NAMES`] is the order of its columns and, in the product, the index
//! stored in `photo_colours`: it never changes, a colour is appended. Column [`UNNAMED`] counts the
//! cells that are none of the eleven.

use std::sync::OnceLock;

use crate::colour::curves::srgb_decode_table;

/// Colours served.
pub const COUNT: usize = 11;
/// Classes counted per row: the colours and [`UNNAMED`].
pub const CLASSES: usize = COUNT + 1;
/// The class of a cell none of the colours is given to.
pub const UNNAMED: u8 = COUNT as u8;
/// Bits kept per channel by the table.
pub const TABLE_BITS: u32 = 6;
/// Entries of the table.
pub const TABLE_ENTRIES: usize = 1 << (3 * TABLE_BITS);
/// The output holding the counts (`wire.COLOUR_COUNTS`).
pub const OUTPUT: &str = "colour_counts";

/// The colours in index order (`colours.NAMES`).
pub const NAMES: [&str; COUNT] = [
    "black", "white", "grey", "red", "orange", "yellow", "green", "blue", "purple", "pink", "brown",
];

const BLACK: u8 = 0;
const WHITE: u8 = 1;
const GREY: u8 = 2;
const RED: u8 = 3;
const ORANGE: u8 = 4;
const YELLOW: u8 = 5;
const GREEN: u8 = 6;
const BLUE: u8 = 7;
const PURPLE: u8 = 8;
const PINK: u8 = 9;
const BROWN: u8 = 10;

/// The boundaries of the model: hues in degrees, L and C of CIELAB D50 (`colours.Lch3Params`, whose
/// field names these keep).
#[derive(Clone, Copy, Debug, PartialEq)]
struct Params {
    neutral_c: f64,
    black_l: f64,
    white_l: f64,
    dark_l: f64,
    dark_c: f64,
    pink_from: f64,
    red_from: f64,
    orange_from: f64,
    yellow_from: f64,
    green_from: f64,
    blue_from: f64,
    purple_from: f64,
    red_c: f64,
    red_max_l: f64,
    vivid_c: f64,
    pink_c: f64,
    pink_min_l: f64,
    orange_c: f64,
    orange_min_l: f64,
    orange_vivid_min_l: f64,
    yellow_c: f64,
    yellow_min_l: f64,
    brown_c: f64,
    brown_max_c: f64,
    brown_l: f64,
    brown_from: f64,
    brown_to: f64,
    green_c: f64,
    blue_c: f64,
    purple_c: f64,
    purple_min_l: f64,
    olive_h: f64,
    violet_split: f64,
}

impl Params {
    /// Every parameter by name and value (`colours.Lch3Params`'s fields), for the goldens to hold to the product's.
    fn fields(&self) -> [(&'static str, f64); 33] {
        [
            ("neutral_c", self.neutral_c),
            ("black_l", self.black_l),
            ("white_l", self.white_l),
            ("dark_l", self.dark_l),
            ("dark_c", self.dark_c),
            ("pink_from", self.pink_from),
            ("red_from", self.red_from),
            ("orange_from", self.orange_from),
            ("yellow_from", self.yellow_from),
            ("green_from", self.green_from),
            ("blue_from", self.blue_from),
            ("purple_from", self.purple_from),
            ("red_c", self.red_c),
            ("red_max_l", self.red_max_l),
            ("vivid_c", self.vivid_c),
            ("pink_c", self.pink_c),
            ("pink_min_l", self.pink_min_l),
            ("orange_c", self.orange_c),
            ("orange_min_l", self.orange_min_l),
            ("orange_vivid_min_l", self.orange_vivid_min_l),
            ("yellow_c", self.yellow_c),
            ("yellow_min_l", self.yellow_min_l),
            ("brown_c", self.brown_c),
            ("brown_max_c", self.brown_max_c),
            ("brown_l", self.brown_l),
            ("brown_from", self.brown_from),
            ("brown_to", self.brown_to),
            ("green_c", self.green_c),
            ("blue_c", self.blue_c),
            ("purple_c", self.purple_c),
            ("purple_min_l", self.purple_min_l),
            ("olive_h", self.olive_h),
            ("violet_split", self.violet_split),
        ]
    }
}

/// The parameters the product ships (`colours.LCH3`).
const PARAMS: Params = Params {
    neutral_c: 8.0,
    black_l: 18.0,
    white_l: 75.0,
    dark_l: 12.0,
    dark_c: 25.0,
    pink_from: 338.0,
    red_from: 3.0,
    orange_from: 41.0,
    yellow_from: 62.0,
    green_from: 100.0,
    blue_from: 195.0,
    purple_from: 300.0,
    red_c: 40.0,
    red_max_l: 65.0,
    vivid_c: 60.0,
    pink_c: 25.0,
    pink_min_l: 45.0,
    orange_c: 50.0,
    orange_min_l: 55.0,
    orange_vivid_min_l: 38.4,
    yellow_c: 45.0,
    yellow_min_l: 65.0,
    brown_c: 28.0,
    brown_max_c: 60.0,
    brown_l: 48.0,
    brown_from: 25.0,
    brown_to: 72.0,
    green_c: 15.0,
    blue_c: 15.0,
    purple_c: 35.0,
    purple_min_l: 32.0,
    olive_h: 90.0,
    violet_split: 306.0,
};

/// sRGB's D65 matrix to XYZ (CSS Color 4 `lin_sRGB_to_XYZ`).
const TO_XYZ: [[f64; 3]; 3] = [
    [
        506_752.0 / 1_228_815.0,
        87_881.0 / 245_763.0,
        12_673.0 / 70_218.0,
    ],
    [
        87_098.0 / 409_605.0,
        175_762.0 / 245_763.0,
        12_673.0 / 175_545.0,
    ],
    [
        7_918.0 / 409_605.0,
        87_881.0 / 737_289.0,
        1_001_167.0 / 1_053_270.0,
    ],
];
/// Bradford adaptation, D65 to D50 (CSS Color 4 `D65_to_D50`).
const D65_TO_D50: [[f64; 3]; 3] = [
    [
        1.047_929_792_544_996_9,
        0.022_946_870_601_609_652,
        -0.050_192_266_289_205_24,
    ],
    [
        0.029_627_808_770_055_99,
        0.990_434_426_753_879_9,
        -0.017_073_799_063_418_826,
    ],
    [
        -0.009_243_040_646_204_504,
        0.015_055_191_490_298_152,
        0.751_874_281_428_137_1,
    ],
];
const EPSILON: f64 = 216.0 / 24_389.0;
const KAPPA: f64 = 24_389.0 / 27.0;

fn times(m: &[[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
    m.map(|row| row[0] * v[0] + row[1] * v[1] + row[2] * v[2])
}

/// CIELAB (D50) of the 8-bit sRGB colour `rgb`.
fn lab(rgb: [u8; 3], decode: &[f32; 256]) -> [f64; 3] {
    let linear = rgb.map(|c| f64::from(decode[usize::from(c)]));
    let d50 = [0.3457 / 0.3585, 1.0, (1.0 - 0.3457 - 0.3585) / 0.3585];
    let xyz = times(&D65_TO_D50, times(&TO_XYZ, linear));
    let f = [0, 1, 2].map(|i| {
        let v = xyz[i] / d50[i];
        if v > EPSILON {
            v.cbrt()
        } else {
            (KAPPA * v + 16.0) / 116.0
        }
    });
    [
        116.0 * f[1] - 16.0,
        500.0 * (f[0] - f[1]),
        200.0 * (f[1] - f[2]),
    ]
}

/// The parameters the product ships, by name and value (`colours.LCH3`).
pub fn params() -> [(&'static str, f64); 33] {
    PARAMS.fields()
}

/// Whether hue `h` is in the sector `[lo, hi)`, which may wrap past 360.
fn sector(h: f64, lo: f64, hi: f64) -> bool {
    (h - lo).rem_euclid(360.0) < (hi - lo).rem_euclid(360.0)
}

/// The warm rules of [`classify`] (brown, pink, red, orange, yellow, olive), applied to `out` in order.
fn warm(l: f64, c: f64, h: f64, p: &Params, out: &mut u8) {
    let pink = sector(h, p.pink_from, p.red_from);
    let red = sector(h, p.red_from, p.orange_from);
    let orange = sector(h, p.orange_from, p.yellow_from);
    let yellow = sector(h, p.yellow_from, p.green_from);
    if sector(h, p.brown_from, p.brown_to) && l < p.brown_l && c >= p.brown_c && c < p.brown_max_c {
        *out = BROWN;
    }
    if pink && c >= p.pink_c && l >= p.pink_min_l {
        *out = PINK;
    }
    if pink && c >= p.red_c && l < p.pink_min_l {
        *out = RED;
    }
    let red_ok = c >= p.red_c && (l <= p.red_max_l || c >= p.vivid_c);
    // a dark red below the brown sector (crimson, hue 3 to 25) stays red
    let dark_red_ok = l >= p.brown_l || c >= p.brown_max_c || h < p.brown_from;
    if red && red_ok && dark_red_ok {
        *out = RED;
    }
    let orange_ok =
        (c >= p.orange_c && l >= p.orange_min_l) || (c >= p.vivid_c && l >= p.orange_vivid_min_l);
    if orange && orange_ok {
        *out = ORANGE;
    }
    if yellow && c >= p.yellow_c && l >= p.yellow_min_l {
        *out = YELLOW;
    }
    if yellow && l < p.yellow_min_l && c >= p.brown_c && h >= p.olive_h {
        *out = GREEN;
    }
}

/// The cool rules of [`classify`] (green, blue, purple, dark violet), applied to `out` in order.
fn cool(l: f64, c: f64, h: f64, p: &Params, out: &mut u8) {
    if sector(h, p.green_from, p.blue_from) && c >= p.green_c {
        *out = GREEN;
    }
    if sector(h, p.blue_from, p.purple_from) && c >= p.blue_c {
        *out = BLUE;
    }
    if sector(h, p.purple_from, p.pink_from) && c >= p.purple_c {
        *out = if l >= p.purple_min_l || h >= p.violet_split {
            PURPLE
        } else {
            BLUE
        };
    }
}

/// The class of a cell of lightness `l`, chroma `c` and hue `h` degrees: the order of the plan's
/// table, a later rule overwriting an earlier one (`frame_engine_colour_goldens.lch3_classes`).
fn classify(l: f64, c: f64, h: f64, p: &Params) -> u8 {
    let mut out = UNNAMED;
    warm(l, c, h, p, &mut out);
    cool(l, c, h, p, &mut out);
    if c < p.neutral_c {
        out = if l < p.black_l {
            BLACK
        } else if l > p.white_l {
            WHITE
        } else {
            GREY
        };
    }
    if l < p.dark_l && c < p.dark_c {
        out = BLACK;
    }
    out
}

/// The table: the class of every cell, `(r6 << 12) | (g6 << 6) | b6`.
fn build_table(p: &Params) -> Vec<u8> {
    let decode = srgb_decode_table();
    let side = 1_usize << TABLE_BITS;
    let step = 256 / side;
    let level = |cell: usize| (cell * step + step / 2) as u8;
    let mut out = Vec::with_capacity(TABLE_ENTRIES);
    for r in 0..side {
        for g in 0..side {
            for b in 0..side {
                let [l, a, bb] = lab([level(r), level(g), level(b)], &decode);
                let chroma = a.hypot(bb);
                let hue = bb.atan2(a).to_degrees().rem_euclid(360.0);
                out.push(classify(l, chroma, hue, p));
            }
        }
    }
    out
}

/// The table, made on first use and kept (`TABLE_ENTRIES` bytes).
pub fn class_table() -> &'static [u8] {
    static TABLE: OnceLock<Vec<u8>> = OnceLock::new();
    TABLE.get_or_init(|| build_table(&PARAMS))
}

/// The table index of a pixel (what `colour_counts` of `kernels/signals.cu` reads).
#[cfg(any(test, feature = "test-support"))]
fn cell(px: [u8; 3]) -> usize {
    let shift = 8 - TABLE_BITS;
    (usize::from(px[0] >> shift) << (2 * TABLE_BITS))
        | (usize::from(px[1] >> shift) << TABLE_BITS)
        | usize::from(px[2] >> shift)
}

/// `round(0.2 * side)` and `round(0.8 * side)` in exact integers, `floor((2 side + 5) / 10)` and
/// `floor((8 side + 5) / 10)`: the centre box is the middle 60% of each side. Neither product is ever
/// half a pixel, so Python's half-to-even rounding of the goldens agrees.
fn centre_span(side: u32) -> (u32, u32) {
    ((2 * side + 5) / 10, (8 * side + 5) / 10)
}

/// `(x0, x1, y0, y1)` of the centre box of a `w x h` picture, in pixels, the end exclusive
/// (`frame_engine_colour_goldens.centre_box`).
pub fn centre_box(w: u32, h: u32) -> (u32, u32, u32, u32) {
    let (x0, x1) = centre_span(w);
    let (y0, y1) = centre_span(h);
    (x0, x1, y0, y1)
}

/// The pixels of each class in an interleaved `w x h` RGB picture, the whole picture then its centre
/// box: the integers the device answers as `colour_counts`, on the CPU. Pixels past `w * h` are not
/// counted.
#[cfg(any(test, feature = "test-support"))]
pub fn host_counts(rgb: &[u8], w: u32, h: u32) -> [[i64; CLASSES]; 2] {
    let table = class_table();
    let (x0, x1, y0, y1) = centre_box(w, h);
    let mut counts = [[0_i64; CLASSES]; 2];
    let width = w as usize;
    for (i, px) in rgb
        .as_chunks::<3>()
        .0
        .iter()
        .take(width * h as usize)
        .enumerate()
    {
        let class = usize::from(table[cell(*px)]);
        counts[0][class] += 1;
        let (x, y) = ((i % width) as u32, (i / width) as u32);
        if (x0..x1).contains(&x) && (y0..y1).contains(&y) {
            counts[1][class] += 1;
        }
    }
    counts
}

#[cfg(test)]
#[path = "colour_names_tests.rs"]
mod tests;
