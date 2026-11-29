//! The colours of the `signals` picture: which of the eleven basic colours each pixel is, counted
//! into `colour_counts` (lane L-COL).
//!
//! The palette is `src/domain/colours.py`'s (read its header for the sources): eleven colours of
//! Berlin and Kay, each with several sRGB prototypes, and a pixel takes the colour of the nearest
//! prototype in CIELAB (the CSS Color 4 sample code: D65 matrix, Bradford to D50, `epsilon =
//! 216/24389`, `kappa = 24389/27`). The nearest prototype is found once per cell of a table of
//! [`TABLE_BITS`] bits per channel ([`class_table`], judged at the whole level `4 * cell + 2`, so
//! the decode is [`srgb_decode_table`]), and a pixel is a table read: the card and
//! [`host_counts`] answer the same integers, with no floating point per pixel.
//! `tests/golden_colours.rs` holds the prototypes, the table and the counts to the numbers the
//! Python module makes (`scripts/codegen/frame_engine_colour_goldens.py`).
//!
//! The order of [`NAMES`] is the order of `colour_counts` and, in the product, the index stored in
//! `photo_signals.colours`: it never changes, a colour is appended.

use std::sync::OnceLock;

use crate::colour::curves::srgb_decode_table;

/// Colours counted.
pub const COUNT: usize = 11;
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

/// The sRGB prototypes of each colour, `0xRRGGBB`, in `colours.PALETTE` order.
pub const PROTOTYPES: [&[u32]; COUNT] = [
    &[0x000000, 0x1c1c1c],
    &[0xffffff, 0xf5f5f5],
    &[0x808080, 0xa9a9a9, 0x696969, 0xc0c0c0, 0xdcdcdc],
    &[0xff0000, 0xdc143c, 0xb22222, 0x8b0000, 0x800000],
    &[0xffa500, 0xff8c00, 0xff4500],
    &[0xffff00, 0xffd700, 0xf0e68c],
    &[
        0x008000, 0x32cd32, 0x228b22, 0x006400, 0x6b8e23, 0x2e8b57, 0x9acd32, 0x90ee90,
    ],
    &[
        0x0000ff, 0x4169e1, 0x1e90ff, 0x87ceeb, 0x000080, 0x4682b4, 0xadd8e6, 0x008080, 0x00bfff,
    ],
    &[0x800080, 0x9400d3, 0x9370db, 0x4b0082, 0xda70d6],
    &[0xffc0cb, 0xff69b4, 0xff1493, 0xffb6c1],
    &[0xa52a2a, 0x8b4513, 0xa0522d, 0xd2691e, 0xcd853f, 0xd2b48c],
];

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

/// The table: the colour index of every cell, `(r6 << 12) | (g6 << 6) | b6`. The nearest prototype
/// by Euclidean distance in Lab wins, the first on a tie (`colours.class_table`).
fn build_table() -> Vec<u8> {
    let decode = srgb_decode_table();
    let protos: Vec<([f64; 3], u8)> = PROTOTYPES
        .iter()
        .enumerate()
        .flat_map(|(i, list)| {
            list.iter().map(move |p| {
                let rgb = [(p >> 16) as u8, (p >> 8) as u8, *p as u8];
                (rgb, i as u8)
            })
        })
        .map(|(rgb, i)| (lab(rgb, &decode), i))
        .collect();
    let side = 1_usize << TABLE_BITS;
    let step = 256 / side;
    let level = |cell: usize| (cell * step + step / 2) as u8;
    let mut out = Vec::with_capacity(TABLE_ENTRIES);
    for r in 0..side {
        for g in 0..side {
            for b in 0..side {
                let here = lab([level(r), level(g), level(b)], &decode);
                let mut best = (f64::INFINITY, 0_u8);
                for (p, owner) in &protos {
                    let d = (0..3).map(|k| (here[k] - p[k]).powi(2)).sum::<f64>();
                    if d < best.0 {
                        best = (d, *owner);
                    }
                }
                out.push(best.1);
            }
        }
    }
    out
}

/// The table, made on first use and kept (`TABLE_ENTRIES` bytes).
pub fn class_table() -> &'static [u8] {
    static TABLE: OnceLock<Vec<u8>> = OnceLock::new();
    TABLE.get_or_init(build_table)
}

/// The table index of a pixel (what `colour_counts` of `kernels/signals.cu` reads).
fn cell(px: &[u8; 3]) -> usize {
    let shift = 8 - TABLE_BITS;
    (usize::from(px[0] >> shift) << (2 * TABLE_BITS))
        | (usize::from(px[1] >> shift) << TABLE_BITS)
        | usize::from(px[2] >> shift)
}

/// The pixels of each colour in an interleaved RGB picture: the integers the device answers as
/// `colour_counts`, on the CPU. A trailing partial pixel is not counted.
pub fn host_counts(rgb: &[u8]) -> [i64; COUNT] {
    let table = class_table();
    let mut counts = [0_i64; COUNT];
    for px in rgb.as_chunks::<3>().0 {
        counts[usize::from(table[cell(px)])] += 1;
    }
    counts
}

#[cfg(test)]
#[path = "colour_names_tests.rs"]
mod tests;
