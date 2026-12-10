//! The cases and fixtures of the first-layer golden test (`gpu/first_golden.rs` on a device,
//! `first_u8_golden.rs` on the host): plan 06 K1 (lane v8-vp-kernels).
//!
//! The fixtures `tests/fixtures/first_u8/{f32,f16}.bin` were written by the first-layer kernels as
//! they were before K1 (one thread per output element) with `OP_GOLDEN_WRITE=1` and must never be
//! regenerated from a newer kernel: that would make the test compare a kernel with itself. They
//! hold, case after case in the order of [`cases`], the whole destination buffer as little-endian
//! elements.
//!
//! The cases cover both modes (plain and centred), odd sizes, strides 1 and 2 (and 4), 28 and 32
//! output channels (and 1, 4, 70), batch 1 and 8, a kernel of 1, 3, 5 and 7 (the per-pixel path serves
//! the 3 x 3 kernel, the per-element path the others), taps that fall wholly outside the image, a
//! destination view wider than the channels, and weights that are NaN, infinite or minus zero (a
//! tap outside the image must add nothing, not a product with zero).

use std::path::PathBuf;

use gpu_nn::shape::{Activation, ConvShape, Layout};

use crate::common::values;

/// Weights' channel stride; the channels past 3 hold 1000 so a kernel that reads them fails.
pub const WC: usize = 8;

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Weights {
    Plain,
    /// A NaN, an infinity and minus zero planted at fixed taps.
    Special,
}

pub struct Case {
    pub name: &'static str,
    pub shape: ConvShape,
    pub act: Activation,
    pub centred: bool,
    /// Elements between two output pixels beyond the channel count (a view into a wider buffer).
    pub wide: usize,
    pub weights: Weights,
    pub zero_image: bool,
}

#[expect(
    clippy::too_many_arguments,
    reason = "a table row: the shape's fields in the order the case names them"
)]
const fn case(
    name: &'static str,
    (batch, h, w): (usize, usize, usize),
    c_out: usize,
    (k, stride, pad): (usize, usize, usize),
    (act, centred): (Activation, bool),
    wide: usize,
    weights: Weights,
    zero_image: bool,
) -> Case {
    Case {
        name,
        shape: ConvShape {
            batch,
            h,
            w,
            c_in: 3,
            c_out,
            k,
            stride,
            pad,
        },
        act,
        centred,
        wide,
        weights,
        zero_image,
    }
}

/// The cases, in the order of the fixtures.
pub fn cases() -> &'static [Case] {
    CASES
}

const CASES: &[Case] = {
    use Activation::{HardSigmoid, None as Linear, Relu, Silu};
    use Weights::{Plain, Special};
    &[
        case(
            "3x3 s1 oc32 b1 silu",
            (1, 37, 53),
            32,
            (3, 1, 1),
            (Silu, false),
            0,
            Plain,
            false,
        ),
        case(
            "3x3 s2 oc28 b1 relu centred",
            (1, 37, 53),
            28,
            (3, 2, 1),
            (Relu, true),
            0,
            Plain,
            false,
        ),
        case(
            "3x3 s2 oc32 b8",
            (8, 19, 23),
            32,
            (3, 2, 1),
            (Linear, false),
            0,
            Plain,
            false,
        ),
        case(
            "3x3 s1 oc28 b8 hard sigmoid centred",
            (8, 13, 17),
            28,
            (3, 1, 1),
            (HardSigmoid, true),
            0,
            Plain,
            false,
        ),
        case(
            "3x3 s2 p0 oc8 odd",
            (2, 5, 7),
            8,
            (3, 2, 0),
            (Silu, false),
            0,
            Plain,
            false,
        ),
        case(
            "3x3 s1 oc4 special weights wide view",
            (2, 9, 11),
            4,
            (3, 1, 1),
            (Linear, false),
            6,
            Special,
            false,
        ),
        case(
            "3x3 s2 oc70 more channels than one block holds",
            (1, 17, 19),
            70,
            (3, 2, 1),
            (Relu, true),
            0,
            Plain,
            false,
        ),
        case(
            "5x5 s2 oc12 per-element path",
            (2, 15, 14),
            12,
            (5, 2, 2),
            (Relu, false),
            0,
            Plain,
            false,
        ),
        case(
            "1x1 s1 oc16 centred per-element path",
            (1, 9, 10),
            16,
            (1, 1, 0),
            (Linear, true),
            0,
            Plain,
            false,
        ),
        case(
            "7x7 s4 oc24 centred per-element path",
            (2, 31, 29),
            24,
            (7, 4, 3),
            (Silu, true),
            0,
            Plain,
            false,
        ),
        case(
            "3x3 s1 oc8 zero image",
            (1, 12, 12),
            8,
            (3, 1, 1),
            (Linear, false),
            0,
            Special,
            true,
        ),
        case(
            "3x3 s1 oc1",
            (1, 7, 9),
            1,
            (3, 1, 1),
            (Linear, false),
            0,
            Plain,
            false,
        ),
        case(
            "3x3 s1 oc32 one column",
            (2, 9, 1),
            32,
            (3, 1, 1),
            (Linear, true),
            0,
            Plain,
            false,
        ),
        case(
            "3x3 s1 p2 oc8 taps wholly outside",
            (1, 6, 5),
            8,
            (3, 1, 2),
            (Linear, false),
            0,
            Plain,
            false,
        ),
    ]
};

/// The inputs of case number `n`: the planar bytes, the weights, the bias.
pub fn inputs(n: usize, c: &Case) -> (Vec<u8>, Vec<f32>, Vec<f32>) {
    let s = &c.shape;
    let seed = 700 + 10 * n as u32;
    let mut bytes: Vec<u8> = if c.zero_image {
        vec![0; s.batch * 3 * s.h * s.w]
    } else {
        values(s.batch * 3 * s.h * s.w, seed, 0.0, 255.999)
            .iter()
            .map(|v| *v as u8)
            .collect()
    };
    // The edges of the byte range, so the table's first and last entries are read.
    for (slot, byte) in bytes.iter_mut().zip([0u8, 255, 128, 127]) {
        *slot = byte;
    }
    let mut weight = values(s.c_out * s.k * s.k * WC, seed + 1, -0.5, 0.5);
    for (i, v) in weight.iter_mut().enumerate() {
        if i % WC >= 3 {
            *v = 1000.0;
        }
    }
    let mut bias = values(s.c_out, seed + 2, -1.0, 1.0);
    if c.weights == Weights::Special {
        let tap = s.k * s.k;
        weight[(tap) * WC] = f32::NAN; // channel 1, tap 0, plane 0
        weight[(2 * tap + tap / 2) * WC + 1] = f32::INFINITY; // channel 2, centre tap, plane 1
        if s.c_out > 3 {
            for (j, v) in weight[3 * tap * WC..4 * tap * WC].iter_mut().enumerate() {
                if j % WC < 3 {
                    *v = -0.0;
                }
            }
        }
        bias[0] = -0.0;
    }
    (bytes, weight, bias)
}

pub fn layout_of(c: &Case) -> (Layout, usize, usize) {
    let (oh, ow) = c.shape.out_size().expect("a valid case");
    let pix = c.shape.c_out + c.wide;
    (
        Layout {
            pix,
            img: oh * ow * pix,
        },
        oh,
        ow,
    )
}

pub fn fixture(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/first_u8")
        .join(name)
}

/// The committed bytes of fixture `file`.
pub fn golden(file: &str) -> Vec<u8> {
    let path = fixture(file);
    std::fs::read(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}
