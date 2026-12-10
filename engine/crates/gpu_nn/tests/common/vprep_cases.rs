//! The cases and the golden fixture of the video-conversion kernels (`vprep_nv12_rgb_u8`,
//! `vprep_p016_rgb_u8`; plan 06 K4a, lane v8-vp-kernels), shared by the host test `vprep.rs` and the
//! device leg `gpu/vprep.rs`.
//!
//! `tests/fixtures/vprep/convert.bin` holds, case after case, the RGB bytes that the cubin of
//! `crates/frame_engine/kernels/video.cu` wrote on an RTX A6000 for the planes `noise` makes (the
//! frame engine's `video_convert_device` test judges that cubin against its host reference). It was
//! written once, before the port, and must not be regenerated from the kernels under test.

use std::path::PathBuf;

use gpu_nn::reference::vprep::{Coefficients, Cut, Format, Layout};

/// `(kr, kb)` of Rec. 601, Rec. 709 and Rec. 2020.
pub const BT601: (f64, f64) = (0.299, 0.114);
pub const BT709: (f64, f64) = (0.2126, 0.0722);
pub const BT2020: (f64, f64) = (0.2627, 0.0593);

/// A conversion to run.
#[derive(Clone, Copy, Debug)]
pub struct Case {
    pub format: Format,
    pub coded: (u32, u32),
    /// Bytes of padding at the end of each row.
    pub pad: usize,
    pub cut: Cut,
    pub turns: u32,
    pub matrix: (f64, f64),
    pub full_range: bool,
}

impl Case {
    pub fn layout(&self) -> Layout {
        Layout {
            format: self.format,
            pitch: self.coded.0 as usize * self.format.bytes() + self.pad,
            coded_width: self.coded.0,
            coded_height: self.coded.1,
        }
    }

    pub fn coefficients(&self) -> Coefficients {
        Coefficients::new(self.matrix.0, self.matrix.1, self.full_range)
    }

    /// The bytes of the output.
    pub fn output_len(&self) -> usize {
        let (w, h) = self.cut.shown(self.turns);
        w as usize * h as usize * 3
    }
}

/// Bytes from a fixed-seed xorshift, as the frame engine's device test makes them.
pub fn noise(len: usize, mut x: u64) -> Vec<u8> {
    (0..len)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x >> 24) as u8
        })
        .collect()
}

/// The seed of the fixture's planes.
pub const SEED: u64 = 0x9E37_79B9_7F4A_7C15;

const fn cut(left: u32, top: u32, width: u32, height: u32) -> Cut {
    Cut {
        left,
        top,
        width,
        height,
    }
}

const fn case(
    format: Format,
    coded: (u32, u32),
    pad: usize,
    cut: Cut,
    turns: u32,
    matrix: (f64, f64),
    full_range: bool,
) -> Case {
    Case {
        format,
        coded,
        pad,
        cut,
        turns,
        matrix,
        full_range,
    }
}

/// The cases of the fixture, in its order: every turn of a padded NV12 frame, odd sizes, crops,
/// both ranges, the three matrices, and P016.
pub const CASES: [Case; 14] = [
    case(
        Format::Nv12,
        (100, 70),
        28,
        cut(0, 0, 100, 70),
        0,
        BT709,
        false,
    ),
    case(
        Format::Nv12,
        (100, 70),
        28,
        cut(0, 0, 100, 70),
        1,
        BT709,
        false,
    ),
    case(
        Format::Nv12,
        (100, 70),
        28,
        cut(0, 0, 100, 70),
        2,
        BT709,
        false,
    ),
    case(
        Format::Nv12,
        (100, 70),
        28,
        cut(0, 0, 100, 70),
        3,
        BT709,
        false,
    ),
    case(
        Format::Nv12,
        (101, 57),
        2,
        cut(0, 0, 101, 57),
        0,
        BT709,
        false,
    ),
    case(
        Format::Nv12,
        (128, 96),
        2,
        cut(6, 4, 100, 70),
        1,
        BT709,
        false,
    ),
    case(
        Format::Nv12,
        (65, 33),
        2,
        cut(1, 1, 63, 31),
        3,
        BT709,
        false,
    ),
    case(Format::Nv12, (64, 48), 0, cut(0, 0, 64, 48), 2, BT601, true),
    case(
        Format::Nv12,
        (50, 34),
        4,
        cut(0, 0, 50, 34),
        1,
        BT2020,
        false,
    ),
    case(
        Format::Nv12,
        (64, 48),
        0,
        cut(0, 0, 64, 48),
        0,
        BT2020,
        true,
    ),
    case(
        Format::P016,
        (96, 64),
        32,
        cut(2, 2, 90, 60),
        0,
        BT709,
        false,
    ),
    case(
        Format::P016,
        (96, 64),
        32,
        cut(2, 2, 90, 60),
        1,
        BT709,
        false,
    ),
    case(
        Format::P016,
        (65, 33),
        6,
        cut(1, 1, 63, 31),
        3,
        BT2020,
        true,
    ),
    case(
        Format::P016,
        (100, 70),
        28,
        cut(0, 0, 100, 70),
        2,
        BT601,
        false,
    ),
];

pub fn golden() -> Vec<u8> {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/vprep/convert.bin");
    std::fs::read(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

/// The fixture's bytes of case number `n`.
pub fn golden_of(all: &[u8], n: usize) -> &[u8] {
    let start: usize = CASES[..n].iter().map(Case::output_len).sum();
    &all[start..start + CASES[n].output_len()]
}
