//! The inputs of the mask grid (plan 34, "The mask form"), shared by the host test `mask_grid.rs` and the device
//! leg `gpu/segpose.rs`: the fixtures of the tiny segmentation models and the cases whose bits follow from
//! geometry.
//!
//! `yolors`' `tests/fixtures/{tiny_seg26,tiny_seg11}/mask_grid.bin` are written by its `make_task_fixtures.py`
//! (`write_mask_grid`, the layout is stated there): the prototypes and the 8 leading rows of two images, the
//! grid bits `PyTorch` computes from them in FP64, and the points it calls sure.

use std::path::Path;

use gpu_nn::reference::segpose::{MASK_GRID_BYTES, mask_grids};
use gpu_nn::shape::Layout;

pub const FIXTURES: [&str; 2] = ["tiny_seg26", "tiny_seg11"];

/// What one call of the mask grid reads.
pub struct Case {
    /// The prototype map's buffer, `proto_hw` texels of `nm` channels per image, and its strides.
    pub protos: Vec<f32>,
    pub layout: Layout,
    pub proto_hw: (usize, usize),
    pub nm: usize,
    /// `[batch][k][6 + nm]`: the box, two columns the grid does not read, the coefficients.
    pub rows: Vec<f32>,
    pub k: usize,
    /// Height and width of the input the boxes are pixels of.
    pub input_hw: (usize, usize),
    /// `(image, rank)` of each grid.
    pub pairs: Vec<(usize, usize)>,
}

impl Case {
    /// The grids of the host reference, in FP32.
    pub fn reference(&self) -> Vec<u8> {
        mask_grids(
            (&self.protos, self.layout),
            (&self.rows, 6 + self.nm),
            (self.k, self.nm),
            (self.proto_hw, self.input_hw),
            &self.pairs,
        )
    }
}

/// A fixture's inputs, for every row of both images, with `PyTorch`'s bits.
pub struct Fixture {
    pub case: Case,
    pub bits: Vec<u8>,
    pub sure: Vec<u8>,
}

fn floats(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect()
}

pub fn fixture(name: &str) -> Fixture {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../yolors/tests/fixtures")
        .join(name)
        .join("mask_grid.bin");
    let raw = std::fs::read(&path).unwrap_or_else(|error| panic!("{}: {error}", path.display()));
    let field = |at: usize| {
        u32::from_le_bytes([
            raw[4 * at],
            raw[4 * at + 1],
            raw[4 * at + 2],
            raw[4 * at + 3],
        ]) as usize
    };
    let (images, k, stride) = (field(0), field(1), field(2));
    let (proto_hw, input) = ((field(3), field(4)), field(5));
    let nm = stride - 6;
    let (protos, rest) = raw[24..].split_at(4 * images * proto_hw.0 * proto_hw.1 * nm);
    let (rows, rest) = rest.split_at(4 * images * k * stride);
    let (bits, sure) = rest.split_at(images * k * MASK_GRID_BYTES);
    assert_eq!(sure.len(), bits.len(), "{name}: the file's length");
    Fixture {
        case: Case {
            protos: floats(protos),
            layout: Layout::dense(proto_hw.0, proto_hw.1, nm),
            proto_hw,
            nm,
            rows: floats(rows),
            k,
            input_hw: (input, input),
            pairs: (0..images)
                .flat_map(|n| (0..k).map(move |r| (n, r)))
                .collect(),
        },
        bits: bits.to_vec(),
        sure: sure.to_vec(),
    }
}

/// A case over dense prototypes of a square input of side `input`.
fn dense(
    (protos, proto_hw, nm): (Vec<f32>, (usize, usize), usize),
    (rows, k): (Vec<f32>, usize),
    input: usize,
    pairs: &[(usize, usize)],
) -> Case {
    Case {
        protos,
        layout: Layout::dense(proto_hw.0, proto_hw.1, nm),
        proto_hw,
        nm,
        rows,
        k,
        input_hw: (input, input),
        pairs: pairs.to_vec(),
    }
}

/// Whether texel `(row, column)` lies in the disc of `radius` around `centre` (`(row, column)`).
pub fn in_disc((row, column): (usize, usize), centre: (usize, usize), radius: usize) -> bool {
    row.abs_diff(centre.0).pow(2) + column.abs_diff(centre.1).pow(2) <= radius * radius
}

/// The centre and radius of each image's disc.
pub const DISCS: [((usize, usize), usize); 2] = [((100, 50), 30), ((40, 110), 25)];

/// Two images of 160 x 160 prototypes of two channels, a disc of ones and a map of ones, with a disc of its
/// own per image (`DISCS`): the coefficients `[2, -1]` give a logit of 1 inside the disc and -1 outside.
fn disc_protos() -> Vec<f32> {
    let mut protos = Vec::new();
    for (centre, radius) in DISCS {
        for row in 0..160 {
            for column in 0..160 {
                let inside = in_disc((row, column), centre, radius);
                protos.extend([f32::from(u8::from(inside)), 1.0]);
            }
        }
    }
    protos
}

/// Rows of a box `[x1, y1, x2, y2]` with the coefficients of the disc and of all but the disc.
fn disc_rows(bbox: [f32; 4]) -> Vec<f32> {
    let [x1, y1, x2, y2] = bbox;
    let mut rows = Vec::new();
    for _image in 0..2 {
        rows.extend([x1, y1, x2, y2, 0.9, 0.0, 2.0, -1.0]);
        rows.extend([x1, y1, x2, y2, 0.8, 0.0, -2.0, 1.0]);
    }
    rows
}

/// A box of 640 over a 640 input: point j is the centre of texel j (x = 4j + 2), so the bits are the disc's
/// own. Rank 0 is the image's disc, rank 1 all but its disc.
pub fn disc() -> Case {
    dense(
        (disc_protos(), (160, 160), 2),
        (disc_rows([0.0, 0.0, 640.0, 640.0]), 2),
        640,
        &[(1, 0), (0, 1)],
    )
}

/// The box of `disc` moved by 2 pixels: every point is halfway between texels on both axes.
pub fn halfway() -> Case {
    dense(
        (disc_protos(), (160, 160), 2),
        (disc_rows([2.0, 2.0, 642.0, 642.0]), 2),
        640,
        &[(0, 0)],
    )
}

/// Each map has a line of 1 on an edge, a line of 3 beside it and -1 elsewhere, and each box hangs half over
/// that edge. Image 0: the left edge (columns 0 and 1) and the bottom row. Image 1: the top edge (rows 0 and 1)
/// and the right column.
pub fn over_the_edge() -> Case {
    let mut protos = Vec::new();
    for image in 0..2 {
        for row in 0..160 {
            for column in 0..160 {
                let (far, edge, beside) = if image == 0 {
                    (row == 159, column == 0, column == 1)
                } else {
                    (column == 159, row == 0, row == 1)
                };
                protos.push(match (far || edge, beside) {
                    (true, _) => 1.0f32,
                    (false, true) => 3.0,
                    (false, false) => -1.0,
                });
            }
        }
    }
    let rows = [
        [-320.0f32, 320.0, 320.0, 960.0, 0.9, 0.0, 1.0],
        [320.0, -320.0, 960.0, 320.0, 0.9, 0.0, 1.0],
    ]
    .concat();
    dense((protos, (160, 160), 1), (rows, 1), 640, &[(0, 0), (1, 0)])
}

/// A map of ones under a coefficient of -1 (rank 0) and of 1 (rank 1).
pub fn flat() -> Case {
    let rows = [
        [-8.0f32, -8.0, 24.0, 24.0, 0.9, 0.0, -1.0],
        [-8.0, -8.0, 24.0, 24.0, 0.9, 0.0, 1.0],
    ]
    .concat();
    dense((vec![1.0; 16], (4, 4), 1), (rows, 2), 16, &[(0, 0), (0, 1)])
}

/// A map of two texels, +1 and -1, over 256 pixels. The box from 1 to 321 puts point j at pixel 2j + 2, so
/// point 63 is pixel 128, halfway between the two texels: 0.5 * 1 + 0.5 * -1 = 0, with no rounding.
pub fn tie() -> Case {
    let rows = vec![1.0, 1.0, 321.0, 321.0, 0.9, 0.0, 1.0];
    dense((vec![1.0, -1.0], (1, 2), 1), (rows, 1), 256, &[(0, 0)])
}

/// 2^24 + 1 is not an FP32 value and rounds back to 2^24, so the order of a sum decides these signs.
const BIG: f32 = 16_777_216.0;

/// The channel order, on a map of one texel: from the first, [1, 1, 1] gives (2^24 + 1) - 2^24 = 0 (rank 0)
/// and [-1, 1, -1] gives (-2^24 + 1) + 2^24 = 1 (rank 1). From the last it is the other way round.
pub fn channel_order() -> Case {
    let rows = [
        [0.0f32, 0.0, 4.0, 4.0, 0.9, 0.0, 1.0, 1.0, 1.0],
        [0.0, 0.0, 4.0, 4.0, 0.9, 0.0, -1.0, 1.0, -1.0],
    ]
    .concat();
    dense(
        (vec![BIG, 1.0, -BIG], (1, 1), 3),
        (rows, 2),
        4,
        &[(0, 0), (0, 1)],
    )
}

/// The tap order: point (63, 63) of the box from 1 to 321 lies halfway on both axes, a quarter each. Image
/// 0's texels sum to (2^22 + 0.25) - 2^22 = 0 in the order (low, low), (low, high), (high, low), image 1's to
/// (2^22 - 2^22) + 0.25; with the second and third tap exchanged the two answers swap.
pub fn tap_order() -> Case {
    let protos = vec![BIG, 1.0, -BIG, 0.0, BIG, -BIG, 1.0, 0.0];
    let row = [1.0f32, 1.0, 321.0, 321.0, 0.9, 0.0, 1.0];
    dense(
        (protos, (2, 2), 1),
        ([row, row].concat(), 1),
        256,
        &[(0, 0), (1, 0)],
    )
}
