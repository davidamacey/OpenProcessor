//! The mask grid of the host reference (`reference::segpose::mask_grids`, plan 34, "The mask form") against
//! `PyTorch`'s `grid_sample` on the tiny segmentation models, and against cases whose bits follow from
//! geometry alone.
//!
//! `yolors`' `tests/fixtures/{tiny_seg26,tiny_seg11}/mask_grid.bin` are written by its `make_task_fixtures.py`
//! (`write_mask_grid`, the layout is stated there): the prototypes and the 8 leading rows of two images, the
//! grid bits `PyTorch` computes from them in FP64, and the points it calls sure. A point is not sure where its
//! value is within `2^-16` of zero relative to the absolute sum of its terms: there FP32 rounding may decide
//! the bit (2 points of 409,600 for `tiny_seg26`, 26 for `tiny_seg11`). An exact zero is a clear bit on both
//! sides.

use std::path::Path;

use gpu_nn::reference::real::Real;
use gpu_nn::reference::segpose::{MASK_GRID, MASK_GRID_BYTES, mask_grids};
use gpu_nn::shape::Layout;

const FIXTURES: [&str; 2] = ["tiny_seg26", "tiny_seg11"];
/// Points of one fixture that may be unsure before the comparison says too little.
const UNSURE_AT_MOST: u32 = 100;

struct Oracle {
    images: usize,
    k: usize,
    stride: usize,
    proto_hw: (usize, usize),
    input: usize,
    protos: Vec<f32>,
    rows: Vec<f32>,
    bits: Vec<u8>,
    sure: Vec<u8>,
}

fn floats(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect()
}

fn oracle(name: &str) -> Oracle {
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
    let (protos, rest) = raw[24..].split_at(4 * images * proto_hw.0 * proto_hw.1 * (stride - 6));
    let (rows, rest) = rest.split_at(4 * images * k * stride);
    let (bits, sure) = rest.split_at(images * k * MASK_GRID_BYTES);
    assert_eq!(sure.len(), bits.len(), "{name}: the file's length");
    Oracle {
        images,
        k,
        stride,
        proto_hw,
        input,
        protos: floats(protos),
        rows: floats(rows),
        bits: bits.to_vec(),
        sure: sure.to_vec(),
    }
}

fn ones(bytes: &[u8]) -> u32 {
    bytes.iter().copied().map(u8::count_ones).sum()
}

/// The sure points at which `got` is not `PyTorch`'s bit.
fn missed(got: &[u8], oracle: &Oracle) -> u32 {
    assert_eq!(got.len(), oracle.bits.len(), "grid bytes");
    got.iter()
        .zip(&oracle.bits)
        .zip(&oracle.sure)
        .map(|((got, want), sure)| ((got ^ want) & sure).count_ones())
        .sum()
}

fn every_pair(oracle: &Oracle) -> Vec<(usize, usize)> {
    (0..oracle.images)
        .flat_map(|n| (0..oracle.k).map(move |r| (n, r)))
        .collect()
}

/// The grids of every row of the fixture in the precision of `protos` and `rows`.
fn oracle_grids<R: Real>(oracle: &Oracle, protos: &[R], rows: &[R]) -> Vec<u8> {
    let (mh, mw) = oracle.proto_hw;
    let nm = oracle.stride - 6;
    mask_grids(
        (protos, Layout::dense(mh, mw, nm)),
        (rows, oracle.stride),
        (oracle.k, nm),
        (oracle.proto_hw, (oracle.input, oracle.input)),
        &every_pair(oracle),
    )
}

#[test]
fn the_grids_of_both_precisions_are_pytorchs_at_every_sure_point() {
    let wide = |v: &[f32]| v.iter().map(|x| f64::from(*x)).collect::<Vec<f64>>();
    let mut misses = Vec::new();
    for name in FIXTURES {
        let oracle = oracle(name);
        let points = (oracle.images * oracle.k * MASK_GRID * MASK_GRID) as u32;
        let unsure = points - ones(&oracle.sure);
        assert!(unsure <= UNSURE_AT_MOST, "{name}: {unsure} unsure points");
        let set = ones(&oracle.bits);
        assert!(
            set > points / 10 && set < points / 10 * 9,
            "{name}: {set} of {points} bits set"
        );

        let fp32 = oracle_grids(&oracle, &oracle.protos, &oracle.rows);
        let fp64 = oracle_grids(&oracle, &wide(&oracle.protos), &wide(&oracle.rows));
        misses.push((name, missed(&fp32, &oracle), missed(&fp64, &oracle)));
    }
    assert!(
        misses
            .iter()
            .all(|(_, fp32, fp64)| (*fp32, *fp64) == (0, 0)),
        "sure bits missed (model, FP32, FP64): {misses:?}"
    );
}

/// The bytes of one grid whose point `(i, j)` is set where `set(i, j)` says so.
fn packed(set: impl Fn(usize, usize) -> bool) -> Vec<u8> {
    let mut grid = vec![0u8; MASK_GRID_BYTES];
    for i in 0..MASK_GRID {
        for j in 0..MASK_GRID {
            if set(i, j) {
                let point = i * MASK_GRID + j;
                grid[point / 8] |= 1 << (point % 8);
            }
        }
    }
    grid
}

/// Whether texel `(row, column)` lies in the disc of `radius` around `centre` (`(row, column)`).
fn in_disc((row, column): (usize, usize), centre: (usize, usize), radius: usize) -> bool {
    row.abs_diff(centre.0).pow(2) + column.abs_diff(centre.1).pow(2) <= radius * radius
}

/// Two images of 160 x 160 prototypes of two channels, a disc of ones and a map of ones, with a disc of its
/// own per image: the coefficients `[2, -1]` give a logit of 1 inside the disc and -1 outside.
const DISCS: [((usize, usize), usize); 2] = [((100, 50), 30), ((40, 110), 25)];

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

/// The grids of `rows` (`[batch][k][6 + nm]`) over dense prototypes of a square input of side `input`.
fn grids(
    (protos, (mh, mw), nm): (&[f32], (usize, usize), usize),
    (rows, k): (&[f32], usize),
    input: usize,
    pairs: &[(usize, usize)],
) -> Vec<u8> {
    mask_grids(
        (protos, Layout::dense(mh, mw, nm)),
        (rows, 6 + nm),
        (k, nm),
        ((mh, mw), (input, input)),
        pairs,
    )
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

#[test]
fn a_disc_in_the_prototypes_is_the_discs_bits_for_the_pairs_asked_in_their_order() {
    // A box of 640 over a 640 input: point j is the centre of texel j (x = 4j + 2), so the bits are the
    // disc's own.
    let protos = disc_protos();
    let got = grids(
        (&protos, (160, 160), 2),
        (&disc_rows([0.0, 0.0, 640.0, 640.0]), 2),
        640,
        &[(1, 0), (0, 1)],
    );
    let (first, second) = got.split_at(MASK_GRID_BYTES);
    // Rank 0 is the image's disc, rank 1 all but its disc.
    let (centre, radius) = DISCS[1];
    assert_eq!(first, packed(|i, j| in_disc((i, j), centre, radius)));
    let (centre, radius) = DISCS[0];
    assert_eq!(second, packed(|i, j| !in_disc((i, j), centre, radius)));
}

#[test]
fn halfway_between_texels_each_tap_weighs_a_quarter_and_a_tie_is_clear() {
    // The box moved by 2 pixels puts every point halfway between texels on both axes (the last one is
    // clamped to the last texel). Four taps of a quarter over +1 and -1: above zero with three or four
    // texels inside, exactly zero, so clear, with two. A tap of another weight breaks those ties: one tap at
    // half its weight flips 48 points of this grid.
    let protos = disc_protos();
    let got = grids(
        (&protos, (160, 160), 2),
        (&disc_rows([2.0, 2.0, 642.0, 642.0]), 2),
        640,
        &[(0, 0)],
    );
    let (centre, radius) = DISCS[0];
    let want = packed(|i, j| {
        let (rows, columns) = ([i, (i + 1).min(159)], [j, (j + 1).min(159)]);
        let inside = rows
            .iter()
            .flat_map(|row| columns.iter().map(move |column| (*row, *column)))
            .filter(|texel| in_disc(*texel, centre, radius))
            .count();
        inside >= 3
    });
    assert_eq!(got, want);
}

#[test]
fn a_box_over_the_edge_of_the_map_repeats_the_border_texel() {
    // Each map has a line of 1 on an edge, a line of 3 beside it and -1 elsewhere, and each box hangs half
    // over that edge. A point outside reads the edge line. Without the clamp it would extrapolate from the
    // two lines, 1 + 2u with u below zero, and clear the bit.
    // Image 0: the left edge (columns 0 and 1) and the bottom row. Image 1: the top edge (rows 0 and 1) and
    // the right column.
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
    let got = grids((&protos, (160, 160), 1), (&rows, 1), 640, &[(0, 0), (1, 0)]);
    let (first, second) = got.split_at(MASK_GRID_BYTES);
    // Image 0: column j reads texel j - 80, row i texel i + 80, each clamped to 0..=159.
    assert_eq!(first, packed(|i, j| j <= 81 || i >= 79));
    assert_eq!(second, packed(|i, j| j >= 79 || i <= 81));
}

#[test]
fn a_map_below_zero_is_an_empty_mask_and_above_zero_a_full_one() {
    let protos = [1.0f32; 16];
    let rows = [
        [-8.0f32, -8.0, 24.0, 24.0, 0.9, 0.0, -1.0],
        [-8.0, -8.0, 24.0, 24.0, 0.9, 0.0, 1.0],
    ]
    .concat();
    let got = grids((&protos, (4, 4), 1), (&rows, 2), 16, &[(0, 0), (0, 1)]);
    let (empty, full) = got.split_at(MASK_GRID_BYTES);
    assert_eq!(empty, vec![0u8; MASK_GRID_BYTES]);
    assert_eq!(full, vec![0xffu8; MASK_GRID_BYTES]);
}

#[test]
fn a_value_of_exactly_zero_is_not_set() {
    // A map of two texels, +1 and -1, over 256 pixels. The box from 1 to 321 puts point j at pixel 2j + 2,
    // so point 63 is pixel 128, halfway between the two texels: 0.5 * 1 + 0.5 * -1 = 0, with no rounding.
    let rows = [1.0f32, 1.0, 321.0, 321.0, 0.9, 0.0, 1.0];
    let got = mask_grids(
        (&[1.0f32, -1.0], Layout::dense(1, 2, 1)),
        (&rows, 7),
        (1, 1),
        ((1, 2), (256, 256)),
        &[(0, 0)],
    );
    assert_eq!(got, packed(|_, j| j < 63));
    // The same as bytes, to pin the order: the least significant bit is the first point.
    assert_eq!(
        got[..9],
        [0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x7f, 0x00]
    );
}

/// Whether point `(i, j)` of one grid is set.
fn bit(grid: &[u8], i: usize, j: usize) -> bool {
    let point = i * MASK_GRID + j;
    grid[point / 8] & (1 << (point % 8)) != 0
}

#[test]
fn the_channels_and_the_taps_are_summed_in_the_stated_order() {
    // 2^24 + 1 is not an FP32 value and rounds back to 2^24, so the order of a sum decides these signs. The
    // kernel is checked bit for bit against this order.
    let big = 16_777_216.0f32;

    // Channels, on a map of one texel: from the first, [1, 1, 1] gives (2^24 + 1) - 2^24 = 0 and
    // [-1, 1, -1] gives (-2^24 + 1) + 2^24 = 1. From the last it is the other way round.
    let rows = [
        [0.0f32, 0.0, 4.0, 4.0, 0.9, 0.0, 1.0, 1.0, 1.0],
        [0.0, 0.0, 4.0, 4.0, 0.9, 0.0, -1.0, 1.0, -1.0],
    ]
    .concat();
    let got = grids(
        (&[big, 1.0, -big], (1, 1), 3),
        (&rows, 2),
        4,
        &[(0, 0), (0, 1)],
    );
    let (first, second) = got.split_at(MASK_GRID_BYTES);
    assert_eq!(first, vec![0u8; MASK_GRID_BYTES]);
    assert_eq!(second, vec![0xffu8; MASK_GRID_BYTES]);

    // Taps: point (63, 63) of the box from 1 to 321 lies halfway on both axes, a quarter each. Image 0's
    // texels sum to (2^22 + 0.25) - 2^22 = 0 in the order (low, low), (low, high), (high, low), image 1's to
    // (2^22 - 2^22) + 0.25; with the second and third tap exchanged the two answers swap.
    let protos = [big, 1.0, -big, 0.0, big, -big, 1.0, 0.0];
    let rows = [1.0f32, 1.0, 321.0, 321.0, 0.9, 0.0, 1.0];
    let got = grids(
        (&protos, (2, 2), 1),
        (&[rows, rows].concat(), 1),
        256,
        &[(0, 0), (1, 0)],
    );
    let (first, second) = got.split_at(MASK_GRID_BYTES);
    assert!(!bit(first, 63, 63), "image 0");
    assert!(bit(second, 63, 63), "image 1");
}
