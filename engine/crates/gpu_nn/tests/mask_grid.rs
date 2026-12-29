//! The mask grid of the host reference (`reference::segpose::mask_grids`, plan 34, "The mask form") against
//! `PyTorch`'s `grid_sample` on the tiny segmentation models, and against cases whose bits follow from
//! geometry alone. The inputs are in `common/mask_cases.rs`, which the device leg `gpu/segpose.rs` shares.
//!
//! A fixture point is not sure where its value is within `2^-16` of zero relative to the absolute sum of its
//! terms: there FP32 rounding may decide the bit (2 points of 409,600 for `tiny_seg26`, 26 for `tiny_seg11`).
//! An exact zero is a clear bit on both sides.

#[path = "common/mask_cases.rs"]
mod mask_cases;

use gpu_nn::reference::real::Real;
use gpu_nn::reference::segpose::{MASK_GRID, MASK_GRID_BYTES, mask_grids};
use mask_cases::{Case, DISCS, FIXTURES, Fixture, fixture, in_disc};

/// Points of one fixture that may be unsure before the comparison says too little.
const UNSURE_AT_MOST: u32 = 100;

fn ones(bytes: &[u8]) -> u32 {
    bytes.iter().copied().map(u8::count_ones).sum()
}

/// The sure points at which `got` is not `PyTorch`'s bit.
fn missed(got: &[u8], oracle: &Fixture) -> u32 {
    assert_eq!(got.len(), oracle.bits.len(), "grid bytes");
    got.iter()
        .zip(&oracle.bits)
        .zip(&oracle.sure)
        .map(|((got, want), sure)| ((got ^ want) & sure).count_ones())
        .sum()
}

/// The grids of the fixture's case in the precision of `protos` and `rows`.
fn case_grids<R: Real>(case: &Case, protos: &[R], rows: &[R]) -> Vec<u8> {
    mask_grids(
        (protos, case.layout),
        (rows, 6 + case.nm),
        (case.k, case.nm),
        (case.proto_hw, case.input_hw),
        &case.pairs,
    )
}

#[test]
fn the_grids_of_both_precisions_are_pytorchs_at_every_sure_point() {
    let wide = |v: &[f32]| v.iter().map(|x| f64::from(*x)).collect::<Vec<f64>>();
    let mut misses = Vec::new();
    for name in FIXTURES {
        let oracle = fixture(name);
        let case = &oracle.case;
        let points = (case.pairs.len() * MASK_GRID * MASK_GRID) as u32;
        let unsure = points - ones(&oracle.sure);
        assert!(unsure <= UNSURE_AT_MOST, "{name}: {unsure} unsure points");
        let set = ones(&oracle.bits);
        assert!(
            set > points / 10 && set < points / 10 * 9,
            "{name}: {set} of {points} bits set"
        );

        let fp32 = case.reference();
        let fp64 = case_grids(case, &wide(&case.protos), &wide(&case.rows));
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

#[test]
fn a_disc_in_the_prototypes_is_the_discs_bits_for_the_pairs_asked_in_their_order() {
    let got = mask_cases::disc().reference();
    let (first, second) = got.split_at(MASK_GRID_BYTES);
    // Rank 0 is the image's disc, rank 1 all but its disc.
    let (centre, radius) = DISCS[1];
    assert_eq!(first, packed(|i, j| in_disc((i, j), centre, radius)));
    let (centre, radius) = DISCS[0];
    assert_eq!(second, packed(|i, j| !in_disc((i, j), centre, radius)));
}

#[test]
fn halfway_between_texels_each_tap_weighs_a_quarter_and_a_tie_is_clear() {
    // The last point on each axis is clamped to the last texel. Four taps of a quarter over +1 and -1: above
    // zero with three or four texels inside, exactly zero, so clear, with two. A tap of another weight breaks
    // those ties: one tap at half its weight flips 48 points of this grid.
    let got = mask_cases::halfway().reference();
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
    // A point outside reads the edge line. Without the clamp it would extrapolate from the two lines,
    // 1 + 2u with u below zero, and clear the bit.
    let got = mask_cases::over_the_edge().reference();
    let (first, second) = got.split_at(MASK_GRID_BYTES);
    // Image 0: column j reads texel j - 80, row i texel i + 80, each clamped to 0..=159.
    assert_eq!(first, packed(|i, j| j <= 81 || i >= 79));
    assert_eq!(second, packed(|i, j| j >= 79 || i <= 81));
}

#[test]
fn a_map_below_zero_is_an_empty_mask_and_above_zero_a_full_one() {
    let got = mask_cases::flat().reference();
    let (empty, full) = got.split_at(MASK_GRID_BYTES);
    assert_eq!(empty, vec![0u8; MASK_GRID_BYTES]);
    assert_eq!(full, vec![0xffu8; MASK_GRID_BYTES]);
}

#[test]
fn a_value_of_exactly_zero_is_not_set() {
    let got = mask_cases::tie().reference();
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
    // The kernel is checked bit for bit against this order.
    let got = mask_cases::channel_order().reference();
    let (first, second) = got.split_at(MASK_GRID_BYTES);
    assert_eq!(first, vec![0u8; MASK_GRID_BYTES]);
    assert_eq!(second, vec![0xffu8; MASK_GRID_BYTES]);

    let got = mask_cases::tap_order().reference();
    let (first, second) = got.split_at(MASK_GRID_BYTES);
    assert!(!bit(first, 63, 63), "image 0");
    assert!(bit(second, 63, 63), "image 1");
}
