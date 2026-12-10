//! `decode_rows` against `decode`: the compact entry is the full decode over only the cells it
//! was given, in the same order, with the same arithmetic.

use super::scrfd::{
    self, CELL_FLOATS, Dets, FPN_STRIDES, NUM_ANCHORS, StrideOut, cells_in, decode, decode_rows,
};

/// A deterministic float stream (a linear congruential generator, no dependency).
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> f32 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((self.0 >> 40) as f32) / (1u64 << 24) as f32
    }
}

/// The cells of an input as the session's output holds them: per cell `[scores (2), boxes (8),
/// points (20)]`, the three levels one after the other.
fn grid(net_h: usize, net_w: usize, seed: u64) -> Vec<f32> {
    let mut rng = Rng(seed);
    (0..cells_in(net_h, net_w) * CELL_FLOATS)
        .map(|_| rng.next())
        .collect()
}

/// The nine tensors of the shipped graph's layout from cell rows, as `Heads::split` makes them.
fn split(net_h: usize, net_w: usize, cells: &[f32]) -> [Vec<f32>; 9] {
    let mut out: [Vec<f32>; 9] = Default::default();
    let mut at = 0;
    for (level, stride) in FPN_STRIDES.iter().enumerate() {
        for _ in 0..(net_h / stride) * (net_w / stride) {
            let cell = &cells[at..at + CELL_FLOATS];
            out[level].extend_from_slice(&cell[..NUM_ANCHORS]);
            out[3 + level].extend_from_slice(&cell[NUM_ANCHORS..5 * NUM_ANCHORS]);
            out[6 + level].extend_from_slice(&cell[5 * NUM_ANCHORS..]);
            at += CELL_FLOATS;
        }
    }
    out
}

fn full_decode(net_h: usize, net_w: usize, cells: &[f32], threshold: f32) -> Dets {
    let t = split(net_h, net_w, cells);
    let strides = [0, 1, 2].map(|k| StrideOut {
        scores: &t[k],
        boxes: &t[3 + k],
        kps: &t[6 + k],
    });
    decode(&strides, net_w, net_h, threshold).expect("the full grid decodes")
}

/// Every float of the detections by its bits, so a NaN equals itself and `-0.0` differs from `0.0`.
fn bits(d: &Dets) -> Vec<u32> {
    let mut v: Vec<u32> = d.scores.iter().map(|x| x.to_bits()).collect();
    v.extend(d.boxes.iter().flatten().map(|x| x.to_bits()));
    v.extend(d.landmarks.iter().flatten().map(|x| x.to_bits()));
    v
}

fn all_ids(net_h: usize, net_w: usize) -> Vec<u32> {
    (0..cells_in(net_h, net_w) as u32).collect()
}

/// The cells with an anchor at or above `floor` (what the kernel keeps, by its two key columns).
fn kept(cells: &[f32], floor: f32) -> (Vec<u32>, Vec<f32>) {
    let (mut ids, mut values) = (Vec::new(), Vec::new());
    for (id, cell) in cells.chunks(CELL_FLOATS).enumerate() {
        if cell[..NUM_ANCHORS].iter().any(|s| *s >= floor) {
            ids.push(id as u32);
            values.extend_from_slice(cell);
        }
    }
    (ids, values)
}

/// The three shapes of the shape set, `(height, width)`.
const SHAPES: [(usize, usize); 3] = [(640, 640), (384, 640), (640, 384)];

#[test]
fn the_whole_grid_decodes_alike_at_every_shape() {
    for (h, w) in SHAPES {
        let cells = grid(h, w, 7);
        for threshold in [0.0, 0.5, 0.9, 1.5] {
            let full = full_decode(h, w, &cells, threshold);
            let rows = decode_rows(&all_ids(h, w), &cells, h, w, threshold).expect("decodes");
            assert_eq!(bits(&rows), bits(&full), "{h}x{w} at {threshold}");
        }
    }
}

#[test]
fn the_rect_shapes_have_one_anchor_count_and_the_layout_comes_from_the_call() {
    // both rectangles have 7,680 anchors: only the call's own height and width tell the grids apart
    assert_eq!(cells_in(384, 640), cells_in(640, 384));
    let cells = grid(384, 640, 3);
    let wide = decode_rows(&all_ids(384, 640), &cells, 384, 640, 0.0).expect("decodes");
    let tall = decode_rows(&all_ids(384, 640), &cells, 640, 384, 0.0).expect("decodes");
    assert_ne!(bits(&wide), bits(&tall));
    assert_eq!(
        bits(&tall),
        bits(&full_decode(640, 384, &cells, 0.0)),
        "a tall call reads the same rows as the tall full decode"
    );
}

#[test]
fn the_cells_above_the_floor_decode_like_the_whole_grid_above_a_threshold_at_or_over_it() {
    for (h, w) in SHAPES {
        let cells = grid(h, w, 11);
        let floor = 0.92;
        let (ids, values) = kept(&cells, floor);
        assert!(!ids.is_empty() && ids.len() < cells.len() / CELL_FLOATS / 4);
        for threshold in [floor, 0.95, 0.999] {
            let compact = decode_rows(&ids, &values, h, w, threshold).expect("decodes");
            let full = full_decode(h, w, &cells, threshold);
            assert!(!full.is_empty());
            assert_eq!(bits(&compact), bits(&full), "{h}x{w} at {threshold}");
        }
    }
}

#[test]
fn equal_scores_keep_their_order_by_row_id() {
    let (h, w) = (640, 640);
    let mut cells = grid(h, w, 5);
    // every anchor of the first cells of each level scores the same
    for level_start in [0, 6400, 8000] {
        for cell in cells[level_start * CELL_FLOATS..(level_start + 6) * CELL_FLOATS]
            .chunks_mut(CELL_FLOATS)
        {
            cell[..NUM_ANCHORS].fill(0.75);
        }
    }
    let (ids, values) = kept(&cells, 0.75);
    let compact = decode_rows(&ids, &values, h, w, 0.75).expect("decodes");
    let full = full_decode(h, w, &cells, 0.75);
    assert_eq!(bits(&compact), bits(&full));
    // and the suppression that follows picks the same rows, in the same order
    let (a, b) = (
        scrfd::nms(&compact.boxes, &compact.scores, 0.4),
        scrfd::nms(&full.boxes, &full.scores, 0.4),
    );
    assert_eq!(a, b);
}

#[test]
fn a_nan_score_is_never_kept_by_either_path() {
    let (h, w) = (384, 640);
    let mut cells = grid(h, w, 13);
    for id in [0usize, 1, 57, 1200, 3000, 4500, 5039] {
        cells[id * CELL_FLOATS] = f32::NAN;
        cells[id * CELL_FLOATS + 1] = f32::NAN;
    }
    // a NaN in the box values of a kept row travels through both paths alike
    cells[9 * CELL_FLOATS + NUM_ANCHORS] = f32::NAN;
    cells[9 * CELL_FLOATS] = 0.99;
    let full = full_decode(h, w, &cells, 0.0);
    let rows = decode_rows(&all_ids(h, w), &cells, h, w, 0.0).expect("decodes");
    assert_eq!(bits(&rows), bits(&full));
    assert!(rows.scores.iter().all(|s| !s.is_nan()));
    let (ids, values) = kept(&cells, 0.0);
    assert!(!ids.contains(&0) && !ids.contains(&57));
    let compact = decode_rows(&ids, &values, h, w, 0.0).expect("decodes");
    assert_eq!(bits(&compact), bits(&full));
}

#[test]
fn rows_out_of_order_or_outside_the_grid_or_cut_short_are_refused() {
    let (h, w) = (640, 640);
    let cells = grid(h, w, 1);
    let two = &cells[..2 * CELL_FLOATS];
    assert!(decode_rows(&[1, 0], two, h, w, 0.5).is_err(), "descending");
    assert!(decode_rows(&[1, 1], two, h, w, 0.5).is_err(), "repeated");
    let past = cells_in(h, w) as u32;
    assert!(decode_rows(&[0, past], two, h, w, 0.5).is_err(), "outside");
    assert!(decode_rows(&[0, 1], &two[1..], h, w, 0.5).is_err(), "short");
    assert!(decode_rows(&[0], &cells[..CELL_FLOATS], 641, w, 0.5).is_err());
    assert!(decode_rows(&[], &[], h, w, 0.5).expect("no row").is_empty());
}

#[test]
fn unordered_launches_merge_to_the_rows_of_one_ordered_list() {
    let (h, w) = (640, 640);
    let cells = grid(h, w, 17);
    let (ids, values) = kept(&cells, 0.9);
    // the kernel's rows come in no order, and a cell seen by both key columns twice
    let mut shuffled: Vec<usize> = (0..ids.len()).collect();
    shuffled.reverse();
    shuffled.rotate_left(ids.len() / 3);
    let mut got_ids = Vec::new();
    let mut got_values = Vec::new();
    for i in shuffled.iter().chain(shuffled.iter().take(5)) {
        got_ids.push(ids[*i]);
        got_values.extend_from_slice(&values[i * CELL_FLOATS..(i + 1) * CELL_FLOATS]);
    }
    let (merged_ids, merged_values) = scrfd::order_rows(&got_ids, &got_values).expect("orders");
    assert_eq!(merged_ids, ids);
    assert_eq!(merged_values, values);
}
