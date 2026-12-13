use super::*;
use crate::kernels::Filter;

#[test]
fn a_frame_within_the_long_edge_is_the_picture() {
    for (w, h) in [(1024, 768), (640, 480), (1, 1), (1024, 1024)] {
        assert_eq!(
            plan(w, h).expect("plan"),
            Picture {
                size: (w, h),
                resample: None
            },
            "{w} x {h}"
        );
    }
}

#[test]
fn a_larger_frame_is_resampled_with_lanczos_into_planar_rgb_that_is_then_interleaved() {
    let picture = plan(4000, 3000).expect("plan");
    assert_eq!(picture.size, (1024, 768));
    assert_eq!(
        picture.resample,
        Some(Resample {
            roi: [0, 0, 4000, 3000],
            size: [1024, 768],
            window: [0, 0, 1024, 768],
            dst_offset: 0,
            plane: 1024 * 768,
            row_stride: 1024,
            filter: Filter::Lanczos,
        })
    );
    // a portrait frame fits the same edge on its height
    assert_eq!(plan(3000, 4000).expect("plan").size, (768, 1024));
}

#[test]
fn the_row_is_pixels_then_the_laplacian_pair_then_the_exposure_pair() {
    assert_eq!(row(12, [-3, 99], [4, 5]), [12, -3, 99, 4, 5]);
}

#[test]
fn the_outputs_are_an_int64_row_of_five_and_two_rows_of_twelve() {
    let whole: [i64; 12] = std::array::from_fn(|k| k as i64 + 1);
    let centre: [i64; 12] = std::array::from_fn(|k| 100 + k as i64);
    let [(name, tensor), (colour_name, colours), _] = outputs(Signals {
        sums: [6, 1, 2, 3, 4],
        colours: [whole, centre],
        grid: Grid {
            rows: 1,
            cols: 1,
            cells: vec![[6, 1, 2]],
        },
    });
    assert_eq!(name, "quality_sums");
    assert_eq!(
        tensor,
        Tensor::Int64 {
            shape: vec![1, 5],
            data: vec![6, 1, 2, 3, 4]
        }
    );
    assert_eq!(colour_name, "colour_counts");
    assert_eq!(
        colours,
        Tensor::Int64 {
            shape: vec![2, 12],
            data: (1..=12).chain(100..112).collect()
        }
    );
}

#[test]
fn the_grid_has_32_cells_on_the_long_side_and_the_short_side_in_proportion() {
    assert_eq!(grid_shape(1024, 768), (24, 32));
    assert_eq!(grid_shape(768, 1024), (32, 24));
    assert_eq!(grid_shape(1024, 1024), (32, 32));
    // 32 * 683 / 1024 = 21.34 and 32 * 688 / 1024 = 21.5 (half up)
    assert_eq!(grid_shape(1024, 683), (21, 32));
    assert_eq!(grid_shape(1024, 688), (22, 32));
    // a panorama keeps one row; a picture under 32 px has one cell per pixel at most
    assert_eq!(grid_shape(1024, 3), (1, 32));
    assert_eq!(grid_shape(10, 3), (3, 10));
    assert_eq!(grid_shape(1, 1), (1, 1));
}

#[test]
fn the_cells_tile_the_picture_row_by_row_with_integer_edges() {
    let rects = grid_rects(1000, 750);
    assert_eq!(rects.len(), 24 * 32);
    assert_eq!(rects[0], [0, 0, 31, 31]);
    assert_eq!(rects[1], [31, 0, 62, 31]);
    assert_eq!(rects[32], [0, 31, 31, 62]);
    assert_eq!(rects[rects.len() - 1], [968, 718, 1000, 750]);
    let area: i64 = rects
        .iter()
        .map(|[x1, y1, x2, y2]| (x2 - x1) * (y2 - y1))
        .sum();
    assert_eq!(area, 1000 * 750);
    for [x1, y1, x2, y2] in &rects {
        assert!(x1 < x2 && y1 < y2, "an empty cell {x1} {y1} {x2} {y2}");
    }
    assert_eq!(grid_rects(1024, 768)[24 * 32 - 1], [992, 736, 1024, 768]);
}

/// A seeded RGB picture with detail in every cell.
fn noise(w: usize, h: usize) -> Vec<u8> {
    let mut s = 0x9e37_79b9_u32;
    (0..w * h * 3)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            (s >> 24) as u8
        })
        .collect()
}

#[test]
fn each_cell_is_the_host_sums_of_its_own_rectangle_mirrored_at_its_edge() {
    let (w, h) = (100, 61);
    let rgb = noise(w, h);
    let grid = host_grid(&rgb, w, h).expect("grid");
    assert_eq!((grid.rows, grid.cols), (20, 32));
    let rects = grid_rects(w as u32, h as u32);
    assert_eq!(grid.cells.len(), rects.len());
    let mut whole_sum = 0;
    for (cell, &[x1, y1, x2, y2]) in grid.cells.iter().zip(&rects) {
        let (cw, ch) = ((x2 - x1) as usize, (y2 - y1) as usize);
        let mut sub = Vec::with_capacity(cw * ch * 3);
        for y in y1 as usize..y2 as usize {
            sub.extend_from_slice(&rgb[(y * w + x1 as usize) * 3..(y * w + x2 as usize) * 3]);
        }
        let want = host_sums(&sub, cw, ch).expect("sums");
        assert_eq!(*cell, [want[0], want[1], want[2]], "cell {x1} {y1}");
        whole_sum += cell[2];
    }
    // the mirror at each cell's edge differs from the whole picture's Laplacian there
    assert_ne!(whole_sum, host_sums(&rgb, w, h).expect("sums")[2]);
}

#[test]
fn the_grid_takes_the_pixels_of_each_rectangle_beside_its_laplacian_pair() {
    let rects = grid_rects(64, 32);
    let lap: Vec<[i64; 2]> = (0..rects.len() as i64).map(|k| [k, 10 * k]).collect();
    let grid = grid_of(64, 32, &lap).expect("grid");
    assert_eq!((grid.rows, grid.cols), (16, 32));
    assert_eq!(grid.cells[0], [4, 0, 0]);
    assert_eq!(grid.cells[5], [4, 5, 50]);
    let short = grid_of(64, 32, &lap[1..]).expect_err("one pair short");
    assert!(short.contains("512"), "{short}");
}

#[test]
fn the_grid_is_answered_as_an_int64_tensor_of_rows_cols_and_three() {
    let grid = Grid {
        rows: 1,
        cols: 2,
        cells: vec![[4, 1, 2], [4, 3, 4]],
    };
    let out = outputs(Signals {
        sums: [8, 4, 6, 0, 0],
        colours: [[0; 12]; 2],
        grid,
    });
    let (name, tensor) = &out[2];
    assert_eq!(*name, "sharpness_grid");
    assert_eq!(
        *tensor,
        Tensor::Int64 {
            shape: vec![1, 2, 3],
            data: vec![4, 1, 2, 4, 3, 4]
        }
    );
}

/// A `w x h` picture of grey pixels (r = g = b), whose grey is the value itself.
fn greys(w: usize, values: &[u8]) -> (Vec<u8>, usize) {
    (
        values.iter().flat_map(|v| [*v; 3]).collect(),
        values.len() / w,
    )
}

#[test]
fn a_rectangle_counts_the_greys_at_or_below_five_and_at_or_above_250_inside_it_only() {
    // row 0: 0 5 6 128   row 1: 249 250 255 3
    let (rgb, h) = greys(4, &[0, 5, 6, 128, 249, 250, 255, 3]);
    let count = |rect| host_rect_exposure(&rgb, 4, h, rect).expect("counts");
    assert_eq!(
        count([0, 0, 4, 2]),
        [3, 2],
        "the whole picture: 0, 5, 3 and 250, 255"
    );
    assert_eq!(count([1, 0, 3, 2]), [1, 2], "5 | 6 | 250 | 255");
    assert_eq!(count([2, 0, 3, 1]), [0, 0], "one pixel of 6");
    assert_eq!(
        count([1, 1, 2, 2]),
        [0, 1],
        "one pixel of 250: the bound counts"
    );
    assert_eq!(
        count([1, 0, 2, 1]),
        [1, 0],
        "one pixel of 5: the bound counts"
    );
}

#[test]
fn the_grey_is_the_weighted_integer_one_so_the_bounds_fall_on_colours_too() {
    // (0, 0, 44) is grey 5, (0, 0, 50) is 6; (255, 255, 207) is 250, (255, 255, 206) is 249
    let rgb = [0, 0, 44, 0, 0, 50, 255, 255, 207, 255, 255, 206];
    assert_eq!(grey([0, 0, 44]), 5);
    assert_eq!(grey([255, 255, 207]), 250);
    assert_eq!(
        host_rect_exposure(&rgb, 4, 1, [0, 0, 4, 1]).expect("counts"),
        [1, 1]
    );
}

#[test]
fn the_rectangle_of_the_whole_picture_counts_what_the_quality_sums_count() {
    let (w, h) = (37, 23);
    // channels drawn from values on both sides of the bounds, so colours land on and off them
    let levels = [0, 5, 6, 128, 249, 250, 255];
    let mut state = 0x9E37_79B9_7F4A_7C15_u64;
    let rgb: Vec<u8> = (0..w * h * 3)
        .map(|_| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            levels[(state >> 33) as usize % levels.len()]
        })
        .collect();
    let sums = host_sums(&rgb, w, h).expect("sums");
    let got = host_rect_exposure(&rgb, w, h, [0, 0, w as i64, h as i64]).expect("counts");
    assert_eq!(got, [sums[3], sums[4]]);
    assert!(
        got[0] > 0 && got[1] > 0,
        "{got:?} must exercise both counts"
    );
}

#[test]
fn a_rectangle_outside_the_picture_or_empty_is_refused() {
    let (rgb, h) = greys(2, &[0, 1, 2, 3]);
    for rect in [
        [0, 0, 3, 2],
        [0, 0, 2, 3],
        [-1, 0, 2, 2],
        [1, 1, 1, 2],
        [0, 2, 2, 1],
    ] {
        assert!(host_rect_exposure(&rgb, 2, h, rect).is_err(), "{rect:?}");
    }
    assert!(host_rect_exposure(&rgb[..11], 2, h, [0, 0, 2, 2]).is_err());
}
