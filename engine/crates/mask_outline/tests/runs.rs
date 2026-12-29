//! The run writer against a plain reference (every pixel by the formula) and against vectors that
//! pycocotools proved (`scripts/codegen/mask_run_goldens.py`).

#![expect(
    clippy::unwrap_used,
    reason = "clippy.toml allows unwrap only inside #[test] functions; the helpers panic on a broken fixture"
)]

use mask_outline::{Grid, MAX_SIDE, Runs, RunsError, from_grid};
use serde::Deserialize;

/// The two cells a pixel lies between on an axis, and how far it is from the first to the second.
fn cells_of(pixel: u32, cells: usize, pixels: u32) -> (usize, usize, f64) {
    let place = ((f64::from(pixel) + 0.5) * cells as f64 / f64::from(pixels) - 0.5)
        .clamp(0.0, (cells - 1) as f64);
    let first = place.floor() as usize;
    (first, (first + 1).min(cells - 1), place - first as f64)
}

/// Whether pixel `(x, y)` is in the mask: the bilinear value of the grid there, above 0.
fn inside(grid: Grid<'_>, size: (u32, u32), x: u32, y: u32) -> bool {
    let (left, right, fx) = cells_of(x, grid.width, size.0);
    let (top, bottom, fy) = cells_of(y, grid.height, size.1);
    let row = |r: usize| {
        f64::from(grid.values[r * grid.width + left]) * (1.0 - fx)
            + f64::from(grid.values[r * grid.width + right]) * fx
    };
    row(top) * (1.0 - fy) + row(bottom) * fy > 0.0
}

/// The answer pixel by pixel, down each column.
fn reference(grid: Grid<'_>, width: u32, height: u32) -> Runs {
    let mut counts = vec![0_u32];
    let mut bounds: Option<[u32; 4]> = None;
    let mut current = false;
    for x in 0..width {
        for y in 0..height {
            let pixel = inside(grid, (width, height), x, y);
            if pixel != current {
                current = pixel;
                counts.push(0);
            }
            *counts.last_mut().unwrap() += 1;
            if pixel {
                let [x0, y0, x1, y1] = bounds.unwrap_or([x, y, x + 1, y + 1]);
                bounds = Some([x0.min(x), y0.min(y), x1.max(x + 1), y1.max(y + 1)]);
            }
        }
    }
    Runs { counts, bounds }
}

/// Values that are often exactly 0 or equal and opposite, so that a crossing lands on a pixel centre.
fn random_values(random: &mut fastrand::Rng, len: usize) -> Vec<f32> {
    (0..len)
        .map(|_| match random.u8(0..5) {
            0 => -1.0,
            1 => 1.0,
            2 => 0.0,
            _ => random.f32() * 20.0 - 10.0,
        })
        .collect()
}

#[test]
fn a_crossing_on_a_pixel_centre_goes_to_the_background() {
    // 2 cells over 7 pixels: the fourth is halfway between -1 and 1, so its value is 0
    for (values, counts) in [([-1.0, 1.0], vec![4, 3]), ([1.0, -1.0], vec![0, 3, 4])] {
        let grid = Grid {
            values: &values,
            width: 1,
            height: 2,
        };
        assert_eq!(from_grid(grid, 1, 7, 8).unwrap().counts, counts);
    }
}

#[test]
fn random_grids_at_random_sizes_equal_the_reference() {
    let mut random = fastrand::Rng::with_seed(39);
    for round in 0..4000 {
        let (grid_width, grid_height) = (random.usize(1..8), random.usize(1..8));
        let values = random_values(&mut random, grid_width * grid_height);
        let grid = Grid {
            values: &values,
            width: grid_width,
            height: grid_height,
        };
        // larger than the grid, smaller, one pixel wide, one pixel high
        let (width, height) = match round % 4 {
            0 => (random.u32(8..60), random.u32(8..60)),
            1 => (
                random.u32(1..=grid_width as u32),
                random.u32(1..=grid_height as u32),
            ),
            2 => (1, random.u32(1..60)),
            _ => (random.u32(1..60), 1),
        };
        let got = from_grid(grid, width, height, usize::MAX).unwrap();
        assert_eq!(
            got,
            reference(grid, width, height),
            "{grid_width}x{grid_height} {values:?} at {width}x{height}"
        );
    }
}

#[derive(Deserialize)]
struct Document {
    cases: Vec<Case>,
}

#[derive(Deserialize)]
struct Case {
    name: String,
    grid_width: usize,
    grid_height: usize,
    values: Vec<f32>,
    width: u32,
    height: u32,
    counts: Vec<u32>,
    bounds: Option<[u32; 4]>,
}

#[test]
fn the_answers_equal_the_pycocotools_vectors() {
    let text = include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../../tests/fixtures/vision/mask_runs.json"
    ));
    let cases = serde_json::from_str::<Document>(text).unwrap().cases;
    assert!(cases.iter().any(|c| c.bounds.is_none()));
    for case in cases {
        let grid = Grid {
            values: &case.values,
            width: case.grid_width,
            height: case.grid_height,
        };
        let got = from_grid(grid, case.width, case.height, usize::MAX).unwrap();
        assert_eq!(got.counts, case.counts, "{}", case.name);
        assert_eq!(got.bounds, case.bounds, "{}", case.name);
        assert!(
            got.counts.iter().skip(1).all(|&run| run > 0),
            "{}",
            case.name
        );
    }
}

#[test]
fn a_display_of_ten_thousand_squared_equals_the_reference_on_fifty_columns() {
    let mut random = fastrand::Rng::with_seed(288);
    let values = random_values(&mut random, 12 * 12);
    let grid = Grid {
        values: &values,
        width: 12,
        height: 12,
    };
    let side = 10_000_u32;
    let got = from_grid(grid, side, side, usize::MAX).unwrap();
    // where each run ends, in pixels of the whole mask
    let ends: Vec<u64> = got
        .counts
        .iter()
        .scan(0_u64, |end, &run| {
            *end += u64::from(run);
            Some(*end)
        })
        .collect();
    assert_eq!(ends.last(), Some(&(u64::from(side) * u64::from(side))));
    for x in (0..50).map(|i| i * 200 + 7) {
        let mut run = ends.partition_point(|&end| end <= u64::from(x) * u64::from(side));
        for y in 0..side {
            let pixel = u64::from(x) * u64::from(side) + u64::from(y);
            while ends[run] <= pixel {
                run += 1;
            }
            let expected = inside(grid, (side, side), x, y);
            assert_eq!(run % 2 == 1, expected, "pixel ({x}, {y})");
        }
    }
}

#[test]
fn a_mask_with_more_runs_than_asked_for_is_refused() {
    let values: Vec<f32> = (0..64_u32)
        .map(|i| if (i % 8 + i / 8) % 2 == 0 { 1.0 } else { -1.0 })
        .collect();
    let grid = Grid {
        values: &values,
        width: 8,
        height: 8,
    };
    let all = from_grid(grid, 100, 100, usize::MAX).unwrap().counts;
    assert_eq!(from_grid(grid, 100, 100, all.len()).unwrap().counts, all);
    let max_runs = all.len() - 1;
    assert_eq!(
        from_grid(grid, 100, 100, max_runs),
        Err(RunsError::TooManyRuns { max_runs })
    );
}

#[test]
fn a_grid_or_a_display_that_cannot_be_written_is_refused() {
    let values = [1.0; 4];
    let grid = |width, height| Grid {
        values: &values,
        width,
        height,
    };
    for (width, height) in [(3, 2), (0, 4), (4, 0)] {
        assert_eq!(
            from_grid(grid(width, height), 10, 10, 8),
            Err(RunsError::GridShape)
        );
    }
    for (width, height, side) in [(0, 10, 0), (10, MAX_SIDE + 1, MAX_SIDE + 1)] {
        assert_eq!(
            from_grid(grid(2, 2), width, height, 8),
            Err(RunsError::DisplaySide(side))
        );
    }
    let holed = [1.0, f32::NAN, 1.0, 1.0];
    let grid = Grid {
        values: &holed,
        width: 2,
        height: 2,
    };
    assert_eq!(from_grid(grid, 10, 10, 8), Err(RunsError::NotFinite));
}
