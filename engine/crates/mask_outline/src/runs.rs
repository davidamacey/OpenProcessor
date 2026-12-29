//! COCO's uncompressed run lengths of a mask that only exists as a coarse grid of values.
//!
//! The mask at the display size is the grid scaled up bilinearly (`align_corners=False`), foreground
//! above 0. It is never built: a column of pixels is mixed from two grid columns, and between two grid
//! rows its value is linear in y, so its sign changes at most once, and not at all where both ends have the
//! same sign. Memory is one column of the grid, where its rows fall on the display, and the list of runs,
//! whatever the display size.
//!
//! The run form is the one `pycocotools` reads (`cocoapi`, `common/maskApi.c`): pixels down each column,
//! columns from left to right, runs alternating with background first.

/// The longest display side a mask is written for.
pub const MAX_SIDE: u32 = 16_384;

/// Values over the whole picture, row by row; above 0 is the object.
#[derive(Debug, Clone, Copy)]
pub struct Grid<'a> {
    /// `width * height` values.
    pub values: &'a [f32],
    /// Cells across.
    pub width: usize,
    /// Cells down.
    pub height: usize,
}

/// A mask at its display size.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Runs {
    /// COCO order: down each column, columns left to right, background first.
    pub counts: Vec<u32>,
    /// The smallest box of the foreground in pixels, `[x0, y0, x1, y1)`; `None` for an empty mask.
    pub bounds: Option<[u32; 4]>,
}

/// Why no runs could be written.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum RunsError {
    /// `values.len()` is not `width * height`, or a side is 0.
    #[error("the grid's values are not width by height")]
    GridShape,
    /// A display side is 0 or above [`MAX_SIDE`].
    #[error("a display side of {0} is not 1 to {MAX_SIDE}")]
    DisplaySide(u32),
    /// The mask needs more than `max_runs` runs.
    #[error("the mask has more than {max_runs} runs")]
    TooManyRuns {
        /// The most runs the caller takes.
        max_runs: usize,
    },
    /// A value is not finite.
    #[error("the grid holds a value that is not finite")]
    NotFinite,
}

/// The runs of `grid` scaled to `width` by `height` pixels, at most `max_runs` of them.
///
/// Memory: two values for each of the `grid.height` rows, and the runs. The arithmetic is f64.
///
/// # Errors
///
/// [`RunsError`]: a grid that is not `width * height` finite values, a display side outside 1 to
/// [`MAX_SIDE`], or a mask that needs more than `max_runs` runs.
pub fn from_grid(
    grid: Grid<'_>,
    width: u32,
    height: u32,
    max_runs: usize,
) -> Result<Runs, RunsError> {
    if grid.width == 0
        || grid.height == 0
        || grid.width.checked_mul(grid.height) != Some(grid.values.len())
    {
        return Err(RunsError::GridShape);
    }
    if let Some(side) = [width, height]
        .into_iter()
        .find(|side| !(1..=MAX_SIDE).contains(side))
    {
        return Err(RunsError::DisplaySide(side));
    }
    if !grid.values.iter().all(|v| v.is_finite()) {
        return Err(RunsError::NotFinite);
    }
    let mut writer = Writer::new(grid.height, height, max_runs);
    writer.write(grid, width)?;
    Ok(Runs {
        counts: writer.counts,
        bounds: writer.bounds,
    })
}

/// A pixel's place on an axis of `cells` cells over `pixels` pixels, held inside the grid.
fn place(pixel: u32, cells: usize, pixels: u32) -> f64 {
    ((f64::from(pixel) + 0.5) * cells as f64 / f64::from(pixels) - 0.5)
        .clamp(0.0, (cells - 1) as f64)
}

/// Linear between `a` and `b`. In this form the computed value is monotonic in `f` when `a` and `b`
/// differ in sign, which is what lets a column be cut where its sign changes.
fn mix(a: f64, b: f64, f: f64) -> f64 {
    a * (1.0 - f) + b * f
}

/// The first pixel of `pixels` whose place is at or after `cell`.
fn first_pixel_of(cell: usize, cells: usize, pixels: u32) -> u32 {
    let at = cell as f64;
    let estimate = (at + 0.5) * f64::from(pixels) / cells as f64 - 0.5;
    let mut pixel = (estimate.ceil().max(0.0) as u32).min(pixels);
    while pixel > 0 && place(pixel - 1, cells, pixels) >= at {
        pixel -= 1;
    }
    while pixel < pixels && place(pixel, cells, pixels) < at {
        pixel += 1;
    }
    pixel
}

struct Writer {
    /// The grid's values at the pixel column being written.
    column: Vec<f64>,
    /// For each row of the grid, the first pixel past the stretch between it and the next one.
    ends: Vec<u32>,
    height: u32,
    counts: Vec<u32>,
    max_runs: usize,
    /// Whether the run being counted is foreground, and its pixels so far.
    foreground: bool,
    length: u32,
    bounds: Option<[u32; 4]>,
}

impl Writer {
    fn new(rows: usize, height: u32, max_runs: usize) -> Self {
        Self {
            column: vec![0.0; rows],
            ends: (1..rows)
                .map(|row| first_pixel_of(row, rows, height))
                .chain([height])
                .collect(),
            height,
            counts: Vec::new(),
            max_runs,
            foreground: false,
            length: 0,
            bounds: None,
        }
    }

    fn write(&mut self, grid: Grid<'_>, width: u32) -> Result<(), RunsError> {
        for x in 0..width {
            let at = place(x, grid.width, width);
            let left = at as usize;
            let right = (left + 1).min(grid.width - 1);
            let f = at - left as f64;
            for (value, row) in self
                .column
                .iter_mut()
                .zip(grid.values.chunks_exact(grid.width))
            {
                *value = mix(f64::from(row[left]), f64::from(row[right]), f);
            }
            self.pixel_column(x)?;
        }
        self.close()
    }

    /// The pixels of column `x`, one stretch between two grid rows after the other.
    fn pixel_column(&mut self, x: u32) -> Result<(), RunsError> {
        let cells = self.column.len();
        let mut start = 0;
        for cell in 0..cells {
            let end = self.ends[cell];
            if end == start {
                continue;
            }
            let upper = self.column[cell];
            let lower = self.column[(cell + 1).min(cells - 1)];
            if (upper > 0.0) == (lower > 0.0) {
                self.add(upper > 0.0, x, start, end)?;
                start = end;
                continue;
            }
            let height = self.height;
            let inside = |y: u32| mix(upper, lower, place(y, cells, height) - cell as f64) > 0.0;
            let first = inside(start);
            if inside(end - 1) == first {
                self.add(first, x, start, end)?;
            } else {
                // The sign changes once in `start + 1..end`: compute where, then ask the pixels.
                let crossing = cell as f64 + upper / (upper - lower);
                let row = (crossing + 0.5) * f64::from(height) / cells as f64 - 0.5;
                let mut split = (row.ceil().max(0.0) as u32).clamp(start + 1, end - 1);
                while inside(split - 1) != first {
                    split -= 1;
                }
                while inside(split) == first {
                    split += 1;
                }
                self.add(first, x, start, split)?;
                self.add(!first, x, split, end)?;
            }
            start = end;
        }
        Ok(())
    }

    /// Pixels `top..bottom` of column `x`, all `foreground` or all not.
    fn add(&mut self, foreground: bool, x: u32, top: u32, bottom: u32) -> Result<(), RunsError> {
        if foreground != self.foreground {
            self.close()?;
            self.foreground = foreground;
            self.length = 0;
        }
        self.length += bottom - top;
        if foreground {
            let [x0, y0, x1, y1] = self.bounds.unwrap_or([x, top, x + 1, bottom]);
            self.bounds = Some([x0.min(x), y0.min(top), x1.max(x + 1), y1.max(bottom)]);
        }
        Ok(())
    }

    /// Writes the run being counted.
    fn close(&mut self) -> Result<(), RunsError> {
        if self.counts.len() == self.max_runs {
            return Err(RunsError::TooManyRuns {
                max_runs: self.max_runs,
            });
        }
        self.counts.push(self.length);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::{Grid, RunsError, Writer};

    /// A disc on a 288 x 288 grid.
    fn disc() -> Vec<f32> {
        (0..288_u32 * 288)
            .map(|i| {
                let (x, y) = (f64::from(i % 288) - 143.5, f64::from(i / 288) - 143.5);
                (100.0 - x.hypot(y)) as f32
            })
            .collect()
    }

    const GRID: usize = 288;

    #[test]
    fn a_large_display_holds_one_grid_column_and_the_runs() {
        let values = disc();
        let grid = Grid {
            values: &values,
            width: GRID,
            height: GRID,
        };
        let mut writer = Writer::new(GRID, 10_000, usize::MAX);
        writer.write(grid, 10_000).unwrap();
        assert_eq!(writer.column.capacity(), GRID);
        assert_eq!(writer.ends.len(), GRID);
        // two runs a column at most for a disc, so the list never grew past what a `Vec` doubles to
        assert!(writer.counts.len() <= 20_001, "{}", writer.counts.len());
        assert!(writer.counts.capacity() <= 2 * writer.counts.len());
    }

    #[test]
    fn the_list_never_passes_the_limit() {
        let values: Vec<f32> = (0..64_u32)
            .map(|i| if (i % 8 + i / 8) % 2 == 0 { 1.0 } else { -1.0 })
            .collect();
        let grid = Grid {
            values: &values,
            width: 8,
            height: 8,
        };
        let mut writer = Writer::new(8, 100, 10);
        assert_eq!(
            writer.write(grid, 100),
            Err(RunsError::TooManyRuns { max_runs: 10 })
        );
        assert_eq!(writer.counts.len(), 10);
    }
}
