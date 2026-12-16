//! `signals`: the five sums that give how sharp and how well exposed a photo is (lane Q1).
//!
//! The definitions are run R5's (`scripts/research/photo_quality/signals.py`): the integer grey
//! `(9798 r + 19235 g + 3735 b + 16384) >> 15` (BT.601, the grey of `kernels/prep.cu`'s `lap_sums`),
//! the 4-neighbour Laplacian with the border mirrored without repeating the edge pixel, and the
//! exposure counts of grey values at or below [`EXPOSURE_LOW`] and at or above [`EXPOSURE_HIGH`].
//!
//! The picture is taken at a long edge of [`LONG_EDGE`] px (R5 did at 2048; 1024 keeps grain from
//! scoring as sharpness): a frame that fits is used as it is, a larger
//! one is resampled with the renditions' Lanczos path into an interleaved picture
//! (`derivatives::render_one`), which `lap_sums` and `exposure_counts` read unchanged. The device
//! answers one INT64 `[1, 5]` tensor, [`OUTPUT`]; `host_sums` is the CPU reference its numbers are
//! checked against (`tests/golden_signals.rs` holds it to numpy's integers). The same picture is
//! counted into the eleven basic colours and unnamed, for the whole picture and its centre box,
//! [`COLOUR_OUTPUT`] (`branches/colour_names.rs`), and cut into a coarse grid of cells, each with its
//! own Laplacian sums, [`GRID_OUTPUT`] (plan 17 section 6: where in the photo the detail is).
//!
//! Reduction, done by the reader of the tensor (`[n, sum, squares, dark, bright]`): sharpness is
//! `(n * squares - sum^2) / n^2` (R5's `laplacian_variance`, 0.0 for a picture under 2 pixels on a
//! side); low is `dark / n`, high is `bright / n`, and a photo is badly exposed when
//! `max(low, high) > 0.25` (R5's `EXPOSURE_SHARE`).

use gpu_frame::{Chroma, DeviceBuf, DeviceRange};

use crate::branches::colour_names;
use crate::branches::derivatives::{self, RenderTools};
use crate::fault::GpuFault;
use crate::kernels::{FrameRef, Resample, Staging};
use crate::pipeline::Tensor;
use crate::wire::plan::RenditionSpec;

/// The output holding the five sums (`wire.SUM_COUNT`).
pub const OUTPUT: &str = "quality_sums";
/// The output holding the pixels of each basic colour (`wire.COLOUR_COUNTS`).
pub const COLOUR_OUTPUT: &str = colour_names::OUTPUT;
/// The longest side of the picture the sums are taken from (`LONG_EDGE` of R5). A coarse scale on
/// purpose: the Lanczos downscale averages film grain and sensor noise away (white noise of
/// deviation sigma gives the 4-neighbour Laplacian a variance of 20 sigma^2, Immerkaer 1996, so
/// at the frame's own scale grain scores as detail) while a real edge stays one. Tested by
/// `tests/signals_grain.rs`.
pub const LONG_EDGE: u32 = 1024;
/// Integers in the `quality_sums` output: pixels, Laplacian sum, Laplacian sum of squares, dark
/// count, bright count.
pub const SUM_COUNT: usize = 5;
/// The output holding the sharpness grid (`frame_engine_outputs.SHARPNESS_GRID`).
pub const GRID_OUTPUT: &str = "sharpness_grid";
/// Cells on the picture's long side (`GRID_COLS` of plan 17 section 6): a cell of about 32 px on the
/// 1024 px picture.
pub const GRID_LONG: u32 = 32;
/// Integers per cell of `sharpness_grid`: pixels, Laplacian sum, Laplacian sum of squares.
pub const GRID_SUMS: usize = 3;
/// A grey value at or below this is dark (`EXPOSURE_LOW` of R5).
pub const EXPOSURE_LOW: i32 = 5;
/// A grey value at or above this is bright (`EXPOSURE_HIGH` of R5).
pub const EXPOSURE_HIGH: i32 = 250;

/// The grey of one RGB pixel (`grey_bt601` of R5).
#[cfg(any(test, feature = "test-support"))]
fn grey(rgb: [u8; 3]) -> i32 {
    (i32::from(rgb[0]) * 9798 + i32::from(rgb[1]) * 19235 + i32::from(rgb[2]) * 3735 + 16384) >> 15
}

/// The index a neighbour `i` of an axis of `n` pixels reads: mirrored without repeating the edge
/// (`refl` of `prep.cu`), the pixel itself on a one-pixel axis.
#[cfg(any(test, feature = "test-support"))]
fn mirror(i: i64, n: i64) -> usize {
    let k = if n == 1 {
        0
    } else if i < 0 {
        -i
    } else if i >= n {
        2 * n - 2 - i
    } else {
        i
    };
    usize::try_from(k).unwrap_or(0)
}

/// `[pixels, Laplacian sum, Laplacian sum of squares, dark, bright]` of a `w x h` interleaved RGB
/// picture: the integers the device answers as `quality_sums`, on the CPU.
///
/// # Errors
///
/// The picture is empty, or `rgb` is not `w * h * 3` bytes.
#[cfg(any(test, feature = "test-support"))]
pub fn host_sums(rgb: &[u8], w: usize, h: usize) -> Result<[i64; SUM_COUNT], String> {
    let pixels = w.checked_mul(h).filter(|p| *p > 0);
    let wanted = pixels.and_then(|p| p.checked_mul(3));
    let Some((pixels, wanted)) = pixels.zip(wanted) else {
        return Err(format!("a {w} x {h} picture has no pixels"));
    };
    if rgb.len() != wanted {
        return Err(format!(
            "a {w} x {h} RGB picture is {wanted} bytes, not {}",
            rgb.len()
        ));
    }
    let greys: Vec<i32> = rgb.as_chunks::<3>().0.iter().map(|px| grey(*px)).collect();
    let (mut sum, mut squares, mut dark, mut bright) = (0_i64, 0_i64, 0_i64, 0_i64);
    let (wi, hi) = (w as i64, h as i64);
    for y in 0..h {
        for x in 0..w {
            let c = greys[y * w + x];
            let at = |xx: usize, yy: usize| greys[yy * w + xx];
            let lap = at(mirror(x as i64 - 1, wi), y)
                + at(mirror(x as i64 + 1, wi), y)
                + at(x, mirror(y as i64 - 1, hi))
                + at(x, mirror(y as i64 + 1, hi))
                - 4 * c;
            sum += i64::from(lap);
            squares += i64::from(lap) * i64::from(lap);
            dark += i64::from(c <= EXPOSURE_LOW);
            bright += i64::from(c >= EXPOSURE_HIGH);
        }
    }
    Ok([pixels as i64, sum, squares, dark, bright])
}

/// `[dark, bright]` of the rectangle `x1, y1, x2, y2` (end exclusive) of a `w x h` interleaved RGB
/// picture: the counts of `exposure_rects` of the device (`kernels/signals.cu`), on the CPU. A
/// dark value is a grey at or below [`EXPOSURE_LOW`], a bright one at or above [`EXPOSURE_HIGH`].
///
/// # Errors
///
/// `rgb` is not `w * h * 3` bytes, or the rectangle is empty or not inside the picture.
#[cfg(any(test, feature = "test-support"))]
pub fn host_rect_exposure(
    rgb: &[u8],
    w: usize,
    h: usize,
    rect: [i64; 4],
) -> Result<[i64; 2], String> {
    if w.checked_mul(h).and_then(|p| p.checked_mul(3)) != Some(rgb.len()) {
        return Err(format!(
            "a {w} x {h} RGB picture is not {} bytes",
            rgb.len()
        ));
    }
    let [x1, y1, x2, y2] = rect;
    let inside = |v: i64, edge: usize| (0..=edge as i64).contains(&v);
    if !(inside(x1, w) && inside(x2, w) && inside(y1, h) && inside(y2, h) && x1 < x2 && y1 < y2) {
        return Err(format!("{rect:?} is empty or not inside {w} x {h}"));
    }
    let (mut dark, mut bright) = (0_i64, 0_i64);
    for y in y1 as usize..y2 as usize {
        for x in x1 as usize..x2 as usize {
            let at = (y * w + x) * 3;
            let c = grey([rgb[at], rgb[at + 1], rgb[at + 2]]);
            dark += i64::from(c <= EXPOSURE_LOW);
            bright += i64::from(c >= EXPOSURE_HIGH);
        }
    }
    Ok([dark, bright])
}

/// `(rows, cols)` of the grid of a `w x h` picture: [`GRID_LONG`] cells on the long side (at most one
/// per pixel), `round(GRID_LONG * short / long)` on the short side, half up, at least 1 and at most
/// one per pixel. A square has [`GRID_LONG`] each way; an empty picture has none.
pub fn grid_shape(w: u32, h: u32) -> (u32, u32) {
    let (long, short) = (u64::from(w.max(h)), u64::from(w.min(h)));
    if short == 0 {
        return (0, 0);
    }
    let cells = u64::from(GRID_LONG);
    let along = cells.min(long);
    let across = ((2 * cells * short + long) / (2 * long)).clamp(1, short);
    // both values are at most GRID_LONG
    let (along, across) = (along as u32, across as u32);
    if w >= h {
        (across, along)
    } else {
        (along, across)
    }
}

/// Edge `k` of an axis of `side` pixels cut into `n` cells: `k * side / n`, rounded down.
fn grid_edge(k: u32, n: u32, side: u32) -> i64 {
    i64::from(k) * i64::from(side) / i64::from(n)
}

/// The cells of the grid of a `w x h` picture as `x1, y1, x2, y2` rectangles (end exclusive), row by
/// row from the top left ([`grid_shape`]); they tile the picture with no gap or overlap.
pub fn grid_rects(w: u32, h: u32) -> Vec<[i64; 4]> {
    let (rows, cols) = grid_shape(w, h);
    let mut rects = Vec::with_capacity(rows as usize * cols as usize);
    for r in 0..rows {
        for c in 0..cols {
            rects.push([
                grid_edge(c, cols, w),
                grid_edge(r, rows, h),
                grid_edge(c + 1, cols, w),
                grid_edge(r + 1, rows, h),
            ]);
        }
    }
    rects
}

/// The sharpness grid of a picture: `rows x cols` cells, row-major, each `[pixels, Laplacian sum,
/// Laplacian sum of squares]` with the Laplacian mirrored at the cell's own edge (`lap_sums` of each
/// rectangle), so the cells do not add up to the whole picture's sums.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Grid {
    /// Cells down.
    pub rows: u32,
    /// Cells across.
    pub cols: u32,
    /// `rows * cols` cells, row by row.
    pub cells: Vec<[i64; GRID_SUMS]>,
}

/// The grid of a `w x h` picture from the Laplacian pair of each of its [`grid_rects`], in order: the
/// pixel count of each cell is its rectangle's.
///
/// # Errors
///
/// `lap` does not hold one pair per cell.
pub fn grid_of(w: u32, h: u32, lap: &[[i64; 2]]) -> Result<Grid, String> {
    let (rows, cols) = grid_shape(w, h);
    let rects = grid_rects(w, h);
    if lap.len() != rects.len() {
        return Err(format!(
            "a {w} x {h} picture has {} grid cells, not {}",
            rects.len(),
            lap.len()
        ));
    }
    let cells = rects
        .iter()
        .zip(lap)
        .map(|([x1, y1, x2, y2], [sum, squares])| [(x2 - x1) * (y2 - y1), *sum, *squares])
        .collect();
    Ok(Grid { rows, cols, cells })
}

/// The grid of a `w x h` interleaved RGB picture on the CPU: `host_sums` of each cell's own
/// rectangle, the reference the device's `sharpness_grid` is held to.
///
/// # Errors
///
/// As `host_sums`.
#[cfg(test)]
pub fn host_grid(rgb: &[u8], w: usize, h: usize) -> Result<Grid, String> {
    host_sums(rgb, w, h)?;
    let (wu, hu) = (
        u32::try_from(w).map_err(|e| e.to_string())?,
        u32::try_from(h).map_err(|e| e.to_string())?,
    );
    let mut lap = Vec::new();
    for [x1, y1, x2, y2] in grid_rects(wu, hu) {
        let (x1, y1, x2, y2) = (x1 as usize, y1 as usize, x2 as usize, y2 as usize);
        let mut cell = Vec::with_capacity((x2 - x1) * (y2 - y1) * 3);
        for y in y1..y2 {
            cell.extend_from_slice(&rgb[(y * w + x1) * 3..(y * w + x2) * 3]);
        }
        let sums = host_sums(&cell, x2 - x1, y2 - y1)?;
        lap.push([sums[1], sums[2]]);
    }
    grid_of(wu, hu, &lap)
}

/// The picture the sums are taken from: its size and the resample that makes it, none when the
/// frame itself fits [`LONG_EDGE`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Picture {
    /// Width and height of the picture.
    pub size: (u32, u32),
    /// The Lanczos resample of the whole frame, or `None` when the frame is the picture.
    pub resample: Option<Resample>,
}

/// The picture for a `w x h` frame: `Image.thumbnail`'s size for [`LONG_EDGE`] ([`derivatives::plan`]).
///
/// # Errors
///
/// A size past the kernels' range.
pub fn plan(w: u32, h: u32) -> Result<Picture, String> {
    let spec = RenditionSpec {
        name: OUTPUT.to_owned(),
        side: LONG_EDGE,
        quality: 0,
        format: "jpeg".to_owned(),
    };
    let planned = derivatives::plan(w, h, &[spec], Chroma::default())?
        .pop()
        .ok_or_else(|| format!("no picture planned for {w} x {h}"))?;
    Ok(Picture {
        size: planned.size,
        resample: planned.resample,
    })
}

/// The five sums from the Laplacian pair and the exposure pair of `pixels` pixels.
pub fn row(pixels: u64, lap: [i64; 2], exposure: [i64; 2]) -> [i64; SUM_COUNT] {
    [
        i64::try_from(pixels).unwrap_or(i64::MAX),
        lap[0],
        lap[1],
        exposure[0],
        exposure[1],
    ]
}

/// What the `signals` branch answers for one photo: the five sums, the pixels of each colour and
/// the sharpness grid.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Signals {
    /// `[pixels, Laplacian sum, Laplacian sum of squares, dark, bright]`.
    pub sums: [i64; SUM_COUNT],
    /// Pixels of each class, in the order of [`colour_names::NAMES`] then unnamed: row 0 the whole
    /// picture, row 1 its centre box ([`colour_names::centre_box`]).
    pub colours: [[i64; colour_names::CLASSES]; 2],
    /// The picture's sharpness grid.
    pub grid: Grid,
}

/// The output tensors of one photo: `quality_sums` INT64 `[1, 5]`, `colour_counts` INT64
/// `[2, 12]`, then `sharpness_grid` INT64 `[rows, cols, 3]`.
pub fn outputs(signals: Signals) -> [(&'static str, Tensor); 3] {
    let tensor = |name, rows: i64, data: Vec<i64>| {
        (
            name,
            Tensor::Int64 {
                shape: vec![rows, data.len() as i64 / rows],
                data,
            },
        )
    };
    [
        tensor(OUTPUT, 1, signals.sums.to_vec()),
        tensor(COLOUR_OUTPUT, 2, signals.colours.concat()),
        (
            GRID_OUTPUT,
            Tensor::Int64 {
                shape: vec![
                    i64::from(signals.grid.rows),
                    i64::from(signals.grid.cols),
                    GRID_SUMS as i64,
                ],
                data: signals.grid.cells.concat(),
            },
        ),
    ]
}

/// An interleaved RGB picture on the card, as the sums' kernels read it.
struct Interleaved {
    buf: DeviceBuf,
    size: (u32, u32),
}

impl DeviceRange for Interleaved {
    fn device_addr(&self) -> u64 {
        self.buf.device_addr()
    }

    fn byte_len(&self) -> usize {
        self.buf.byte_len()
    }
}

impl FrameRef for Interleaved {
    fn width(&self) -> u32 {
        self.size.0
    }

    fn height(&self) -> u32 {
        self.size.1
    }
}

/// The five sums and the colour counts of `picture` made from `frame`, waited for. `table` is
/// [`colour_names::class_table`] on the card.
///
/// # Errors
///
/// An allocation, launch or copy fails.
pub fn device_sums(
    tools: &mut RenderTools<'_>,
    staging: &mut Staging,
    table: &DeviceBuf,
    frame: &dyn FrameRef,
    picture: &Picture,
) -> Result<Signals, GpuFault> {
    let stream = std::sync::Arc::clone(tools.encoder.stream());
    let Some(resample) = &picture.resample else {
        return tools
            .kernels
            .quality_sums(tools.frames, &stream, staging, table, frame);
    };
    let pixels = picture.size.0 as usize * picture.size.1 as usize;
    let rgb = Interleaved {
        buf: derivatives::render_one(tools, frame, resample, pixels)?,
        size: picture.size,
    };
    tools
        .kernels
        .quality_sums(tools.frames, &stream, staging, table, &rgb)
}

#[cfg(test)]
#[path = "signals_tests.rs"]
mod tests;
