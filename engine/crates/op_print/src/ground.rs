//! `op-print ground`: the relative luminance of the part of a crop file that lies under a caption.
//!
//! Python decodes no photo, so the one step of the caption-contrast correction that needs a pixel (what lies under
//! the words) is done here. Each region names a crop file, the part of it as fractions of its width and height, and
//! a grid of `cols` by `rows` cells. The part is cut out, resized to the grid by an exact area average (every cell
//! is the mean of the source pixels it covers, with fractional weights at its edges), rounded to 8 bits per channel
//! and read as sRGB: no ICC profile is applied, as the Python path it replaces did not. Each cell is then its WCAG
//! 2.x relative luminance (<https://www.w3.org/TR/WCAG22/#dfn-relative-luminance>): the channel linearised through
//! the sRGB transfer function, weighted 0.2126, 0.7152 and 0.0722. The caller decides what contrast a caption needs.

use std::collections::BTreeMap;
use std::fs;
use std::io::Read;
use std::path::Path;

use serde::{Deserialize, Serialize};
use zune_jpeg::JpegDecoder;
use zune_jpeg::zune_core::bytestream::ZCursor;
use zune_jpeg::zune_core::colorspace::ColorSpace;
use zune_jpeg::zune_core::options::DecoderOptions;

use crate::document::{MAX_IMAGES, check_file_name, resolve_inside};
use crate::report::{ErrorCode, PrintError};

/// Version of the request file.
pub const REQUEST_VERSION: u32 = 1;
/// Most regions in one request (one per caption; a book has at most as many captions as images).
pub const MAX_REGIONS: usize = MAX_IMAGES;
/// Most cells along one side of a grid.
pub const MAX_CELL_SIDE: u32 = 256;
/// Most cells in one request, so the answer (about 24 bytes a cell) stays under 48 MiB.
pub const MAX_TOTAL_CELLS: u64 = 2_000_000;
/// Longest side of a crop file this program decodes, in pixels (the engine never cuts one longer than 8,192).
const MAX_PIXEL_SIDE: usize = 16_384;
/// Largest crop file this program reads, in bytes.
const MAX_FILE_BYTES: u64 = 256 << 20;

const RED: f64 = 0.2126;
const GREEN: f64 = 0.7152;
const BLUE: f64 = 0.0722;

/// The request file: the regions to measure.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GroundRequest {
    /// Request version, 1.
    pub version: u32,
    /// The regions, answered in this order.
    pub regions: Vec<Region>,
}

/// One part of one crop file.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Region {
    /// The crop file, a name inside the input folder.
    pub file: String,
    /// Left edge of the part, as a fraction of the file's width.
    pub left: f64,
    /// Top edge, as a fraction of the file's height.
    pub top: f64,
    /// Right edge, as a fraction of the file's width.
    pub right: f64,
    /// Bottom edge, as a fraction of the file's height.
    pub bottom: f64,
    /// Cells across, 1 to [`MAX_CELL_SIDE`].
    pub cols: u32,
    /// Cells down, 1 to [`MAX_CELL_SIDE`].
    pub rows: u32,
}

/// What `op-print ground` prints: for each region, in order, the relative luminance of its cells, row by row.
#[derive(Debug, Clone, Default, PartialEq, Serialize)]
pub struct GroundReport {
    /// One list of `cols * rows` luminances per region.
    pub cells: Vec<Vec<f64>>,
}

impl GroundReport {
    /// The report as the one JSON line `op-print ground` prints.
    ///
    /// # Errors
    /// Returns the serialiser's error; the report holds only numbers, so it does not occur.
    pub fn to_json(&self) -> Result<String, serde_json::Error> {
        serde_json::to_string(self)
    }
}

impl GroundRequest {
    /// Reads and checks a request.
    ///
    /// # Errors
    /// `bad_document` (not a request of this shape), `unsupported_version`, `limit_images` (more regions than a
    /// document holds, or more than [`MAX_TOTAL_CELLS`] cells), `bad_path` (a file name that is not a plain relative one) and `bad_geometry` (a part that is
    /// not finite, not inside the file or not ordered, or a grid outside 1 to [`MAX_CELL_SIDE`]).
    pub fn from_json(bytes: &[u8]) -> Result<Self, PrintError> {
        let request: Self = serde_json::from_slice(bytes).map_err(|err| {
            PrintError::new(
                ErrorCode::BadDocument,
                format!("the request is not valid: {err}"),
            )
        })?;
        if request.version != REQUEST_VERSION {
            return Err(PrintError::new(
                ErrorCode::UnsupportedVersion,
                format!(
                    "request version {} is not {REQUEST_VERSION}",
                    request.version
                ),
            ));
        }
        if request.regions.len() > MAX_REGIONS {
            return Err(PrintError::new(
                ErrorCode::LimitImages,
                format!("more than {MAX_REGIONS} regions"),
            ));
        }
        for region in &request.regions {
            check_file_name(&region.file)?;
            region.check_geometry()?;
        }
        let cells: u64 = request
            .regions
            .iter()
            .map(|r| u64::from(r.cols) * u64::from(r.rows))
            .sum();
        if cells > MAX_TOTAL_CELLS {
            return Err(PrintError::new(
                ErrorCode::LimitImages,
                format!("more than {MAX_TOTAL_CELLS} cells in one request"),
            ));
        }
        Ok(request)
    }
}

impl Region {
    fn check_geometry(&self) -> Result<(), PrintError> {
        let fractions = [self.left, self.top, self.right, self.bottom];
        let ordered = self.left <= self.right && self.top <= self.bottom;
        let inside = fractions.iter().all(|f| (0.0..=1.0).contains(f));
        let grid =
            (1..=MAX_CELL_SIDE).contains(&self.cols) && (1..=MAX_CELL_SIDE).contains(&self.rows);
        if ordered && inside && grid {
            Ok(())
        } else {
            Err(PrintError::new(
                ErrorCode::BadGeometry,
                "a region needs 0 <= left <= right <= 1, 0 <= top <= bottom <= 1 and a grid of 1 to 256 cells a side",
            )
            .file(&self.file))
        }
    }
}

/// The WCAG linear light value of each 8-bit sRGB channel value.
fn linear_table() -> [f64; 256] {
    let mut table = [0.0; 256];
    for (value, slot) in table.iter_mut().enumerate() {
        let c = value as f64 / 255.0;
        *slot = if c <= 0.04045 {
            c / 12.92
        } else {
            ((c + 0.055) / 1.055).powf(2.4)
        };
    }
    table
}

/// A crop file's pixels: `width * height` RGB triples.
struct Pixels {
    width: usize,
    height: usize,
    rgb: Vec<u8>,
}

fn decode(path: &Path, file: &str) -> Result<Pixels, PrintError> {
    let invalid = |why: String| PrintError::new(ErrorCode::ImageInvalid, why).file(file);
    let mut bytes = Vec::new();
    fs::File::open(path)
        .and_then(|f| f.take(MAX_FILE_BYTES + 1).read_to_end(&mut bytes))
        .map_err(|err| {
            PrintError::new(ErrorCode::Io, format!("cannot read the file: {err}")).file(file)
        })?;
    if bytes.len() as u64 > MAX_FILE_BYTES {
        return Err(invalid(format!(
            "the file is longer than {MAX_FILE_BYTES} bytes"
        )));
    }
    let options = DecoderOptions::default()
        .jpeg_set_out_colorspace(ColorSpace::RGB)
        .set_max_width(MAX_PIXEL_SIDE)
        .set_max_height(MAX_PIXEL_SIDE);
    let mut decoder = JpegDecoder::new_with_options(ZCursor::new(bytes), options);
    let rgb = decoder
        .decode()
        .map_err(|err| invalid(format!("not a JPEG the program reads: {err}")))?;
    let info = decoder
        .info()
        .ok_or_else(|| invalid("the JPEG has no header".to_owned()))?;
    let (width, height) = (usize::from(info.width), usize::from(info.height));
    if rgb.len() != width * height * 3 {
        return Err(invalid("the JPEG did not decode to RGB".to_owned()));
    }
    Ok(Pixels { width, height, rgb })
}

/// The pixel rectangle `(left, top, right, bottom)` of a part: each edge rounded to the nearest pixel (halves to
/// even), at least one pixel wide and high, inside the file.
fn pixel_rect(region: &Region, width: usize, height: usize) -> (usize, usize, usize, usize) {
    let edge = |fraction: f64, side: usize| (fraction * side as f64).round_ties_even() as usize;
    let left = edge(region.left, width).min(width - 1);
    let top = edge(region.top, height).min(height - 1);
    let right = edge(region.right, width).max(left + 1).min(width);
    let bottom = edge(region.bottom, height).max(top + 1).min(height);
    (left, top, right, bottom)
}

/// For each of `cells` output cells, the source pixels `(first, weights)` it averages: the cell covers
/// `[i * n / cells, (i + 1) * n / cells)` of `n` source pixels and each pixel weighs the length it overlaps.
fn spans(n: usize, cells: usize) -> Vec<(usize, Vec<f64>)> {
    let step = n as f64 / cells as f64;
    (0..cells)
        .map(|i| {
            let (from, to) = (i as f64 * step, (i + 1) as f64 * step);
            let first = from.floor() as usize;
            let last = (to.ceil() as usize).min(n);
            let weights = (first..last)
                .map(|p| ((p + 1) as f64).min(to) - (p as f64).max(from))
                .map(|w| w / step)
                .collect();
            (first, weights)
        })
        .collect()
}

/// The part of `pixels` resized to `cols` by `rows` by an exact area average: a horizontal pass over the rows of
/// the part, then a vertical one, then each channel rounded to 8 bits. The result is `cols * rows` RGB triples.
fn area_average(
    pixels: &Pixels,
    rect: (usize, usize, usize, usize),
    cols: usize,
    rows: usize,
) -> Vec<u8> {
    let (left, top, right, bottom) = rect;
    let (across, down) = (right - left, bottom - top);
    let mut wide = vec![0.0_f64; down * cols * 3];
    for (cell, (first, weights)) in spans(across, cols).iter().enumerate() {
        for y in 0..down {
            let row = ((top + y) * pixels.width + left + first) * 3;
            for (k, weight) in weights.iter().enumerate() {
                for c in 0..3 {
                    wide[(y * cols + cell) * 3 + c] +=
                        weight * f64::from(pixels.rgb[row + k * 3 + c]);
                }
            }
        }
    }
    let mut out = vec![0_u8; cols * rows * 3];
    for (cell, (first, weights)) in spans(down, rows).iter().enumerate() {
        for x in 0..cols * 3 {
            let mean: f64 = weights
                .iter()
                .enumerate()
                .map(|(k, weight)| weight * wide[(first + k) * cols * 3 + x])
                .sum();
            out[cell * cols * 3 + x] = (mean + 0.5).floor().clamp(0.0, 255.0) as u8;
        }
    }
    out
}

fn luminances(rgb: &[u8], table: &[f64; 256]) -> Vec<f64> {
    rgb.as_chunks::<3>()
        .0
        .iter()
        .map(|p| {
            RED * table[usize::from(p[0])]
                + GREEN * table[usize::from(p[1])]
                + BLUE * table[usize::from(p[2])]
        })
        .collect()
}

/// Measures every region of `request` against the crop files in `input`.
///
/// Each file is decoded once, whatever the number of regions that name it, and dropped before the next is read.
///
/// # Errors
/// `image_missing`, `bad_path` or `io` for a file that cannot be opened inside `input`, and `image_invalid` for one
/// that is not a JPEG the program decodes.
pub fn measure(request: &GroundRequest, input: &Path) -> Result<GroundReport, PrintError> {
    let root = input.canonicalize().map_err(|err| {
        PrintError::new(
            ErrorCode::Io,
            format!("cannot open the input folder: {err}"),
        )
    })?;
    let mut by_file: BTreeMap<&str, Vec<usize>> = BTreeMap::new();
    for (at, region) in request.regions.iter().enumerate() {
        by_file.entry(region.file.as_str()).or_default().push(at);
    }
    let table = linear_table();
    let mut cells = vec![Vec::new(); request.regions.len()];
    for (file, regions) in by_file {
        let pixels = decode(&resolve_inside(&root, file)?, file)?;
        for at in regions {
            let region = &request.regions[at];
            let rect = pixel_rect(region, pixels.width, pixels.height);
            let small = area_average(&pixels, rect, region.cols as usize, region.rows as usize);
            cells[at] = luminances(&small, &table);
        }
    }
    Ok(GroundReport { cells })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn grid(width: usize, height: usize, level: impl Fn(usize, usize) -> u8) -> Pixels {
        let mut rgb = Vec::new();
        for y in 0..height {
            for x in 0..width {
                rgb.extend([level(x, y); 3]);
            }
        }
        Pixels { width, height, rgb }
    }

    #[test]
    fn a_cell_over_whole_pixels_is_their_mean() {
        let pixels = grid(4, 2, |x, _| [0, 100, 200, 40][x]);
        let out = area_average(&pixels, (0, 0, 4, 2), 2, 1);
        assert_eq!(out, [50, 50, 50, 120, 120, 120]);
    }

    #[test]
    fn a_cell_over_a_part_of_a_pixel_weighs_it_by_its_overlap() {
        // Three pixels into two cells: each cell covers 1.5 pixels, so the middle one is shared.
        let pixels = grid(3, 1, |x, _| [0, 90, 240][x]);
        let out = area_average(&pixels, (0, 0, 3, 1), 2, 1);
        assert_eq!(out, [30, 30, 30, 190, 190, 190]); // (0 + 45) / 1.5 and (45 + 240) / 1.5
    }

    #[test]
    fn more_cells_than_pixels_repeat_the_pixel_they_lie_in() {
        let pixels = grid(2, 1, |x, _| [10, 250][x]);
        let out = area_average(&pixels, (0, 0, 2, 1), 4, 1);
        assert_eq!(out, [10, 10, 10, 10, 10, 10, 250, 250, 250, 250, 250, 250]);
    }

    #[test]
    fn the_part_is_cut_out_before_it_is_averaged() {
        let pixels = grid(4, 4, |x, y| if x >= 2 && y >= 2 { 200 } else { 0 });
        let out = area_average(&pixels, (2, 2, 4, 4), 1, 1);
        assert_eq!(out, [200, 200, 200]);
    }

    #[test]
    fn the_rect_rounds_halves_to_even_and_keeps_one_pixel_inside_the_file() {
        let region = |left, right| Region {
            file: "a.jpg".to_owned(),
            left,
            top: 0.0,
            right,
            bottom: 1.0,
            cols: 1,
            rows: 1,
        };
        assert_eq!(pixel_rect(&region(0.25, 0.75), 10, 4), (2, 0, 8, 4)); // 2.5 -> 2, 7.5 -> 8
        assert_eq!(pixel_rect(&region(0.5, 0.5), 10, 4), (5, 0, 6, 4)); // never empty
        assert_eq!(pixel_rect(&region(1.0, 1.0), 10, 4), (9, 0, 10, 4)); // never outside
    }

    #[test]
    fn white_is_one_black_is_zero_and_green_outweighs_red_and_blue() {
        let table = linear_table();
        let got = luminances(&[255, 255, 255, 0, 0, 0, 0, 255, 0, 255, 0, 0], &table);
        assert!((got[0] - 1.0).abs() < 1e-12);
        assert_eq!(got[1], 0.0);
        assert!((got[2] - GREEN).abs() < 1e-12);
        assert!((got[3] - RED).abs() < 1e-12);
    }
}
