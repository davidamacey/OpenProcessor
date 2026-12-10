//! The input pin of `yolors bench --inputs`: real preprocessed photos, written by
//! `scripts/research/detector_speed/input_pin.py`, so the native arm and the `TensorRT` arm are fed
//! the same pixels.
//!
//! The file is the 8 bytes `OPPIN1\0\0`, a little-endian `u64` header length `n`, `n` bytes of JSON
//! (`shape` `[rows, 3, h, w]` and `dtype` `float32` are read; the rest is provenance) and the values
//! as little-endian `f32`, row-major. A value is a byte over 255, the form `TensorRT` reads; the
//! session takes the bytes, so each value is turned back into its byte and a value that is not one
//! is refused rather than rounded.

use std::path::Path;

const MAGIC: &[u8; 8] = b"OPPIN1\0\0";
/// The header is a few hundred bytes plus a line per source photo.
const MAX_HEADER: u64 = 1 << 20;
/// The file as a whole: 64 rows of 3x640x640 `f32` are 315 MB.
const MAX_FILE: u64 = 2 << 30;

/// Why an input file was refused.
#[derive(Debug, thiserror::Error)]
pub enum PinError {
    /// The file could not be read.
    #[error("--inputs {path}: {source}")]
    Read {
        /// The path asked for.
        path: String,
        /// The operating system's reason.
        source: std::io::Error,
    },
    /// The file is not a whole pin.
    #[error("--inputs {path}: {reason}")]
    Format {
        /// The path asked for.
        path: String,
        /// What is wrong with it.
        reason: String,
    },
    /// The pin is not the model's input.
    #[error("--inputs {path}: shape {got:?} does not match the model's input [rows, 3, {h}, {w}]")]
    Shape {
        /// The path asked for.
        path: String,
        /// The shape the header names.
        got: Vec<usize>,
        /// The model's input height.
        h: usize,
        /// The model's input width.
        w: usize,
    },
}

/// Preprocessed photos as the planar `uint8` rows the session takes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Pin {
    name: String,
    rows: usize,
    row_bytes: usize,
    bytes: Vec<u8>,
}

impl Pin {
    /// Reads `path` as the input of a model of `3 x h x w`.
    ///
    /// # Errors
    ///
    /// [`PinError`] for an unreadable or damaged file, a shape that is not `[rows, 3, h, w]` or a
    /// value that is not a byte over 255.
    pub fn read(path: &Path, (h, w): (usize, usize)) -> Result<Self, PinError> {
        let shown = path.display().to_string();
        let bad = |reason: String| PinError::Format {
            path: shown.clone(),
            reason,
        };
        let read_err = |source| PinError::Read {
            path: shown.clone(),
            source,
        };
        let size = std::fs::metadata(path).map_err(read_err)?.len();
        if size > MAX_FILE {
            return Err(bad(format!(
                "{size} bytes is past the {MAX_FILE} byte bound"
            )));
        }
        let blob = std::fs::read(path).map_err(read_err)?;
        let Some((magic, rest)) = blob.split_first_chunk::<8>() else {
            return Err(bad("not an OPPIN1 file (written by input_pin.py)".into()));
        };
        let Some((len, rest)) = rest.split_first_chunk::<8>() else {
            return Err(bad("not an OPPIN1 file (written by input_pin.py)".into()));
        };
        if magic != MAGIC {
            return Err(bad("not an OPPIN1 file (written by input_pin.py)".into()));
        }
        let head_len = u64::from_le_bytes(*len);
        if head_len > MAX_HEADER || head_len > rest.len() as u64 {
            return Err(bad(format!(
                "header length {head_len} is not inside the file"
            )));
        }
        let (head, body) = rest.split_at(head_len as usize);
        let header: serde_json::Value =
            serde_json::from_slice(head).map_err(|e| bad(format!("header: {e}")))?;
        if header["dtype"] != "float32" {
            return Err(bad(format!("dtype {} is not float32", header["dtype"])));
        }
        let shape: Vec<usize> = header["shape"]
            .as_array()
            .and_then(|a| {
                a.iter()
                    .map(|v| v.as_u64().and_then(|n| usize::try_from(n).ok()))
                    .collect()
            })
            .ok_or_else(|| bad("header has no shape of whole numbers".into()))?;
        let rows = match shape.as_slice() {
            &[rows, 3, sh, sw] if (sh, sw) == (h, w) && rows > 0 => rows,
            _ => {
                return Err(PinError::Shape {
                    path: shown,
                    got: shape,
                    h,
                    w,
                });
            }
        };
        let row_bytes = 3 * h * w;
        if body.len() != rows * row_bytes * 4 {
            return Err(bad(format!(
                "{} bytes of values, the shape needs {}",
                body.len(),
                rows * row_bytes * 4
            )));
        }
        let bytes = body
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| {
                let v = f32::from_le_bytes(*c);
                let level = (v * 255.0).round();
                if (v * 255.0 - level).abs() > 1e-3 || !(0.0..=255.0).contains(&level) {
                    return Err(bad(format!("value {v} is not a byte over 255")));
                }
                Ok(level as u8)
            })
            .collect::<Result<Vec<u8>, _>>()?;
        let name = path
            .file_name()
            .map_or_else(|| shown.clone(), |n| n.to_string_lossy().into_owned());
        Ok(Self {
            name,
            rows,
            row_bytes,
            bytes,
        })
    }

    /// The rows the file holds.
    #[must_use]
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// The first `batch` rows, then the file again from its first row when `batch` is more.
    #[must_use]
    pub fn batch(&self, batch: usize) -> Vec<u8> {
        (0..batch)
            .flat_map(|i| {
                let r = i % self.rows;
                self.bytes[r * self.row_bytes..(r + 1) * self.row_bytes]
                    .iter()
                    .copied()
            })
            .collect()
    }

    /// What a row of `batch` images says about its input: the file, its rows, and the repetition.
    #[must_use]
    pub fn label(&self, batch: usize) -> String {
        if batch > self.rows {
            format!("{}, {} rows repeated to {batch}", self.name, self.rows)
        } else {
            format!("{}, {} rows", self.name, self.rows)
        }
    }
}
