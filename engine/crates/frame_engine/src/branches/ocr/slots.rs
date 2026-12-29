//! The `ocr` branch's one-line reader (`OcrSpec::line_reader`): the picture is one line, stretched
//! to the reader's input by the shared resampler and read in one call. The model answers, per
//! character slot, the best class (`indices`, INT32 `[1, slots]`) and its probability (`scores`,
//! FP32 `[1, slots]`); a slot whose class is the pad character is empty.
//!
//! The text is the kept slots in order; `ocr_scores` is the mean of their probabilities and
//! `ocr_char_min` the lowest (the definitions of run R7's script,
//! `scripts/research/plates/readers.py`, which drops the pad slots anywhere in the line).

use gpu_frame::OutputTensor;

use super::Settled;
use super::db::TextBox;
use crate::branches::{InputSpec, fp32_output, int32_output};
use crate::kernels::{Filter, Resample};
use crate::wire::plan::LineReaderSpec;

/// The reader's input tensor: uint8 RGB planes `[1, 3, height, width]`.
pub const READER_INPUT: &str = "x";
/// The best class per slot (INT32 `[1, slots]`).
pub const READER_INDICES: &str = "indices";
/// That class's probability (FP32 `[1, slots]`).
pub const READER_SCORES: &str = "scores";
/// The reader's outputs read back.
pub const READER_OUTPUTS: [&str; 2] = [READER_INDICES, READER_SCORES];

/// What the reader read: the kept characters and their probabilities' mean and lowest.
#[derive(Debug, Clone, PartialEq)]
pub struct LineRead {
    /// The kept slots' characters, in slot order.
    pub text: String,
    /// The mean probability of the kept slots (`ocr_scores`).
    pub mean: f32,
    /// The lowest probability of the kept slots (`ocr_char_min`).
    pub lowest: f32,
}

/// The reader's input for the frame rectangle `rect` (`x1, y1, x2, y2`, the last two exclusive; the
/// whole frame where the picture is one line), stretched to the reader's size with the plain triangle
/// filter (OpenCV `INTER_LINEAR`, what the reader's package resizes with), the planes in the frame's
/// order (RGB).
///
/// # Errors
/// A reader size past the address range.
pub fn read_canvas(
    reader: &LineReaderSpec,
    [x1, y1, x2, y2]: [i64; 4],
) -> Result<(InputSpec, Resample), String> {
    let (rw, rh) = (i64::from(reader.width), i64::from(reader.height));
    Ok((
        InputSpec {
            name: READER_INPUT,
            shape: [1, 3, rh, rw],
        },
        Resample {
            roi: [x1, y1, x2 - x1, y2 - y1],
            size: [rw, rh],
            window: [0, 0, rw, rh],
            dst_offset: 0,
            plane: rw * rh,
            row_stride: rw,
            filter: Filter::Bilinear,
        },
    ))
}

/// The corners of `rect` as the line's box (top-left, top-right, bottom-right, bottom-left), and
/// the score a line no detector scored has: 1.0.
///
/// # Errors
/// A frame side past `i32`.
pub fn line_box(rect: [i64; 4]) -> Result<TextBox, String> {
    let side = |v: i64| i32::try_from(v).map_err(|e| e.to_string());
    let (x1, y1, x2, y2) = (
        side(rect[0])?,
        side(rect[1])?,
        side(rect[2])?,
        side(rect[3])?,
    );
    Ok(TextBox {
        quad: [[x1, y1], [x2, y1], [x2, y2], [x1, y2]],
        score: 1.0,
    })
}

/// The reading of a reader's answer: `None` when every slot is empty.
///
/// # Errors
/// An answer without its outputs, of another shape than `[1, slots]` for both, or a class outside
/// the alphabet.
pub fn decode(
    answer: &[OutputTensor],
    reader: &LineReaderSpec,
) -> Result<Option<LineRead>, String> {
    let (shape, indices) = int32_output(answer, READER_INDICES)?;
    let (score_shape, scores) = fp32_output(answer, READER_SCORES)?;
    if shape.len() != 2 || shape.first() != Some(&1) || score_shape != shape {
        return Err(format!(
            "reader answer of shapes {shape:?} and {score_shape:?}, not [1, slots] twice"
        ));
    }
    let alphabet: Vec<char> = reader.alphabet.chars().collect();
    let mut text = String::new();
    let (mut sum, mut lowest, mut kept) = (0f32, f32::INFINITY, 0u32);
    for (&class, &p) in indices.iter().zip(&scores) {
        let c = usize::try_from(class)
            .ok()
            .and_then(|i| alphabet.get(i))
            .ok_or_else(|| {
                format!(
                    "reader class {class} is outside its {} characters",
                    alphabet.len()
                )
            })?;
        if *c == reader.pad_char {
            continue;
        }
        text.push(*c);
        sum += p;
        lowest = lowest.min(p);
        kept += 1;
    }
    Ok((kept > 0).then(|| LineRead {
        text,
        mean: sum / kept as f32,
        lowest,
    }))
}

/// The lines of a reader's answer about `rect`: one line with its corners and the reading,
/// or none when every slot is empty.
///
/// # Errors
/// What [`decode`] and [`line_box`] refuse.
pub fn settle_line(
    answer: &[OutputTensor],
    reader: &LineReaderSpec,
    rect: [i64; 4],
) -> Result<Settled, String> {
    Ok(match decode(answer, reader)? {
        Some(read) => Settled {
            boxes: vec![line_box(rect)?],
            overflow: 0,
            read: Some(read),
        },
        None => Settled::default(),
    })
}
