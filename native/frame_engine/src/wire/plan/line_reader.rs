//! The `ocr` branch's optional one-line reader on the plan wire: its spec and the parser that
//! holds it to the bounds of `src/domain/frame_engine_line_reader.py` (the plan cases pin both).

use serde::Serialize;

use super::{Json, Parsed, as_object, bad, int, need, string};

/// A one-line reader of the `ocr` branch: the whole picture is one line, stretched to
/// `width x height` as uint8 RGB planes (input `x`), read in one call of `model` and decoded from
/// its per-slot `indices` and `scores`: slot `i` is `alphabet[indices[i]]`, `pad_char` marks an
/// empty slot.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct LineReaderSpec {
    /// The model server's name of the reader.
    pub model: String,
    /// The input's height in pixels.
    pub height: u32,
    /// The input's width in pixels.
    pub width: u32,
    /// The characters the slots' classes index, each once.
    pub alphabet: String,
    /// The alphabet character that marks an empty slot.
    pub pad_char: char,
}

const LINE_READER_FIELDS: [&str; 5] = ["model", "height", "width", "alphabet", "pad_char"];
const LINE_READER_SIDES: (i64, i64) = (8, 512);
const LINE_READER_ALPHABET_LEN: (usize, usize) = (2, 256);

pub(super) fn parse(raw: &Json) -> Parsed<LineReaderSpec> {
    let r = as_object(raw, "ocr.line_reader", &LINE_READER_FIELDS)?;
    let alphabet = string(
        need(r, "alphabet", "ocr.line_reader.alphabet")?,
        "ocr.line_reader.alphabet",
        None,
    )?;
    let pad = string(
        need(r, "pad_char", "ocr.line_reader.pad_char")?,
        "ocr.line_reader.pad_char",
        None,
    )?;
    let mut sorted: Vec<char> = alphabet.chars().collect();
    let count = sorted.len();
    sorted.sort_unstable();
    sorted.dedup();
    if count < LINE_READER_ALPHABET_LEN.0
        || count > LINE_READER_ALPHABET_LEN.1
        || sorted.len() != count
    {
        return Err(bad("ocr.line_reader.alphabet"));
    }
    let mut pad_chars = pad.chars();
    let pad_char = match (pad_chars.next(), pad_chars.next()) {
        (Some(c), None) if alphabet.contains(c) => c,
        _ => return Err(bad("ocr.line_reader.pad_char")),
    };
    let (lo, hi) = LINE_READER_SIDES;
    Ok(LineReaderSpec {
        model: string(
            need(r, "model", "ocr.line_reader.model")?,
            "ocr.line_reader.model",
            None,
        )?,
        height: int(
            need(r, "height", "ocr.line_reader.height")?,
            "ocr.line_reader.height",
            lo,
            hi,
        )?,
        width: int(
            need(r, "width", "ocr.line_reader.width")?,
            "ocr.line_reader.width",
            lo,
            hi,
        )?,
        alphabet,
        pad_char,
    })
}
