//! Text: the three fonts, widths from the shaper krilla uses (rustybuzz 0.20.1, `shape` advances over
//! `units_per_em`), wrapping, shrinking to `min_size_pt`, the ellipsis, and the glyph check.
//!
//! The wrap works in font units, so a size change only moves the limit: each word is shaped once.

use std::fs;
use std::path::Path;
use std::sync::Arc;

use krilla::text::Font as KrillaFont;
use rustybuzz::{Face, UnicodeBuffer};

use crate::document::Font;
use crate::report::{ErrorCode, PrintError};

/// Distance between baselines, in ems.
pub const LINE_PITCH_EM: f32 = 1.25;
/// Size steps tried between `size_pt` and `min_size_pt`.
const SIZE_STEP_PT: f32 = 0.25;
const ELLIPSIS: char = '\u{2026}';

/// The file each font name is read from, inside the fonts folder.
#[must_use]
pub fn font_file(font: Font) -> &'static str {
    match font {
        Font::Sans => "NotoSans-Regular.ttf",
        Font::SansBold => "NotoSans-Bold.ttf",
        Font::Serif => "NotoSerif-Regular.ttf",
    }
}

const FONTS: [Font; 3] = [Font::Sans, Font::SansBold, Font::Serif];

/// The bytes of the three font files.
pub struct FontFiles {
    files: [Arc<Vec<u8>>; 3],
}

impl FontFiles {
    /// Reads the three font files from `dir`.
    ///
    /// # Errors
    /// `font_missing` for a file that cannot be read, `font_invalid` for one that is not a font.
    pub fn load(dir: &Path) -> Result<Self, PrintError> {
        let read = |font: Font| {
            let name = font_file(font);
            fs::read(dir.join(name)).map(Arc::new).map_err(|err| {
                PrintError::new(
                    ErrorCode::FontMissing,
                    format!("cannot read the font: {err}"),
                )
                .file(name)
            })
        };
        Ok(Self {
            files: [read(FONTS[0])?, read(FONTS[1])?, read(FONTS[2])?],
        })
    }

    /// Opens every font for shaping and for krilla.
    ///
    /// # Errors
    /// `font_invalid` when a file is not a font either library reads.
    pub fn typefaces(&self) -> Result<Typefaces<'_>, PrintError> {
        let open = |index: usize| Typeface::open(FONTS[index], &self.files[index]);
        Ok(Typefaces {
            faces: [open(0)?, open(1)?, open(2)?],
        })
    }
}

/// One font opened for measuring (rustybuzz) and for drawing (krilla).
pub struct Typeface<'a> {
    face: Face<'a>,
    /// The font handed to krilla's `draw_text`.
    pub krilla: KrillaFont,
    units_per_em: f32,
    ascent_em: f32,
    descent_em: f32,
}

impl<'a> Typeface<'a> {
    fn open(font: Font, bytes: &'a Arc<Vec<u8>>) -> Result<Self, PrintError> {
        let invalid = || {
            PrintError::new(ErrorCode::FontInvalid, "the file is not a font").file(font_file(font))
        };
        let face = Face::from_slice(bytes, 0).ok_or_else(invalid)?;
        let krilla = KrillaFont::new(Arc::clone(bytes).into(), 0).ok_or_else(invalid)?;
        let units_per_em = f32::from(u16::try_from(face.units_per_em()).map_err(|_| invalid())?);
        let ascent_em = f32::from(face.ascender()) / units_per_em;
        let descent_em = -f32::from(face.descender()) / units_per_em;
        Ok(Self {
            face,
            krilla,
            units_per_em,
            ascent_em,
            descent_em,
        })
    }

    /// Distance from the top of the box to the first baseline at `size_pt`.
    #[must_use]
    pub fn ascent_pt(&self, size_pt: f32) -> f32 {
        self.ascent_em * size_pt
    }

    fn advance_units(&self, text: &str) -> f32 {
        let mut buffer = UnicodeBuffer::new();
        buffer.push_str(text);
        let shaped = rustybuzz::shape(&self.face, &[], buffer);
        shaped
            .glyph_positions()
            .iter()
            .map(|glyph| glyph.x_advance as f32)
            .sum()
    }

    /// Width of `text` shaped at `size_pt`.
    #[must_use]
    pub fn width_pt(&self, text: &str, size_pt: f32) -> f32 {
        self.advance_units(text) * size_pt / self.units_per_em
    }

    /// Height of `lines` stacked at `size_pt`: ascent of the first, pitch between, descent of the last.
    fn block_height_pt(&self, lines: usize, size_pt: f32) -> f32 {
        let one = (self.ascent_em + self.descent_em) * size_pt;
        one + lines.saturating_sub(1) as f32 * LINE_PITCH_EM * size_pt
    }

    /// How many lines fit in `height_pt` at `size_pt`.
    fn capacity(&self, height_pt: f32, size_pt: f32) -> usize {
        let one = self.block_height_pt(1, size_pt);
        if height_pt < one {
            return 0;
        }
        ((height_pt - one) / (LINE_PITCH_EM * size_pt)).floor() as usize + 1
    }

    /// Splits `text` into what the font can draw and the characters it has no glyph for (each once).
    #[must_use]
    pub fn split_unprintable(&self, text: &str) -> (String, String) {
        let mut printable = String::with_capacity(text.len());
        let mut missing = String::new();
        for ch in text.chars() {
            if ch.is_whitespace() || self.face.glyph_index(ch).is_some() {
                printable.push(ch);
            } else if !missing.contains(ch) {
                missing.push(ch);
            }
        }
        (printable, missing)
    }
}

/// The three fonts, indexed by [`Font`].
pub struct Typefaces<'a> {
    faces: [Typeface<'a>; 3],
}

impl<'a> Typefaces<'a> {
    /// The opened font of a name.
    #[must_use]
    pub fn get(&self, font: Font) -> &Typeface<'a> {
        match font {
            Font::Sans => &self.faces[0],
            Font::SansBold => &self.faces[1],
            Font::Serif => &self.faces[2],
        }
    }
}

/// A text set into its box.
#[derive(Debug, Clone, PartialEq)]
pub struct Laid {
    /// The lines to draw, top to bottom.
    pub lines: Vec<String>,
    /// The size they are set at.
    pub size_pt: f32,
    /// `Some((kept, total))` when the text was cut with an ellipsis: characters of the lines kept before it.
    pub cut: Option<(usize, usize)>,
}

struct Word<'t> {
    text: &'t str,
    units: f32,
}

/// Sets `text` into a box: at `size_pt` when it fits, else smaller in steps down to `min_pt`, else cut with
/// an ellipsis at `min_pt`. A box too small for one line gets one.
#[must_use]
pub fn fit(
    face: &Typeface<'_>,
    text: &str,
    box_w_pt: f32,
    box_h_pt: f32,
    size_pt: f32,
    min_pt: f32,
) -> Laid {
    let paragraphs: Vec<Vec<Word<'_>>> = text
        .split('\n')
        .map(|paragraph| {
            paragraph
                .split_whitespace()
                .map(|word| Word {
                    text: word,
                    units: face.advance_units(word),
                })
                .collect()
        })
        .collect();
    let space = face.advance_units(" ");
    let lines_at = |size: f32| {
        wrap(
            face,
            &paragraphs,
            space,
            box_w_pt * face.units_per_em / size,
        )
    };
    let fits = |size: f32, lines: &[String]| lines.len() <= face.capacity(box_h_pt, size);

    let first = lines_at(size_pt);
    if fits(size_pt, &first) {
        return Laid {
            lines: first,
            size_pt,
            cut: None,
        };
    }
    let steps = ((size_pt - min_pt) / SIZE_STEP_PT).ceil().max(0.0) as usize;
    let size_at = |step: usize| (size_pt - step as f32 * SIZE_STEP_PT).max(min_pt);
    let smallest = lines_at(min_pt);
    if !fits(min_pt, &smallest) {
        return cut(face, smallest, box_w_pt, box_h_pt, min_pt, text);
    }
    // The largest step count that still fits is found by bisection: a smaller size never needs more lines.
    let (mut fits_at, mut over) = (steps, 0);
    while fits_at - over > 1 {
        let middle = (fits_at + over) / 2;
        if fits(size_at(middle), &lines_at(size_at(middle))) {
            fits_at = middle;
        } else {
            over = middle;
        }
    }
    let size = size_at(fits_at);
    Laid {
        lines: lines_at(size),
        size_pt: size,
        cut: None,
    }
}

fn wrap(face: &Typeface<'_>, paragraphs: &[Vec<Word<'_>>], space: f32, limit: f32) -> Vec<String> {
    let mut lines = Vec::new();
    for words in paragraphs {
        let mut line = String::new();
        let mut used = 0.0;
        for word in words {
            if word.units > limit {
                if !line.is_empty() {
                    lines.push(std::mem::take(&mut line));
                }
                let mut pieces = break_word(face, word.text, limit);
                line = pieces.pop().unwrap_or_default();
                used = face.advance_units(&line);
                lines.extend(pieces);
                continue;
            }
            let needed = if line.is_empty() {
                word.units
            } else {
                used + space + word.units
            };
            if needed <= limit {
                if !line.is_empty() {
                    line.push(' ');
                }
                line.push_str(word.text);
                used = needed;
            } else {
                lines.push(std::mem::replace(&mut line, word.text.to_owned()));
                used = word.units;
            }
        }
        lines.push(line);
    }
    lines
}

/// A word wider than the box, broken after as many characters as fit.
fn break_word(face: &Typeface<'_>, word: &str, limit: f32) -> Vec<String> {
    let mut pieces = Vec::new();
    let mut piece = String::new();
    for ch in word.chars() {
        piece.push(ch);
        if piece.chars().count() > 1 && face.advance_units(&piece) > limit {
            piece.pop();
            pieces.push(std::mem::replace(&mut piece, ch.to_string()));
        }
    }
    pieces.push(piece);
    pieces
}

fn cut(
    face: &Typeface<'_>,
    lines: Vec<String>,
    box_w_pt: f32,
    box_h_pt: f32,
    size_pt: f32,
    text: &str,
) -> Laid {
    let keep = face.capacity(box_h_pt, size_pt).max(1);
    let mut kept: Vec<String> = lines.into_iter().take(keep).collect();
    let kept_chars = kept.iter().map(|line| line.chars().count()).sum::<usize>();
    if let Some(last) = kept.last_mut() {
        let mut shown = last.trim_end().to_owned();
        while !shown.is_empty() && face.width_pt(&format!("{shown}{ELLIPSIS}"), size_pt) > box_w_pt
        {
            shown.pop();
        }
        *last = format!("{}{ELLIPSIS}", shown.trim_end());
    }
    Laid {
        lines: kept,
        size_pt,
        cut: Some((kept_chars, text.chars().count())),
    }
}
