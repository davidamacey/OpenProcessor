//! The product's cleaning of a text before its tokenizer (`clean_text` of `src/utils/cache.py`):
//! `html.unescape(html.unescape(ftfy.fix_text(text))).strip()`.
//!
//! The steps of `fix_text` are those of ftfy 6.3.1 with its default settings, in its order, ported from
//! `ftfy/__init__.py`, `ftfy/fixes.py` and `ftfy/chardata.py` (Apache-2.0, Copyright 2023 Robyn Speer;
//! `ATTRIBUTION.md`). One step is left out: the repair of a broken encoding (`fix_encoding`, mojibake).
//! `html.unescape` is Python's: the HTML5 rules for text.

use std::borrow::Cow;

use htmlize::ENTITIES;
use regex::{Captures, Regex};
use unicode_normalization::UnicodeNormalization;

/// The patterns of the cleaning, compiled once.
pub(super) struct Cleaner {
    /// ftfy's `HTML_ENTITY_RE`: only a reference that ends in `;`.
    entity: Regex,
    /// Python's `html._charref`: what `html.unescape` takes for a reference.
    reference: Regex,
    /// ftfy's `ANSI_RE`.
    terminal_escape: Regex,
}

impl Cleaner {
    pub(super) fn new() -> Result<Self, regex::Error> {
        Ok(Self {
            entity: Regex::new("&#?[0-9A-Za-z]{1,24};")?,
            reference: Regex::new(r"&(?:#[0-9]+;?|#[xX][0-9a-fA-F]+;?|[^\t\n\f <&#;]{1,32};?)")?,
            terminal_escape: Regex::new(r"\x1b\[(?:\d|;)*[a-zA-Z]")?,
        })
    }

    pub(super) fn clean(&self, text: &str) -> String {
        let fixed = self.fix_text(text);
        self.unescape(&self.unescape(&fixed)).trim().to_owned()
    }

    /// ftfy's `fix_text`: line by line. From the first line that holds a `<` on, it takes the text for
    /// HTML and leaves its references alone.
    fn fix_text(&self, text: &str) -> String {
        let mut unescape = true;
        text.split_inclusive('\n')
            .map(|line| {
                unescape &= !line.contains('<');
                self.fix_line(line, unescape)
            })
            .collect()
    }

    /// The steps of ftfy's `fix_and_explain`, again until a round changes nothing. Its step for
    /// surrogates has nothing to do here: a `str` holds none.
    fn fix_line(&self, line: &str, unescape: bool) -> String {
        let mut text = line.to_owned();
        loop {
            let resolved = if unescape {
                self.entity
                    .replace_all(&text, |found: &Captures<'_>| self.complete(&found[0]))
            } else {
                Cow::Borrowed(text.as_str())
            };
            let fixed = rewrite(&resolved, c1_control);
            let fixed = rewrite(&fixed, latin_ligature);
            let fixed = rewrite(&fixed, character_width);
            let fixed = rewrite(&fixed, straight_quote);
            // U+0085, the fifth line break of ftfy's list, is an ellipsis since the first of these steps.
            let fixed = fixed
                .replace("\r\n", "\n")
                .replace(['\r', '\u{2028}', '\u{2029}'], "\n");
            let fixed = self.terminal_escape.replace_all(&fixed, "");
            let fixed: String = fixed.chars().filter(|&c| !is_removed(c)).nfc().collect();
            if fixed == text {
                return text;
            }
            text = fixed;
        }
    }

    /// ftfy's `unescape_html` for one reference that ends in `;`.
    fn complete(&self, found: &str) -> String {
        if let Some(character) = named(found.as_bytes()) {
            return character.to_owned();
        }
        if found.starts_with("&#") {
            // A number that Python reads only in part, or that stands for `;`, stays as written.
            let resolved = self.unescape(found);
            return if resolved.contains(';') {
                found.to_owned()
            } else {
                resolved.into_owned()
            };
        }
        // A name all in capitals that HTML does not know (`&EACUTE;`) is the capital of the small one.
        match named(found.to_ascii_lowercase().as_bytes()) {
            Some(character)
                if !found.bytes().any(|b| b.is_ascii_lowercase())
                    && self.unescape(found) == found =>
            {
                character.to_uppercase()
            }
            _ => found.to_owned(),
        }
    }

    /// Python's `html.unescape`.
    fn unescape<'t>(&self, text: &'t str) -> Cow<'t, str> {
        self.reference
            .replace_all(text, |found: &Captures<'_>| replacement(&found[0]))
    }
}

/// What `html.unescape` puts in the place of one reference.
fn replacement(found: &str) -> String {
    match found.strip_prefix("&#") {
        Some(number) => numbered(number.trim_end_matches(';')),
        None => by_name(found),
    }
}

/// The character of a numeric reference; HTML5 reads some numbers as others and drops some.
fn numbered(number: &str) -> String {
    let (digits, radix) = match number.strip_prefix(['x', 'X']) {
        Some(hex) => (hex, 16),
        None => (number, 10),
    };
    // A number too large for `u32` is past the last character all the same.
    match u32::from_str_radix(digits, radix).unwrap_or(u32::MAX) {
        0 => char::REPLACEMENT_CHARACTER.to_string(),
        0x0d => "\r".to_owned(),
        value @ 0x80..=0x9f => windows_1252(value as u8),
        0x01..=0x08 | 0x0b | 0x0e..=0x1f | 0x7f | 0xfdd0..=0xfdef => String::new(),
        value if value <= 0x10_ffff && value & 0xfffe == 0xfffe => String::new(),
        // Surrogates and numbers past the last character are no `char`.
        value => char::from_u32(value)
            .unwrap_or(char::REPLACEMENT_CHARACTER)
            .to_string(),
    }
}

/// A named reference: the whole name, else the longest name of two characters or more that begins it
/// (`&copy2026` is `©2026`), else as written.
fn by_name(found: &str) -> String {
    (3..=found.len())
        .rev()
        .find_map(|end| Some((named(&found.as_bytes()[..end])?, &found[end..])))
        .map_or_else(
            || found.to_owned(),
            |(character, rest)| format!("{character}{rest}"),
        )
}

/// What HTML5 has for a reference written with its `&`, and its `;` where the name needs one.
fn named(reference: &[u8]) -> Option<&'static str> {
    ENTITIES
        .get(reference)
        .and_then(|characters| std::str::from_utf8(characters).ok())
}

/// The character Windows-1252 has for a byte from 0x80 to 0x9F, which HTML and ftfy read a C1 control
/// as. The five bytes it leaves free stay the control.
fn windows_1252(byte: u8) -> String {
    encoding_rs::WINDOWS_1252
        .decode_without_bom_handling(&[byte])
        .0
        .into_owned()
}

fn rewrite(text: &str, step: impl Fn(char, &mut String)) -> String {
    let mut out = String::with_capacity(text.len());
    for c in text.chars() {
        step(c, &mut out);
    }
    out
}

/// ftfy's `fix_c1_controls`.
fn c1_control(c: char, out: &mut String) {
    match c {
        '\u{80}'..='\u{9f}' => out.push_str(&windows_1252(c as u8)),
        _ => out.push(c),
    }
}

/// ftfy's `fix_latin_ligatures`: its table `LIGATURES`.
fn latin_ligature(c: char, out: &mut String) {
    out.push_str(match c {
        'Ĳ' => "IJ",
        'ĳ' => "ij",
        'ŉ' => "ʼn",
        'Ǳ' => "DZ",
        'ǲ' => "Dz",
        'ǳ' => "dz",
        'Ǆ' => "DŽ",
        'ǅ' => "Dž",
        'ǆ' => "dž",
        'Ǉ' => "LJ",
        'ǈ' => "Lj",
        'ǉ' => "lj",
        'Ǌ' => "NJ",
        'ǋ' => "Nj",
        'ǌ' => "nj",
        'ﬀ' => "ff",
        'ﬁ' => "fi",
        'ﬂ' => "fl",
        'ﬃ' => "ffi",
        'ﬄ' => "ffl",
        'ﬅ' => "ſt",
        'ﬆ' => "st",
        _ => return out.push(c),
    });
}

/// ftfy's `fix_character_width`: the ideographic space, and the compatibility form of every half-width
/// and full-width character.
fn character_width(c: char, out: &mut String) {
    match c {
        '\u{3000}' => out.push(' '),
        '\u{ff01}'..='\u{ffef}' => out.extend(std::iter::once(c).nfkc()),
        _ => out.push(c),
    }
}

/// ftfy's `uncurl_quotes`.
fn straight_quote(c: char, out: &mut String) {
    out.push(match c {
        '\u{2bc}' | '\u{2018}'..='\u{201b}' => '\'',
        '\u{201c}'..='\u{201f}' => '"',
        _ => c,
    });
}

/// ftfy's `remove_control_chars`: its table `CONTROL_CHARS`.
fn is_removed(c: char) -> bool {
    matches!(
        c,
        '\0'..='\u{8}'
            | '\u{b}'
            | '\u{e}'..='\u{1f}'
            | '\u{7f}'
            | '\u{206a}'..='\u{206f}'
            | '\u{feff}'
            | '\u{fff9}'..='\u{fffc}'
    )
}
