//! The JSON reader of the engine files, as strict as `export/trt/engine_key.py` `loads_strict`
//! (plan 09 section 4.3): a duplicate key, `NaN` or an infinity (the literals Python's `json` takes,
//! and a number too large for a double) are refused with the normative words of the golden files,
//! and an integer stays apart from a number with a fraction or an exponent, so `1.0` is never taken
//! for `1`. `serde_json` keeps the last of two equal keys and cannot read `NaN`, so the reader is
//! written out here; its grammar is RFC 8259's plus Python's three non-finite literals.
//!
//! The canonical text the key digest is taken over is written here too: keys sorted, no white
//! space, ASCII only (Python `json.dumps(sort_keys=True, separators=(',', ':'), ensure_ascii=True)`).
//!
//! Docs read: RFC 8259 sections 2 to 7; Python 3.13 `json` (`object_pairs_hook`, `parse_constant`,
//! `parse_float`, the scanner's number pattern `-?(?:0|[1-9][0-9]*)(\.[0-9]+)?([eE][-+]?[0-9]+)?`).

use std::fmt::Write as _;

/// The deepest nesting read; Python stops at its recursion limit, which is a refusal too.
const MAX_DEPTH: usize = 128;

/// A JSON value with its keys in document order.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum Json {
    /// `null`.
    Null,
    /// `true` or `false`.
    Bool(bool),
    /// A number written without a fraction or an exponent.
    Int(i64),
    /// An integer outside `i64`: refused wherever a field takes a whole number.
    WideInt,
    /// A finite number written with a fraction or an exponent.
    Float(f64),
    /// `NaN`, `Infinity`, `-Infinity`, or a number too large for a double.
    NonFinite,
    /// A string.
    Str(String),
    /// An array.
    Array(Vec<Self>),
    /// An object, keys in document order and distinct.
    Object(Vec<(String, Self)>),
}

/// A path of the document as the refusals name it: dotted names, `[i]` for an index, `$` for the
/// document.
pub(crate) fn child(path: &str, name: &str) -> String {
    if path.is_empty() {
        name.to_owned()
    } else {
        format!("{path}.{name}")
    }
}

/// The path of item `index` under `path`.
pub(crate) fn item(path: &str, index: usize) -> String {
    format!("{path}[{index}]")
}

/// The path as written in a refusal.
pub(crate) fn shown(path: &str) -> &str {
    if path.is_empty() { "$" } else { path }
}

/// `text` as a document, or the refusal text: `not JSON`, `duplicate key <k>`, `non-finite number at
/// <path>`.
///
/// # Errors
///
/// The text of the refusal.
pub(crate) fn parse(text: &str) -> Result<Json, String> {
    let mut reader = Reader {
        bytes: text.as_bytes(),
        at: 0,
    };
    reader.space();
    let value = reader.value(0)?;
    reader.space();
    if reader.at != reader.bytes.len() {
        return Err(NOT_JSON.to_owned());
    }
    if let Some(path) = first_non_finite(&value, "") {
        return Err(format!("non-finite number at {}", shown(&path)));
    }
    Ok(value)
}

const NOT_JSON: &str = "not JSON";

fn not_json<T>() -> Result<T, String> {
    Err(NOT_JSON.to_owned())
}

struct Reader<'a> {
    bytes: &'a [u8],
    at: usize,
}

impl Reader<'_> {
    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.at).copied()
    }

    fn space(&mut self) {
        while matches!(self.peek(), Some(b' ' | b'\t' | b'\n' | b'\r')) {
            self.at += 1;
        }
    }

    fn word(&mut self, word: &str) -> bool {
        if self.bytes[self.at..].starts_with(word.as_bytes()) {
            self.at += word.len();
            true
        } else {
            false
        }
    }

    fn value(&mut self, depth: usize) -> Result<Json, String> {
        if depth > MAX_DEPTH {
            return not_json();
        }
        match self.peek() {
            Some(b'{') => self.object(depth),
            Some(b'[') => self.array(depth),
            Some(b'"') => self.string().map(Json::Str),
            _ if self.word("true") => Ok(Json::Bool(true)),
            _ if self.word("false") => Ok(Json::Bool(false)),
            _ if self.word("null") => Ok(Json::Null),
            _ if self.word("NaN") || self.word("Infinity") || self.word("-Infinity") => {
                Ok(Json::NonFinite)
            }
            Some(b'-' | b'0'..=b'9') => self.number(),
            _ => not_json(),
        }
    }

    fn object(&mut self, depth: usize) -> Result<Json, String> {
        self.at += 1;
        let mut fields: Vec<(String, Json)> = Vec::new();
        self.space();
        if self.peek() == Some(b'}') {
            self.at += 1;
            return Ok(Json::Object(fields));
        }
        loop {
            self.space();
            if self.peek() != Some(b'"') {
                return not_json();
            }
            let key = self.string()?;
            self.space();
            if self.peek() != Some(b':') {
                return not_json();
            }
            self.at += 1;
            self.space();
            let value = self.value(depth + 1)?;
            fields.push((key, value));
            self.space();
            match self.peek() {
                Some(b',') => self.at += 1,
                Some(b'}') => break,
                _ => return not_json(),
            }
        }
        self.at += 1;
        // Python's hook sees the object when it closes, its pairs in order.
        for (i, (key, _)) in fields.iter().enumerate() {
            if fields[..i].iter().any(|(k, _)| k == key) {
                return Err(format!("duplicate key {key}"));
            }
        }
        Ok(Json::Object(fields))
    }

    fn array(&mut self, depth: usize) -> Result<Json, String> {
        self.at += 1;
        let mut items = Vec::new();
        self.space();
        if self.peek() == Some(b']') {
            self.at += 1;
            return Ok(Json::Array(items));
        }
        loop {
            self.space();
            items.push(self.value(depth + 1)?);
            self.space();
            match self.peek() {
                Some(b',') => self.at += 1,
                Some(b']') => break,
                _ => return not_json(),
            }
        }
        self.at += 1;
        Ok(Json::Array(items))
    }

    fn digits(&mut self) -> usize {
        let start = self.at;
        while matches!(self.peek(), Some(b'0'..=b'9')) {
            self.at += 1;
        }
        self.at - start
    }

    fn number(&mut self) -> Result<Json, String> {
        let start = self.at;
        if self.peek() == Some(b'-') {
            self.at += 1;
        }
        let first = self.peek();
        let whole = self.digits();
        if whole == 0 || (first == Some(b'0') && whole > 1) {
            return not_json();
        }
        let mut integral = true;
        if self.peek() == Some(b'.') {
            self.at += 1;
            if self.digits() == 0 {
                return not_json();
            }
            integral = false;
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            self.at += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.at += 1;
            }
            if self.digits() == 0 {
                return not_json();
            }
            integral = false;
        }
        let text = std::str::from_utf8(&self.bytes[start..self.at]).map_err(|_| NOT_JSON)?;
        if integral {
            return Ok(text.parse::<i64>().map_or(Json::WideInt, Json::Int));
        }
        let value: f64 = text.parse().map_err(|_| NOT_JSON)?;
        Ok(if value.is_finite() {
            Json::Float(value)
        } else {
            Json::NonFinite
        })
    }

    fn hex4(&mut self) -> Result<u32, String> {
        let digits = self.bytes.get(self.at..self.at + 4).ok_or(NOT_JSON)?;
        let text = std::str::from_utf8(digits).map_err(|_| NOT_JSON)?;
        if !text.bytes().all(|b| b.is_ascii_hexdigit()) {
            return not_json();
        }
        self.at += 4;
        u32::from_str_radix(text, 16).map_err(|_| NOT_JSON.to_owned())
    }

    /// A `\u` escape, a surrogate pair joined; a lone surrogate is U+FFFD (Python keeps it as a
    /// lone code point, which no field of the schema accepts either).
    fn unicode(&mut self) -> Result<char, String> {
        let high = self.hex4()?;
        if (0xD800..0xDC00).contains(&high) && self.word("\\u") {
            let low = self.hex4()?;
            if (0xDC00..0xE000).contains(&low) {
                let joined = 0x1_0000 + ((high - 0xD800) << 10) + (low - 0xDC00);
                return Ok(char::from_u32(joined).unwrap_or('\u{FFFD}'));
            }
            return Ok('\u{FFFD}');
        }
        Ok(char::from_u32(high).unwrap_or('\u{FFFD}'))
    }

    fn string(&mut self) -> Result<String, String> {
        self.at += 1;
        let mut out = String::new();
        loop {
            let start = self.at;
            while let Some(b) = self.peek() {
                if b == b'"' || b == b'\\' || b < 0x20 {
                    break;
                }
                self.at += 1;
            }
            out.push_str(std::str::from_utf8(&self.bytes[start..self.at]).map_err(|_| NOT_JSON)?);
            match self.peek() {
                Some(b'"') => {
                    self.at += 1;
                    return Ok(out);
                }
                Some(b'\\') => {
                    self.at += 1;
                    let escaped = self.peek().ok_or(NOT_JSON)?;
                    self.at += 1;
                    out.push(match escaped {
                        b'"' => '"',
                        b'\\' => '\\',
                        b'/' => '/',
                        b'b' => '\u{8}',
                        b'f' => '\u{c}',
                        b'n' => '\n',
                        b'r' => '\r',
                        b't' => '\t',
                        b'u' => self.unicode()?,
                        _ => return not_json(),
                    });
                }
                // a raw control character (Python's `strict=True`) or the end of the text
                _ => return not_json(),
            }
        }
    }
}

/// The path of the first non-finite number in document order.
fn first_non_finite(value: &Json, path: &str) -> Option<String> {
    match value {
        Json::NonFinite => Some(path.to_owned()),
        Json::Array(items) => items
            .iter()
            .enumerate()
            .find_map(|(i, v)| first_non_finite(v, &item(path, i))),
        Json::Object(fields) => fields
            .iter()
            .find_map(|(k, v)| first_non_finite(v, &child(path, k))),
        _ => None,
    }
}

/// The canonical text of `value`: keys sorted, no white space, every character outside printable
/// ASCII escaped as `\uXXXX`. Numbers are integers (the schema's keyed fields have no other).
pub(crate) fn canonical(value: &Json) -> String {
    let mut out = String::new();
    write_canonical(value, &mut out);
    out
}

fn write_canonical(value: &Json, out: &mut String) {
    match value {
        // `WideInt` and `NonFinite` are never keyed: the schema refuses both before a key is taken
        Json::Null | Json::WideInt | Json::NonFinite => out.push_str("null"),
        Json::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        Json::Int(i) => {
            let _ = write!(out, "{i}");
        }
        Json::Float(f) => {
            let _ = write!(out, "{f:?}");
        }
        Json::Str(s) => write_string(s, out),
        Json::Array(items) => {
            out.push('[');
            for (i, v) in items.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                write_canonical(v, out);
            }
            out.push(']');
        }
        Json::Object(fields) => {
            let mut sorted: Vec<&(String, Json)> = fields.iter().collect();
            sorted.sort_by(|a, b| a.0.cmp(&b.0));
            out.push('{');
            for (i, (k, v)) in sorted.into_iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                write_string(k, out);
                out.push(':');
                write_canonical(v, out);
            }
            out.push('}');
        }
    }
}

/// A string as Python's `json.dumps(ensure_ascii=True)` writes it.
fn write_string(s: &str, out: &mut String) {
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{8}' => out.push_str("\\b"),
            '\u{c}' => out.push_str("\\f"),
            ' '..='~' => out.push(c),
            _ => {
                let mut units = [0u16; 2];
                for unit in c.encode_utf16(&mut units) {
                    let _ = write!(out, "\\u{unit:04x}");
                }
            }
        }
    }
    out.push('"');
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_refusals_name_what_python_names() {
        assert_eq!(parse("{no"), Err("not JSON".to_owned()));
        assert_eq!(parse(""), Err("not JSON".to_owned()));
        assert_eq!(parse("{\"a\": 01}"), Err("not JSON".to_owned()));
        assert_eq!(parse("{\"a\": \"x\ny\"}"), Err("not JSON".to_owned()));
        assert_eq!(
            parse("{\"a\": {\"b\": 1, \"b\": 2}, \"a\": 3}"),
            Err("duplicate key b".to_owned())
        );
        assert_eq!(
            parse("{\"a\": [1, {\"b\": NaN}]}"),
            Err("non-finite number at a[1].b".to_owned())
        );
        assert_eq!(
            parse("{\"a\": -Infinity}"),
            Err("non-finite number at a".to_owned())
        );
        assert_eq!(
            parse("{\"a\": 1e999}"),
            Err("non-finite number at a".to_owned())
        );
        assert_eq!(parse("NaN"), Err("non-finite number at $".to_owned()));
    }

    #[test]
    fn an_integer_is_not_a_float_and_strings_unescape() {
        assert_eq!(
            parse("[1, 1.0, 1e2, -0, 99999999999999999999, \"\\u00e9\\ud83d\\ude00\\\"\"]"),
            Ok(Json::Array(vec![
                Json::Int(1),
                Json::Float(1.0),
                Json::Float(100.0),
                Json::Int(0),
                Json::WideInt,
                Json::Str("\u{e9}\u{1F600}\"".to_owned()),
            ]))
        );
    }

    #[test]
    fn the_canonical_text_sorts_keys_and_escapes_as_python_does() {
        let value = parse("{\"b\": [true, null], \"a\": \"q\\\"\\\\\\u00e9\", \"A\": 2}")
            .expect("a document");
        assert_eq!(
            canonical(&value),
            "{\"A\":2,\"a\":\"q\\\"\\\\\\u00e9\",\"b\":[true,null]}"
        );
    }
}
