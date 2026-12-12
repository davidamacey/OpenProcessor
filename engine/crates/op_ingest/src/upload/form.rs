//! The pure rules of the form of the front's upload route
//! (`POST /curation/projects/{project}/ingest/upload`), ported from the Python route it replaced
//! and from `src/services/curation/upload_ingest.py`: which identifier a photo gets, which
//! extension it is judged by, and the per-photo refusals with their messages.

use std::collections::BTreeMap;

use serde_json::{Value, json};
use unicode_general_category::{GeneralCategory, get_general_category};

use super::refusal::Refusal;
use super::sink::FileChoice;

/// `ERROR_KIND_EMPTY` in `src/services/curation/ingest_models.py`.
pub const ERROR_KIND_EMPTY: &str = "empty";
/// `ERROR_KIND_UNSUPPORTED_TYPE` in `src/services/curation/ingest_models.py`.
pub const ERROR_KIND_UNSUPPORTED_TYPE: &str = "unsupported_type";

/// Python's `str.strip()` strips whitespace as `str.isspace` knows it: Unicode white space and
/// the four information separators.
fn is_python_space(c: char) -> bool {
    c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c)
}

/// Whether `raw` is what Python's route treats as no `image_paths` at all.
#[must_use]
pub fn is_blank(raw: &str) -> bool {
    raw.chars().all(is_python_space)
}

/// The identifiers of `image_paths`, one per photo (`_parse_upload_paths`).
///
/// # Errors
///
/// [`Refusal::PathsNotJson`] or [`Refusal::PathsNotList`], 422 with Python's messages.
pub fn parse_image_paths(raw: &str) -> Result<Vec<String>, Refusal> {
    let value: Value =
        serde_json::from_str(raw).map_err(|e| Refusal::PathsNotJson(e.to_string()))?;
    let Value::Array(items) = value else {
        return Err(Refusal::PathsNotList);
    };
    items
        .into_iter()
        .map(|item| match item {
            Value::String(s) if !s.is_empty() => Ok(s),
            _ => Err(Refusal::PathsNotList),
        })
        .collect()
}

/// The `stages` field of a curation upload (the stages this run skips), as the JSON object it
/// is. The receiver checks only that it is an object; the Python API owns the stage names and
/// answers 422 `processing_invalid` for one it does not know or may not turn on.
///
/// # Errors
///
/// [`Refusal::Validation`] (422, FastAPI's list shape) for text that is not a JSON object.
pub fn parse_stages(raw: &str) -> Result<Value, Refusal> {
    let invalid = |kind: &str, msg: String| {
        Refusal::Validation(vec![json!({
            "type": kind,
            "loc": ["body", "stages"],
            "msg": msg,
            "input": raw,
        })])
    };
    match serde_json::from_str::<Value>(raw) {
        Ok(value @ Value::Object(_)) => Ok(value),
        Ok(_) => Err(invalid("dict_type", "Input should be a JSON object".into())),
        Err(e) => Err(invalid("json_invalid", format!("Invalid JSON: {e}"))),
    }
}

/// The `stages_by_file` field of a curation upload: a JSON object from a file's 0-based send index
/// to `{"stages": {...}}` (the stages that photo skips, narrowing the request's `stages`) or
/// `{"video": {...}}` (the choice that video asks for, narrowing the library's video choice), or
/// both keys. Returns each file's [`FileChoice`]; a file whose entry is empty is left out. Like [`parse_stages`] it checks the shape only:
/// the Python API owns the stage names and answers 422 `processing_invalid` for one it does not
/// know or may not turn on.
///
/// # Errors
///
/// [`Refusal::Validation`] (422, FastAPI's list shape) for text that is not a JSON object, a key
/// that is not the canonical decimal index of one of the `files` files, a value that is not an
/// object, a key of a value other than `stages` and `video`, or a `stages` or `video` that is not an
/// object. Whether the file is a photo or a video is the Python API's to judge: it refuses a
/// `video` on a photo and a `stages` on a video.
pub fn parse_stages_by_file(
    raw: &str,
    files: usize,
) -> Result<BTreeMap<usize, FileChoice>, Refusal> {
    let invalid = |kind: &str, msg: String, key: Option<&str>| {
        let mut loc = vec![json!("body"), json!("stages_by_file")];
        loc.extend(key.map(|k| json!(k)));
        Refusal::Validation(vec![json!({
            "type": kind,
            "loc": loc,
            "msg": msg,
            "input": raw,
        })])
    };
    let object = match serde_json::from_str::<Value>(raw) {
        Ok(Value::Object(map)) => map,
        Ok(_) => {
            return Err(invalid(
                "dict_type",
                "Input should be a JSON object".into(),
                None,
            ));
        }
        Err(e) => return Err(invalid("json_invalid", format!("Invalid JSON: {e}"), None)),
    };
    let mut by_file = BTreeMap::new();
    for (key, entry) in object {
        let index = key
            .parse::<usize>()
            .ok()
            .filter(|index| index.to_string() == key)
            .ok_or_else(|| {
                invalid(
                    "int_parsing",
                    "A key should be the index of a file, as a whole number without a sign".into(),
                    Some(&key),
                )
            })?;
        if index >= files {
            return Err(invalid(
                "value_error",
                format!("No file has the index {index}: {files} files were sent"),
                Some(&key),
            ));
        }
        let Value::Object(entry) = entry else {
            return Err(invalid(
                "dict_type",
                "Input should be a JSON object".into(),
                Some(&key),
            ));
        };
        let mut choice = FileChoice::default();
        for (name, value) in entry {
            let slot = match name.as_str() {
                "stages" => &mut choice.stages,
                "video" => &mut choice.video,
                _ => {
                    return Err(invalid(
                        "extra_forbidden",
                        "Extra inputs are not permitted".into(),
                        Some(&key),
                    ));
                }
            };
            if !value.is_object() {
                return Err(invalid(
                    "dict_type",
                    "Input should be a JSON object".into(),
                    Some(&key),
                ));
            }
            *slot = Some(value);
        }
        if choice != FileChoice::default() {
            by_file.insert(index, choice);
        }
    }
    Ok(by_file)
}

/// The identifier of photo `index` when `image_paths` was not sent: its file name, or
/// `upload_<index>` when it has none.
#[must_use]
pub fn default_identifier(filename: Option<&str>, index: usize) -> String {
    match filename {
        Some(name) if !name.is_empty() => name.to_string(),
        _ => format!("upload_{index}"),
    }
}

/// `Path(candidate).suffix.lower()` for a POSIX path: the last component after `.` and empty
/// components are dropped, and a leading or trailing dot makes no suffix.
#[must_use]
pub fn path_suffix(candidate: &str) -> String {
    let name = candidate
        .split('/')
        .rfind(|part| !part.is_empty() && *part != ".")
        .unwrap_or("");
    match name.rfind('.') {
        Some(i) if i > 0 && i + 1 < name.len() => name[i..].to_lowercase(),
        _ => String::new(),
    }
}

/// The extension a photo is stored and judged by: the identifier's suffix, else the part's file
/// name's, else `.jpg` (`_upload_extension`).
#[must_use]
pub fn upload_extension(identifier: &str, filename: Option<&str>) -> String {
    [identifier, filename.unwrap_or("")]
        .into_iter()
        .map(path_suffix)
        .find(|suffix| !suffix.is_empty())
        .unwrap_or_else(|| ".jpg".to_string())
}

/// Whether `extension` is one of the accepted ones.
#[must_use]
pub fn is_accepted(extension: &str, accepted: &[String]) -> bool {
    accepted.iter().any(|a| a == extension)
}

/// The message of a photo refused for its extension.
#[must_use]
pub fn unsupported_message(extension: &str, accepted: &[String]) -> String {
    format!(
        "{} is not an accepted extension ({})",
        python_repr(extension),
        accepted.join(", ")
    )
}

/// Python's `repr` of a string, as `{ext!r}` writes it into the message.
#[must_use]
pub fn python_repr(text: &str) -> String {
    let quote = if text.contains('\'') && !text.contains('"') {
        '"'
    } else {
        '\''
    };
    let mut out = String::with_capacity(text.len() + 2);
    out.push(quote);
    for c in text.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '\t' => out.push_str("\\t"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            c if c == quote => {
                out.push('\\');
                out.push(c);
            }
            c if is_printable(c) => out.push(c),
            c => push_escape(&mut out, c),
        }
    }
    out.push(quote);
    out
}

/// `str.isprintable` for one character: not in the categories Cc, Cf, Cs, Co, Cn, Zl, Zp or Zs,
/// except the plain space.
fn is_printable(c: char) -> bool {
    c == ' '
        || !matches!(
            get_general_category(c),
            GeneralCategory::Control
                | GeneralCategory::Format
                | GeneralCategory::Surrogate
                | GeneralCategory::PrivateUse
                | GeneralCategory::Unassigned
                | GeneralCategory::LineSeparator
                | GeneralCategory::ParagraphSeparator
                | GeneralCategory::SpaceSeparator
        )
}

fn push_escape(out: &mut String, c: char) {
    let code = u32::from(c);
    let escaped = if code <= 0xff {
        format!("\\x{code:02x}")
    } else if code <= 0xffff {
        format!("\\u{code:04x}")
    } else {
        format!("\\U{code:08x}")
    };
    out.push_str(&escaped);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn suffix_follows_pathlib() {
        assert_eq!(path_suffix("a/b.JPG"), ".jpg");
        assert_eq!(path_suffix(".jpg"), "");
        assert_eq!(path_suffix("a."), "");
        assert_eq!(path_suffix("dir.gif/"), ".gif");
        assert_eq!(path_suffix("dir.gif/."), ".gif");
        assert_eq!(path_suffix("a.tar.gif"), ".gif");
        assert_eq!(path_suffix(".."), "");
        assert_eq!(path_suffix(""), "");
        assert_eq!(path_suffix("c:\\pics\\a.gif"), ".gif");
    }

    #[test]
    fn the_extension_falls_back_from_the_identifier_to_the_file_name_to_jpg() {
        assert_eq!(upload_extension("x/a.webp", Some("a.jpg")), ".webp");
        assert_eq!(upload_extension("x/a", Some("a.gif")), ".gif");
        assert_eq!(upload_extension("x/a", None), ".jpg");
    }

    #[test]
    fn repr_picks_quotes_and_escapes_like_python() {
        assert_eq!(python_repr(".gif"), "'.gif'");
        assert_eq!(python_repr(".j'pg"), "\".j'pg\"");
        assert_eq!(python_repr(".j'p\"g"), "'.j\\'p\"g'");
        assert_eq!(python_repr(".\u{1}"), "'.\\x01'");
        assert_eq!(python_repr(".\u{a0}x"), "'.\\xa0x'");
        assert_eq!(python_repr(".\u{e9}\u{4e2d}"), "'.\u{e9}\u{4e2d}'");
        assert_eq!(python_repr(".\u{1f600}"), "'.\u{1f600}'");
        assert_eq!(python_repr("\\"), "'\\\\'");
    }

    #[test]
    fn stages_must_be_a_json_object() {
        assert_eq!(
            parse_stages(r#"{"faces": false}"#).unwrap(),
            json!({"faces": false})
        );
        assert_eq!(parse_stages("{}").unwrap(), json!({}));
        for bad in ["[]", "true", "\"faces\"", "null", "{faces}", ""] {
            assert!(
                matches!(parse_stages(bad), Err(Refusal::Validation(_))),
                "{bad}"
            );
        }
    }

    #[test]
    fn blank_follows_python_strip() {
        assert!(is_blank(""));
        assert!(is_blank(" \t\n\u{2003}\u{1f}"));
        assert!(!is_blank(" a "));
    }
}
