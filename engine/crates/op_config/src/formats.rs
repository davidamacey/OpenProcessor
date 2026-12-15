//! The one table of accepted file types, `examples/formats/accepted.tsv`, embedded at build time.
//!
//! The Python side reads the same file (`src/domain/accepted_formats.py`); every list of
//! extensions in this workspace (the upload receiver's default, the front's camera RAW types and
//! the picture types it decodes by content) is made from it, so a type is added by adding a row.
//! The Docker builds copy the file next to `engine/` (`docker/*/Dockerfile`).

use std::sync::LazyLock;

const TABLE: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../../examples/formats/accepted.tsv"
));
const HEADER: &str = "extension\tmedia_type\tkind\tdecoder\tnote";

/// What a type is for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    /// Decoded by the engine, by content.
    Photo,
    /// Listed by the library's media pass; never a photo.
    Video,
    /// A GPS track.
    Track,
    /// A sidecar that belongs to a photo.
    Member,
    /// A camera RAW candidate.
    Raw,
}

impl Kind {
    fn parse(word: &str) -> Option<Self> {
        Some(match word {
            "photo" => Self::Photo,
            "video" => Self::Video,
            "track" => Self::Track,
            "member" => Self::Member,
            "raw" => Self::Raw,
            _ => return None,
        })
    }
}

/// One row of the table.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Format {
    /// Lower case with its dot (`.avif`).
    pub extension: String,
    /// The IANA media type, `-` where none exists.
    pub media_type: String,
    /// What the type is for.
    pub kind: Kind,
    /// The library that reads the content.
    pub decoder: String,
}

/// Why a table text is refused; the message names the line.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TableError(pub String);

impl std::fmt::Display for TableError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for TableError {}

fn row(line_no: usize, line: &str) -> Result<Format, TableError> {
    let bad = |why: &str| TableError(format!("line {line_no}: {why}"));
    let cells: Vec<&str> = line.split('\t').collect();
    let [extension, media_type, kind, decoder, note] = cells[..] else {
        return Err(bad(&format!("{} columns, want 5", cells.len())));
    };
    let suffix = extension.strip_prefix('.').unwrap_or("");
    if suffix.is_empty()
        || !suffix
            .chars()
            .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit())
    {
        return Err(bad(&format!(
            "extension {extension:?} is not a lower-case suffix"
        )));
    }
    let kind = Kind::parse(kind).ok_or_else(|| bad(&format!("kind {kind:?} is unknown")))?;
    if media_type.is_empty() || decoder.is_empty() || note.is_empty() {
        return Err(bad("media_type, decoder and note may not be empty"));
    }
    Ok(Format {
        extension: extension.to_owned(),
        media_type: media_type.to_owned(),
        kind,
        decoder: decoder.to_owned(),
    })
}

/// The rows of a table text.
///
/// # Errors
///
/// A header other than the expected one, a malformed line, an extension listed twice or no rows.
pub fn parse(text: &str) -> Result<Vec<Format>, TableError> {
    let mut rows: Vec<Format> = Vec::new();
    let mut seen_header = false;
    for (index, line) in text.lines().enumerate() {
        let line_no = index + 1;
        if line.trim().is_empty() || line.starts_with('#') {
            continue;
        }
        if !seen_header {
            if line != HEADER {
                return Err(TableError(format!(
                    "line {line_no}: header must be {HEADER:?}"
                )));
            }
            seen_header = true;
            continue;
        }
        let parsed = row(line_no, line)?;
        if rows.iter().any(|r| r.extension == parsed.extension) {
            return Err(TableError(format!(
                "line {line_no}: {} is listed twice",
                parsed.extension
            )));
        }
        rows.push(parsed);
    }
    if rows.is_empty() {
        return Err(TableError("the table has no rows".into()));
    }
    Ok(rows)
}

static ROWS: LazyLock<Vec<Format>> = LazyLock::new(|| {
    parse(TABLE).unwrap_or_else(|e| panic!("examples/formats/accepted.tsv is malformed: {e}"))
});

/// Every row, in table order.
pub fn rows() -> &'static [Format] {
    &ROWS
}

/// The extensions of one kind, in table order.
pub fn extensions_of(kind: Kind) -> Vec<&'static str> {
    rows()
        .iter()
        .filter(|r| r.kind == kind)
        .map(|r| r.extension.as_str())
        .collect()
}

/// The extensions an upload may offer: every photo type, every camera RAW type and every video type
/// (a video is kept and registered as a library item, never decoded as a picture).
pub fn upload_extensions() -> Vec<&'static str> {
    let mut list = extensions_of(Kind::Photo);
    list.extend(extensions_of(Kind::Raw));
    list.extend(extensions_of(Kind::Video));
    list
}

static RAW_FILE_TYPES: LazyLock<Vec<String>> = LazyLock::new(|| {
    extensions_of(Kind::Raw)
        .iter()
        .map(|e| e.trim_start_matches('.').to_uppercase())
        .collect()
});

/// The `File:FileType` values of a camera RAW (ExifTool's supported-format list): the `raw` rows,
/// upper case without the dot.
pub fn raw_file_types() -> &'static [String] {
    &RAW_FILE_TYPES
}

static PICTURE_FILE_TYPES: LazyLock<Vec<String>> = LazyLock::new(|| {
    let mut types: Vec<String> = rows()
        .iter()
        .filter(|r| r.kind == Kind::Photo && r.decoder != "tiff")
        .map(|r| r.extension.trim_start_matches('.').to_uppercase())
        .collect();
    // ExifTool names every JPEG `JPEG`, whatever the suffix.
    types.push("JPEG".to_owned());
    types.sort();
    types.dedup();
    types
});

/// The `File:FileType` values of a picture the engine decodes by its content: the photo rows
/// (their suffix in upper case, and `JPEG`), TIFF left out. A TIFF named like a RAW may hold raw
/// sensor data the engine would turn into a wrong picture, so it is never taken for a picture
/// here.
pub fn picture_file_types() -> &'static [String] {
    &PICTURE_FILE_TYPES
}

/// The setting that narrows the upload extensions, read by the upload receiver and the engine.
pub const UPLOAD_ACCEPTED_EXTENSIONS_KEY: &str = "OP_UPLOAD_ACCEPTED_EXTENSIONS";

/// `OP_UPLOAD_ACCEPTED_EXTENSIONS` as every reader takes it: split on commas, each entry trimmed and
/// lower-cased, empty entries dropped, then checked by [`narrowed_upload_extensions`]. `None` (the
/// setting is absent) is every photo and video type of the table.
///
/// # Errors
///
/// What [`narrowed_upload_extensions`] refuses.
pub fn parse_upload_extensions(raw: Option<&str>) -> Result<Vec<String>, String> {
    let list: Vec<String> = match raw {
        Some(raw) => raw
            .split(',')
            .map(|e| e.trim().to_lowercase())
            .filter(|e| !e.is_empty())
            .collect(),
        None => upload_extensions().into_iter().map(str::to_owned).collect(),
    };
    narrowed_upload_extensions(&list)?;
    Ok(list)
}

/// The decoder libraries (the `decoder` column) that read the photo and camera RAW types in
/// `extensions`: the decoders that stay switched on when the upload setting narrows the table. The
/// engine picks a decoder by content, so it refuses the content of every other one.
pub fn decoders_of(extensions: &[String]) -> Vec<String> {
    let mut decoders: Vec<String> = rows()
        .iter()
        .filter(|r| matches!(r.kind, Kind::Photo | Kind::Raw) && extensions.contains(&r.extension))
        .map(|r| r.decoder.clone())
        .collect();
    decoders.sort();
    decoders.dedup();
    decoders
}

/// The decoders that stay on under the raw `OP_UPLOAD_ACCEPTED_EXTENSIONS` value `raw` (`None`: the
/// setting is absent, so every one): [`parse_upload_extensions`] then [`decoders_of`].
///
/// # Errors
///
/// What [`narrowed_upload_extensions`] refuses.
pub fn decoders_of_setting(raw: Option<&str>) -> Result<Vec<String>, String> {
    parse_upload_extensions(raw).map(|list| decoders_of(&list))
}

/// The upload extensions a setting names, validated against the table.
///
/// # Errors
///
/// An empty list, or an extension that is not a photo, camera RAW or video type of the table: a
/// setting may only narrow the table.
pub fn narrowed_upload_extensions(list: &[String]) -> Result<(), String> {
    if list.is_empty() {
        return Err("lists no extension, so every photo would be refused".into());
    }
    let allowed = upload_extensions();
    let unknown: Vec<&str> = list
        .iter()
        .map(String::as_str)
        .filter(|e| !allowed.contains(e))
        .collect();
    if unknown.is_empty() {
        Ok(())
    } else {
        Err(format!(
            "names {}, which the table of accepted photo, camera RAW and video types lacks; it may only narrow: {}",
            unknown.join(", "),
            allowed.join(", ")
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const HEAD: &str = "extension\tmedia_type\tkind\tdecoder\tnote\n";

    #[test]
    fn a_narrowed_setting_keeps_only_the_decoders_of_its_extensions() {
        let list = parse_upload_extensions(Some(" .JPG, .png ,")).unwrap();
        assert_eq!(list, [".jpg", ".png"]);
        assert_eq!(decoders_of(&list), ["jpeg", "png"]);
        let all = parse_upload_extensions(None).unwrap();
        assert!(decoders_of(&all).contains(&"resvg".to_owned()));
        assert!(parse_upload_extensions(Some(".exe")).is_err());
        assert!(parse_upload_extensions(Some(" , ")).is_err());
    }

    #[test]
    fn a_camera_raw_can_be_uploaded_and_keeps_the_libraw_decoder_switched_on() {
        assert!(upload_extensions().contains(&".dng"));
        assert!(upload_extensions().contains(&".cr3"));
        let raw = parse_upload_extensions(Some(".dng")).unwrap();
        assert_eq!(decoders_of(&raw), ["libraw"]);
        let without = parse_upload_extensions(Some(".jpg,.tif")).unwrap();
        assert_eq!(decoders_of(&without), ["jpeg", "tiff"]);
        assert!(extensions_of(Kind::Raw).iter().all(|e| {
            rows()
                .iter()
                .any(|r| r.extension == *e && r.decoder == "libraw")
        }));
    }

    #[test]
    fn the_embedded_table_parses_and_lists_every_kind() {
        for kind in [
            Kind::Photo,
            Kind::Video,
            Kind::Track,
            Kind::Member,
            Kind::Raw,
        ] {
            assert!(!extensions_of(kind).is_empty(), "{kind:?}");
        }
        assert_eq!(raw_file_types().len(), extensions_of(Kind::Raw).len());
        assert!(raw_file_types().iter().any(|t| t == "DNG"));
        assert!(picture_file_types().iter().any(|t| t == "AVIF"));
        assert!(picture_file_types().iter().any(|t| t == "JPEG"));
        assert!(
            !picture_file_types()
                .iter()
                .any(|t| t == "TIFF" || t == "TIF")
        );
    }

    #[test]
    fn a_malformed_table_is_refused_naming_the_line() {
        for (text, word) in [
            ("extension\tkind\n.a\tphoto\n", "header"),
            (&format!("{HEAD}.a\timage/a\tphoto\tx\n"), "columns"),
            (&format!("{HEAD}a\timage/a\tphoto\tx\tn\n"), "extension"),
            (&format!("{HEAD}.A\timage/a\tphoto\tx\tn\n"), "extension"),
            (&format!("{HEAD}.a\timage/a\tpicture\tx\tn\n"), "kind"),
            (
                &format!("{HEAD}.a\timage/a\tphoto\tx\tn\n.a\timage/a\tphoto\tx\tn\n"),
                "twice",
            ),
            (&format!("{HEAD}.a\timage/a\tphoto\tx\t\n"), "note"),
            (HEAD, "no rows"),
        ] {
            let message = parse(text).unwrap_err().to_string();
            assert!(message.contains(word), "{word}: {message}");
        }
    }

    #[test]
    fn a_setting_may_narrow_the_table_and_never_widen_it() {
        let named =
            |list: &[&str]| -> Vec<String> { list.iter().map(|s| (*s).to_owned()).collect() };
        assert!(narrowed_upload_extensions(&named(&[".png", ".avif"])).is_ok());
        assert!(narrowed_upload_extensions(&named(&[".mov", ".mp4"])).is_ok());
        assert!(narrowed_upload_extensions(&named(&[".cr2", ".dng", ".jpg"])).is_ok());
        for widened in [&[".jpg", ".docx"][..], &[".mkv"], &[".xmp"], &[]] {
            assert!(
                narrowed_upload_extensions(&named(widened)).is_err(),
                "{widened:?}"
            );
        }
    }
}
