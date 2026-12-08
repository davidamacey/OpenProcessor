//! A new XMP sidecar file made by ExifTool from tag values alone (`INTERFACE.md` section 7).
//!
//! The file is never serialised here: ExifTool's `-o <name>.xmp` with no source file creates an
//! XMP file from the assignments on its command line
//! (<https://exiftool.org/exiftool_pod.html#o-OUTFILE>). This module checks which tags may be
//! written, turns the values into assignments (a value with a line break goes through a small file
//! and `<=`, because an argument file holds one argument per line), has the pool write the file
//! into a scratch folder the caller owns, and returns its bytes. Where the bytes are kept is the
//! caller's business; the original photo is not touched, and not even opened.
//!
//! The exported sidecar names its maker (`XMP-xmp:CreatorTool`) and the library it came from
//! (`XMP-xmp:Identifier`). The capture reader (`capture::sidecar_read`) does not merge such a file
//! into the read values: it holds the person's edits, which another library imports as claims.

pub mod allow_list;
pub mod location;

use std::collections::BTreeMap;
use std::path::Path;

use crate::exiftool::{ExifToolError, ExifToolPool};

/// The tags a sidecar may hold, with the XMP properties they are (the groups and names are
/// ExifTool's, <https://exiftool.org/TagNames/XMP.html>). `XMP-exif:GPSLatitude` and
/// `GPSLongitude` take signed decimal degrees and are written as the `deg,min.mmN` text XMP
/// defines; the offset of a capture time is part of the date value, because XMP has no separate
/// offset tag.
pub const ALLOWED_TAGS: [&str; 13] = [
    "XMP-exif:DateTimeOriginal",
    "XMP-photoshop:DateCreated",
    "XMP-exif:GPSLatitude",
    "XMP-exif:GPSLongitude",
    "XMP-exif:GPSAltitude",
    "XMP-exif:GPSAltitudeRef",
    "XMP-dc:Title",
    "XMP-dc:Description",
    "XMP-dc:Subject",
    "XMP-lr:HierarchicalSubject",
    "XMP-xmp:CreatorTool",
    "XMP-xmp:Identifier",
    "XMP-mwg-rs:RegionInfo",
];

/// The longest value of one tag, in bytes.
pub const MAX_VALUE_BYTES: usize = 64 * 1024;
/// The most values of one tag (a keyword list).
pub const MAX_VALUES: usize = 512;

const OUTPUT_NAME: &str = "sidecar.xmp";

/// The values to write: each allowed tag with one value, or the entries of a list tag.
pub type TagValues = BTreeMap<String, Vec<String>>;

/// Why a sidecar was not made.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SidecarError {
    /// No tag was given: an empty sidecar is not written.
    NoTags,
    /// A tag outside [`ALLOWED_TAGS`].
    TagNotAllowed(String),
    /// A tag with no value, an empty value, or a NUL byte in one.
    BadValue(String),
    /// A value over [`MAX_VALUE_BYTES`] or a list over [`MAX_VALUES`].
    TooLarge(String),
    /// ExifTool did not make the file.
    ExifTool(ExifToolError),
    /// The scratch folder could not be written or the file read.
    Io(String),
}

impl std::fmt::Display for SidecarError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NoTags => write!(f, "no tags to write"),
            Self::TagNotAllowed(tag) => write!(f, "{tag} is not a tag a sidecar may hold"),
            Self::BadValue(tag) => write!(f, "{tag} has an empty value or a NUL byte"),
            Self::TooLarge(tag) => write!(f, "{tag} has too many values or a value too long"),
            Self::ExifTool(e) => write!(f, "{e}"),
            Self::Io(e) => write!(f, "scratch file: {e}"),
        }
    }
}

impl std::error::Error for SidecarError {}

impl From<ExifToolError> for SidecarError {
    fn from(error: ExifToolError) -> Self {
        Self::ExifTool(error)
    }
}

/// Check `tags` against [`ALLOWED_TAGS`] and the bounds.
///
/// # Errors
///
/// [`SidecarError::NoTags`], [`SidecarError::TagNotAllowed`], [`SidecarError::BadValue`] or
/// [`SidecarError::TooLarge`], naming the first tag that breaks a rule.
pub fn check_tags(tags: &TagValues) -> Result<(), SidecarError> {
    if tags.is_empty() {
        return Err(SidecarError::NoTags);
    }
    for (tag, values) in tags {
        if !ALLOWED_TAGS.contains(&tag.as_str()) {
            return Err(SidecarError::TagNotAllowed(tag.clone()));
        }
        if values.is_empty() || values.iter().any(|v| v.is_empty() || v.contains('\0')) {
            return Err(SidecarError::BadValue(tag.clone()));
        }
        if values.len() > MAX_VALUES || values.iter().any(|v| v.len() > MAX_VALUE_BYTES) {
            return Err(SidecarError::TooLarge(tag.clone()));
        }
    }
    Ok(())
}

/// Make the XMP file of `tags` with the pool and return its bytes. `scratch` is an existing empty
/// folder the caller owns and removes; the file and the files of multi-line values are made in it.
///
/// # Errors
///
/// A [`check_tags`] error before anything is written; [`SidecarError::ExifTool`] when ExifTool
/// did not make the file; [`SidecarError::Io`] for the scratch folder.
pub async fn make_xmp(
    pool: &ExifToolPool,
    scratch: &Path,
    tags: &TagValues,
) -> Result<Vec<u8>, SidecarError> {
    check_tags(tags)?;
    let mut assignments = Vec::new();
    for (tag, values) in tags {
        for value in values {
            if value.contains(['\n', '\r']) {
                let file = scratch.join(format!("value-{}.txt", assignments.len()));
                tokio::fs::write(&file, value)
                    .await
                    .map_err(|e| SidecarError::Io(e.to_string()))?;
                assignments.push(format!("-{tag}<={}", file.display()));
            } else {
                assignments.push(format!("-{tag}={value}"));
            }
        }
    }
    let out = scratch.join(OUTPUT_NAME);
    pool.write_new_xmp(&out, &assignments).await?;
    tokio::fs::read(&out)
        .await
        .map_err(|e| SidecarError::Io(e.to_string()))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn one(tag: &str, value: &str) -> TagValues {
        TagValues::from([(tag.to_owned(), vec![value.to_owned()])])
    }

    #[test]
    fn only_the_listed_tags_with_bounded_non_empty_values_pass() {
        assert!(check_tags(&one("XMP-dc:Title", "Sunset")).is_ok());
        assert_eq!(check_tags(&TagValues::new()), Err(SidecarError::NoTags));
        for tag in [
            "EXIF:Orientation",
            "XMP-dc:Creator",
            "-o",
            "XMP-dc:Title\nx",
        ] {
            assert_eq!(
                check_tags(&one(tag, "x")),
                Err(SidecarError::TagNotAllowed(tag.to_owned()))
            );
        }
        assert_eq!(
            check_tags(&one("XMP-dc:Title", "")),
            Err(SidecarError::BadValue("XMP-dc:Title".to_owned()))
        );
        assert_eq!(
            check_tags(&one("XMP-dc:Title", "a\0b")),
            Err(SidecarError::BadValue("XMP-dc:Title".to_owned()))
        );
        assert_eq!(
            check_tags(&one("XMP-dc:Title", &"x".repeat(MAX_VALUE_BYTES + 1))),
            Err(SidecarError::TooLarge("XMP-dc:Title".to_owned()))
        );
        let many = TagValues::from([("XMP-dc:Subject".to_owned(), vec!["k".to_owned(); 513])]);
        assert_eq!(
            check_tags(&many),
            Err(SidecarError::TooLarge("XMP-dc:Subject".to_owned()))
        );
    }
}
