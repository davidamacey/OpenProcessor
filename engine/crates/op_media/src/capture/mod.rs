//! The capture fields of one photo: when and with what it was taken, and where. A port of
//! `src/domain/capture_metadata.py` and `src/domain/location_policy.py`, held to them by the cases
//! of `contracts/json/capture_cases.json` (written by `scripts/codegen/capture_cases.py`, which
//! runs the Python functions over hand-written tag sets and over ExifTool outputs recorded from the
//! committed test images).
//!
//! [`parse_capture`] takes the tag map the ExifTool read of one file returns (`-j -G1 -n`: numeric
//! values, keys prefixed by the family 1 group such as `ExifIFD:DateTimeOriginal`; see
//! <https://exiftool.org/exiftool_pod.html>) and returns the capture fields. A missing or garbled tag gives `None` for that field and never an error; a
//! malformed capture date sets [`ExifStatus::Malformed`].

pub(crate) mod clock;
mod document;
mod hdr;
mod location;
mod regions;
mod sidecar_read;

use std::path::Path;

use serde_json::{Map, Value};

use crate::exiftool::{ExifToolError, ExifToolPool};
use crate::pytext::{float_repr, is_printable, strip};

pub use document::capture_document;
pub use hdr::{HDR_TAGS, hdr_kind, merge_second_image, needs_second_image};
pub use location::{LocationPolicy, UnknownLocationPolicy, apply_location_policy, coarse_location};
pub use regions::{FaceRegion, REGION_FLAG_TAGS, REGION_TAGS, RegionSource};
pub use sidecar_read::{SIDECAR_READ_TAGS, SIDECAR_TAGS, merge_sidecar, sidecar_candidates};

/// The parser stamp of the fields written today; a file stamped with another is read again.
pub const PARSER_VERSION: &str = "capture@6";

/// The body serial number tags, in the order they are trusted: the EXIF tag (0xa431, which the EXIF
/// specification calls `BodySerialNumber`; ExifTool names it `SerialNumber`, see
/// <https://exiftool.org/TagNames/EXIF.html>), then the maker-note body serials, then the maker
/// notes that keep the body serial only in an internal field.
pub const SERIAL_TAGS: [&str; 14] = [
    "ExifIFD:SerialNumber",
    "Canon:SerialNumber",
    "Nikon:SerialNumber",
    "Sony:SerialNumber",
    "Olympus:SerialNumber",
    "Pentax:SerialNumber",
    "Samsung:SerialNumber",
    "Sigma:SerialNumber",
    "Leica:SerialNumber",
    "Kodak:SerialNumber",
    "Ricoh:BodySerialNumber",
    "Panasonic:InternalSerialNumber",
    "FujiFilm:InternalSerialNumber",
    "Minolta:InternalSerialNumber",
];
const SOFTWARE_TAGS: [&str; 2] = ["IFD0:Software", "Keys:Software"];
const TITLE_TAGS: [&str; 3] = ["XMP-dc:Title", "IPTC:ObjectName", "Keys:Title"];
const CAPTION_TAGS: [&str; 3] = [
    "XMP-dc:Description",
    "IPTC:Caption-Abstract",
    "IFD0:ImageDescription",
];
const FLAT_KEYWORD_TAGS: [&str; 2] = ["XMP-dc:Subject", "IPTC:Keywords"];
/// The `GPano` tag of a 360 photo (<https://exiftool.org/TagNames/XMP.html#GPano>).
pub const PROJECTION_TAG: &str = "XMP-GPano:ProjectionType";
const HIERARCHY_TAG: &str = "XMP-lr:HierarchicalSubject";
const MAKE_TAGS: [&str; 2] = ["IFD0:Make", "Keys:Make"];
const MODEL_TAGS: [&str; 2] = ["IFD0:Model", "Keys:Model"];
/// The Apple content identifier that pairs a Live Photo's still with its clip: the still's Apple
/// maker note tag 0x0011 (<https://exiftool.org/TagNames/Apple.html>, printed under the family 1
/// group `Apple`) and the clip's `com.apple.quicktime.content.identifier` key
/// (<https://exiftool.org/TagNames/QuickTime.html>, group `Keys`).
const CONTENT_ID_TAGS: [&str; 2] = ["Apple:ContentIdentifier", "Keys:ContentIdentifier"];

/// The tags a read asks ExifTool for, in the keys `-G1` prints them under.
pub const EXIFTOOL_TAGS: [&str; 60] = [
    "ExifIFD:DateTimeOriginal",
    "ExifIFD:OffsetTimeOriginal",
    "ExifIFD:SubSecTimeOriginal",
    "ExifIFD:CreateDate",
    "ExifIFD:OffsetTimeDigitized",
    "ExifIFD:SubSecTimeDigitized",
    "IFD0:Make",
    "IFD0:Model",
    "ExifIFD:LensModel",
    "ExifIFD:FocalLength",
    "ExifIFD:FocalLengthIn35mmFormat",
    "IFD0:Orientation",
    "GPS:GPSDateStamp",
    "GPS:GPSTimeStamp",
    "GPS:GPSStatus",
    "GPS:GPSHPositioningError",
    "GPS:GPSImgDirection",
    "GPS:GPSImgDirectionRef",
    "GPS:GPSSpeed",
    "GPS:GPSSpeedRef",
    "GPS:GPSMapDatum",
    "Composite:GPSLatitude",
    "Composite:GPSLongitude",
    "Composite:GPSAltitude",
    "Composite:GPSDateTime",
    "ExifIFD:SerialNumber",
    "Canon:SerialNumber",
    "Nikon:SerialNumber",
    "Sony:SerialNumber",
    "Olympus:SerialNumber",
    "Pentax:SerialNumber",
    "Samsung:SerialNumber",
    "Sigma:SerialNumber",
    "Leica:SerialNumber",
    "Kodak:SerialNumber",
    "Ricoh:BodySerialNumber",
    "Panasonic:InternalSerialNumber",
    "FujiFilm:InternalSerialNumber",
    "Minolta:InternalSerialNumber",
    "IFD0:Software",
    "Keys:Software",
    "XMP-dc:Title",
    "IPTC:ObjectName",
    "Keys:Title",
    "XMP-dc:Description",
    "IPTC:Caption-Abstract",
    "IFD0:ImageDescription",
    "XMP-dc:Subject",
    "IPTC:Keywords",
    "XMP-lr:HierarchicalSubject",
    "Keys:CreationDate",
    "UserData:DateTimeOriginal",
    "QuickTime:CreateDate",
    "Keys:Make",
    "Keys:Model",
    "XMP-mwg-rs:RegionType",
    "XMP-MP:RegionPersonDisplayName",
    PROJECTION_TAG,
    "Apple:ContentIdentifier",
    "Keys:ContentIdentifier",
];

/// Set by ExifTool when it reports an error for the file itself (unreadable or corrupt).
pub const FILE_ERROR_KEY: &str = "ExifTool:Error";

/// Every tag a read asks ExifTool for: [`EXIFTOOL_TAGS`], [`HDR_TAGS`] and [`FILE_ERROR_KEY`], in
/// that order.
pub const READ_TAGS: [&str; 68] = {
    let mut tags = [FILE_ERROR_KEY; 68];
    let mut i = 0;
    while i < EXIFTOOL_TAGS.len() {
        tags[i] = EXIFTOOL_TAGS[i];
        i += 1;
    }
    let mut j = 0;
    while j < HDR_TAGS.len() {
        tags[i + j] = HDR_TAGS[j];
        j += 1;
    }
    tags
};

/// The longest camera make, model, lens, serial, software or keyword kept, in characters.
const TEXT_MAX: usize = 128;
/// The longest title kept.
const TITLE_MAX: usize = 256;
/// The longest caption kept.
const CAPTION_MAX: usize = 2000;
/// The most keywords kept.
const KEYWORDS_MAX: usize = 200;

/// What the read found.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExifStatus {
    /// Some capture tag was read.
    Ok,
    /// The file has no capture tag.
    Absent,
    /// The capture date is garbled, or ExifTool reported an error for the file.
    Malformed,
    /// The read itself failed (an ExifTool outage); nothing is known.
    Unknown,
}

/// Which clock the capture time comes from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TimeSource {
    /// `DateTimeOriginal`.
    ExifOriginal,
    /// `CreateDate`, the digitising time.
    ExifDigitized,
    /// The GPS UTC time, when the file has no camera clock.
    GpsUtc,
    /// A video container's own date.
    Container,
    /// An XMP sidecar's date.
    Sidecar,
    /// No capture time.
    #[default]
    None,
}

/// Where the UTC offset comes from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum OffsetSource {
    /// `OffsetTimeOriginal` or `OffsetTimeDigitized`.
    ExifOffset,
    /// The camera clock against the GPS clock, rounded to 15 minutes.
    GpsUtcDelta,
    /// A zone or an offset written in a video container.
    ContainerOffset,
    /// The per-make rule of `contracts/json/quicktime_time_rules.json`.
    MakeTable,
    /// No offset.
    #[default]
    None,
}

/// How exact the capture time is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TimePrecision {
    /// The file has sub-second digits.
    Subsecond,
    /// Whole seconds.
    Second,
}

/// How exact a stored position is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LocationPrecision {
    /// As the file has it.
    Exact,
    /// Rounded by the location policy.
    Coarse,
}

/// What a heading is measured from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DirectionRef {
    /// True north.
    True,
    /// Magnetic north.
    Magnetic,
}

/// A valid GPS fix, signed decimal degrees (WGS 84).
#[derive(Debug, Clone, PartialEq)]
pub struct CaptureLocation {
    /// Degrees north, -90 to 90.
    pub latitude: f64,
    /// Degrees east, -180 to 180.
    pub longitude: f64,
    /// Metres above sea level.
    pub altitude_m: Option<f64>,
    /// Horizontal positioning error in metres, not negative.
    pub accuracy_m: Option<f64>,
    /// Direction the camera faced, 0 up to 360 degrees.
    pub heading_deg: Option<f64>,
    /// Whether the policy rounded it.
    pub precision: LocationPrecision,
    /// Speed in metres per second, not negative.
    pub speed_mps: Option<f64>,
    /// What `heading_deg` is measured from.
    pub direction_ref: Option<DirectionRef>,
    /// The map datum, such as `WGS-84`.
    pub datum: Option<String>,
}

/// Everything capture-related read from one file; every field may be absent.
#[derive(Debug, Clone, PartialEq)]
pub struct CaptureMetadata {
    /// What the read found.
    pub exif_status: ExifStatus,
    /// The parser stamp; `None` after an outage, so the capture is read again.
    pub parser: Option<&'static str>,
    /// ISO 8601 wall-clock time without a zone, with `.` and up to six sub-second digits.
    pub taken_local: Option<String>,
    /// The same shape, set only when an offset is known.
    pub taken_utc: Option<String>,
    /// Minutes east of UTC, -720 to 840.
    pub offset_minutes: Option<i64>,
    /// Which clock the time is from.
    pub time_source: TimeSource,
    /// Where the offset is from.
    pub offset_source: OffsetSource,
    /// Whole seconds or sub-seconds.
    pub time_precision: Option<TimePrecision>,
    /// Camera make.
    pub camera_make: Option<String>,
    /// Camera model.
    pub camera_model: Option<String>,
    /// Lens model.
    pub lens_model: Option<String>,
    /// Focal length in millimetres, above zero.
    pub focal_length_mm: Option<f64>,
    /// 35 mm equivalent focal length, above zero.
    pub focal_length_35mm: Option<f64>,
    /// EXIF orientation, 1 to 8.
    pub orientation: Option<u8>,
    /// The GPS fix, after the location policy if one was applied.
    pub location: Option<CaptureLocation>,
    /// A valid GPS fix was in the file; the location policy does not change it.
    pub has_location: bool,
    /// The camera body serial number (the full one; only its end is ever served).
    pub camera_serial: Option<String>,
    /// The software that last wrote the file.
    pub software: Option<String>,
    /// The title.
    pub title: Option<String>,
    /// The caption or description, with its line breaks.
    pub caption: Option<String>,
    /// The keywords the file carried.
    pub keywords_read: Vec<String>,
    /// What an OpenProcessor sidecar beside the file carried (origin library, time, position,
    /// title, caption, keyword paths), apart from the file's own values above: a person's edits,
    /// which a library imports as claims. `None` for every other file.
    pub exported_edits: Option<Value>,
    /// The named face regions the file (or its sidecar) carried, as it states them: against the
    /// stored image, before the EXIF orientation.
    pub face_regions: Vec<FaceRegion>,
    /// `equirectangular` when the file says it is a 360 photo, else `None`.
    pub projection: Option<&'static str>,
    /// Apple's `ContentIdentifier` (a Live Photo's still and clip share it), else `None`.
    pub content_identifier: Option<String>,
    /// `none`, `gain_map`, `pq` or `hlg`; `None` when the read printed no tag table.
    pub hdr_kind: Option<&'static str>,
}

/// The capture of a file whose read failed (an ExifTool outage): nothing known and no parser
/// stamp, so the capture is read again later.
#[must_use]
#[cfg(any(test, feature = "test-support"))]
pub fn unknown_capture() -> CaptureMetadata {
    CaptureMetadata {
        parser: None,
        ..empty(ExifStatus::Unknown)
    }
}

fn empty(exif_status: ExifStatus) -> CaptureMetadata {
    CaptureMetadata {
        exif_status,
        parser: Some(PARSER_VERSION),
        taken_local: None,
        taken_utc: None,
        offset_minutes: None,
        time_source: TimeSource::None,
        offset_source: OffsetSource::None,
        time_precision: None,
        camera_make: None,
        camera_model: None,
        lens_model: None,
        focal_length_mm: None,
        focal_length_35mm: None,
        orientation: None,
        location: None,
        has_location: false,
        camera_serial: None,
        software: None,
        title: None,
        caption: None,
        keywords_read: Vec::new(),
        exported_edits: None,
        face_regions: Vec::new(),
        projection: None,
        content_identifier: None,
        hdr_kind: None,
    }
}

/// A printable, trimmed text of at most `limit` characters from a string or a number; `lines`
/// keeps line breaks (a caption) and turns `\r\n` into `\n`.
fn text_limited(value: Option<&Value>, limit: usize, lines: bool) -> Option<String> {
    let raw = match value? {
        Value::String(s) => s.clone(),
        Value::Number(n) if n.is_i64() || n.is_u64() => n.to_string(),
        Value::Number(n) => float_repr(n.as_f64()?),
        _ => return None,
    };
    let raw = if lines {
        raw.replace("\r\n", "\n")
    } else {
        raw
    };
    let printable: String = raw
        .chars()
        .filter(|c| is_printable(*c) || (lines && *c == '\n'))
        .collect();
    let cleaned: String = strip(&printable).chars().take(limit).collect();
    let cleaned = if lines { strip(&cleaned) } else { &cleaned };
    (!cleaned.is_empty()).then(|| cleaned.to_owned())
}

fn text(value: Option<&Value>) -> Option<String> {
    text_limited(value, TEXT_MAX, false)
}

/// The text of the first of `keys` that gives one.
fn first_text(
    tags: &Map<String, Value>,
    keys: &[&str],
    limit: usize,
    lines: bool,
) -> Option<String> {
    keys.iter()
        .find_map(|key| text_limited(tags.get(*key), limit, lines))
}

fn keyword_items(value: Option<&Value>) -> Vec<Option<&Value>> {
    match value {
        Some(Value::Array(items)) => items.iter().map(Some).collect(),
        other => vec![other],
    }
}

/// The flat keyword lists, then the leaf of each hierarchical keyword, without repeats (ignoring
/// case), at most [`KEYWORDS_MAX`].
fn keywords(tags: &Map<String, Value>) -> Vec<String> {
    let mut items: Vec<Value> = FLAT_KEYWORD_TAGS
        .iter()
        .flat_map(|key| keyword_items(tags.get(*key)))
        .map(|v| v.cloned().unwrap_or(Value::Null))
        .collect();
    for path in keyword_items(tags.get(HIERARCHY_TAG)) {
        if let Some(Value::String(path)) = path {
            let leaf = path.rsplit('|').next().unwrap_or(path);
            items.push(Value::String(leaf.to_owned()));
        }
    }
    let mut seen = std::collections::HashSet::new();
    let mut kept = Vec::new();
    for item in &items {
        let Some(word) = text(Some(item)) else {
            continue;
        };
        if kept.len() < KEYWORDS_MAX && seen.insert(word.to_lowercase()) {
            kept.push(word);
        }
    }
    kept
}

/// The one projection the viewer shows; any other value (`cylindrical`, `cubemap`) is not served.
fn projection(value: Option<&Value>) -> Option<&'static str> {
    match value {
        Some(Value::String(s)) if s.trim() == "equirectangular" => Some("equirectangular"),
        _ => None,
    }
}

fn positive(value: Option<&Value>) -> Option<f64> {
    value.and_then(location::number).filter(|n| *n > 0.0)
}

/// An orientation from 1 to 8; a value such as `6.0` or `"6"` counts, `6.5` does not.
pub(crate) fn orientation(value: Option<&Value>) -> Option<u8> {
    let number = value.and_then(location::number)?;
    (number.fract() == 0.0 && (1.0..=8.0).contains(&number)).then_some(number as u8)
}

/// The capture fields in `tags`, the tag map of one ExifTool read.
#[must_use]
pub fn parse_capture(tags: &Map<String, Value>) -> CaptureMetadata {
    let any_wanted = EXIFTOOL_TAGS.iter().any(|key| tags.contains_key(*key));
    let unreadable = tags.contains_key(FILE_ERROR_KEY);
    if !any_wanted {
        return CaptureMetadata {
            hdr_kind: hdr::hdr_kind(tags),
            ..empty(if unreadable {
                ExifStatus::Malformed
            } else {
                ExifStatus::Absent
            })
        };
    }
    let make = first_text(tags, &MAKE_TAGS, TEXT_MAX, false);
    let when = clock::parse_time(tags, make.as_deref());
    let location = location::parse_location(tags);
    CaptureMetadata {
        exif_status: if when.malformed || unreadable {
            ExifStatus::Malformed
        } else {
            ExifStatus::Ok
        },
        taken_local: when.local,
        taken_utc: when.utc,
        offset_minutes: when.offset_minutes,
        time_source: when.source,
        offset_source: when.offset_source,
        time_precision: when.precision,
        camera_model: first_text(tags, &MODEL_TAGS, TEXT_MAX, false),
        camera_make: make,
        lens_model: text(tags.get("ExifIFD:LensModel")),
        focal_length_mm: positive(tags.get("ExifIFD:FocalLength")),
        focal_length_35mm: positive(tags.get("ExifIFD:FocalLengthIn35mmFormat")),
        orientation: orientation(tags.get("IFD0:Orientation")),
        has_location: location.is_some(),
        location,
        camera_serial: first_text(tags, &SERIAL_TAGS, TEXT_MAX, false),
        software: first_text(tags, &SOFTWARE_TAGS, TEXT_MAX, false),
        title: first_text(tags, &TITLE_TAGS, TITLE_MAX, false),
        caption: first_text(tags, &CAPTION_TAGS, CAPTION_MAX, true),
        keywords_read: keywords(tags),
        face_regions: regions::parse_regions(tags),
        projection: projection(tags.get(PROJECTION_TAG)),
        content_identifier: first_text(tags, &CONTENT_ID_TAGS, TEXT_MAX, false),
        hdr_kind: hdr::hdr_kind(tags),
        ..empty(ExifStatus::Ok)
    }
}

/// The capture fields in `tags` with the XMP sidecar's tags (its own read) merged in: the
/// sidecar's value beats the embedded one, field by field.
#[must_use]
#[cfg(any(test, feature = "test-support"))]
pub fn parse_capture_with_sidecar(
    tags: &Map<String, Value>,
    sidecar_tags: &Map<String, Value>,
) -> CaptureMetadata {
    merge_sidecar(parse_capture(tags), sidecar_tags)
}

/// The capture of the stored file at `path`, read through `pool`; `None` when there is no such
/// file (what `read_capture_file` in `src/services/curation/capture_read.py` answers).
///
/// # Errors
///
/// The pool's [`ExifToolError`] on an ExifTool outage. The caller decides what an outage means:
/// an ingest records `unknown_capture`, a backfill stops instead of marking every file unknown.
pub async fn read_capture_file(
    pool: &ExifToolPool,
    path: &Path,
) -> Result<Option<CaptureMetadata>, ExifToolError> {
    if !tokio::fs::metadata(path).await.is_ok_and(|m| m.is_file()) {
        return Ok(None);
    }
    let mut tags = pool.read(path, &READ_TAGS).await?;
    regions::merge_structured(pool, path, &mut tags).await?;
    hdr::read_second_image(pool, path, &mut tags).await?;
    Ok(Some(parse_capture(&tags)))
}

/// [`read_capture_file`] for a photo in a source folder: when the photo has an XMP sidecar beside
/// it ([`sidecar_candidates`]; a regular file, never a link), that file is read too, with a second
/// ExifTool read of its own, and merged by [`merge_sidecar`].
///
/// # Errors
///
/// The pool's [`ExifToolError`] on an outage, of either read.
pub async fn read_capture_file_with_sidecar(
    pool: &ExifToolPool,
    path: &Path,
) -> Result<Option<CaptureMetadata>, ExifToolError> {
    let Some(meta) = read_capture_file(pool, path).await? else {
        return Ok(None);
    };
    let Some(sidecar) = sidecar_read::find(path).await else {
        return Ok(Some(meta));
    };
    let mut tags = pool.read(&sidecar, &SIDECAR_READ_TAGS).await?;
    regions::merge_structured(pool, &sidecar, &mut tags).await?;
    Ok(Some(merge_sidecar(meta, &tags)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_group_of_tags_is_asked_for_in_the_read() {
        let groups: [&[&str]; 8] = [
            &SERIAL_TAGS,
            &SOFTWARE_TAGS,
            &TITLE_TAGS,
            &CAPTION_TAGS,
            &FLAT_KEYWORD_TAGS,
            &[HIERARCHY_TAG],
            &MAKE_TAGS,
            &MODEL_TAGS,
        ];
        for tag in groups.concat() {
            assert!(
                EXIFTOOL_TAGS.contains(&tag),
                "{tag} is parsed but not requested"
            );
        }
        assert_eq!(READ_TAGS[..EXIFTOOL_TAGS.len()], EXIFTOOL_TAGS);
        assert_eq!(
            READ_TAGS[EXIFTOOL_TAGS.len()..EXIFTOOL_TAGS.len() + HDR_TAGS.len()],
            HDR_TAGS
        );
        assert_eq!(
            READ_TAGS[EXIFTOOL_TAGS.len() + HDR_TAGS.len()],
            FILE_ERROR_KEY
        );
        assert_eq!(READ_TAGS.len(), EXIFTOOL_TAGS.len() + HDR_TAGS.len() + 1);
    }
}
