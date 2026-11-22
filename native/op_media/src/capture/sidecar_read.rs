//! The XMP sidecar beside a source-folder photo: which files to look for, what a read of one is
//! asked for, and how its values merge into the photo's own.
//!
//! The file and its sidecar both print their tags under `XMP-*` groups, so one ExifTool call
//! cannot tell them apart: the sidecar is a second read of its own (the only extra read a capture
//! makes; <https://exiftool.org/TagNames/XMP.html> lists the `XMP-dc`, `XMP-exif`, `XMP-tiff`,
//! `XMP-xmp`, `XMP-photoshop` and `XMP-aux` tags). Python's `parse_capture(tags, sidecar_tags)` is
//! the same merge, held to this one by the generated cases.
//!
//! The sidecar the exporter writes (`INTERFACE.md` section 7) is never read back: it holds the
//! person's edits, which are claims, and reading it would turn claims into read values.

use std::path::{Path, PathBuf};

use serde_json::{Map, Value};

use super::clock;
use super::{
    CAPTION_MAX, CAPTION_TAGS, CaptureLocation, CaptureMetadata, ExifStatus, FILE_ERROR_KEY,
    LocationPrecision, TITLE_MAX, TITLE_TAGS, first_text, keywords, location, orientation, text,
};

/// The XMP date tags of a sidecar, in the order a date is taken from.
const DATES: [&str; 3] = [
    "XMP-exif:DateTimeOriginal",
    "XMP-xmp:CreateDate",
    "XMP-photoshop:DateCreated",
];

/// The tags a read of a sidecar file asks ExifTool for. `Composite:GPSAltitude` is the signed
/// altitude; `Composite` has no latitude or longitude for XMP, whose own tags are signed decimals
/// with `-n`.
pub const SIDECAR_TAGS: [&str; 15] = [
    "XMP-exif:DateTimeOriginal",
    "XMP-xmp:CreateDate",
    "XMP-photoshop:DateCreated",
    "XMP-tiff:Make",
    "XMP-tiff:Model",
    "XMP-aux:Lens",
    "XMP-tiff:Orientation",
    "XMP-xmp:CreatorTool",
    "XMP-dc:Title",
    "XMP-dc:Description",
    "XMP-dc:Subject",
    "XMP-lr:HierarchicalSubject",
    "XMP-exif:GPSLatitude",
    "XMP-exif:GPSLongitude",
    "Composite:GPSAltitude",
];

/// Every tag a sidecar read asks for: [`SIDECAR_TAGS`] and [`FILE_ERROR_KEY`], in that order.
pub const SIDECAR_READ_TAGS: [&str; 16] = {
    let mut tags = [FILE_ERROR_KEY; 16];
    let mut i = 0;
    while i < SIDECAR_TAGS.len() {
        tags[i] = SIDECAR_TAGS[i];
        i += 1;
    }
    tags
};

/// The names a sidecar of the photo at `path` may have, in the order they are tried: the photo's
/// name without its extension plus `.xmp` (Lightroom), then the whole name plus `.xmp`
/// (darktable).
#[must_use]
pub fn sidecar_candidates(path: &Path) -> Vec<PathBuf> {
    let mut whole = path.as_os_str().to_owned();
    whole.push(".xmp");
    let mut names = vec![path.with_extension("xmp"), PathBuf::from(whole)];
    names.dedup();
    names
}

/// The first candidate that is a regular file. A link is not followed: a sidecar that points out of
/// the source folder is not read.
pub(super) async fn find(path: &Path) -> Option<PathBuf> {
    for candidate in sidecar_candidates(path) {
        let is_file = tokio::fs::symlink_metadata(&candidate)
            .await
            .is_ok_and(|m| m.is_file());
        if is_file {
            return Some(candidate);
        }
    }
    None
}

fn sidecar_location(tags: &Map<String, Value>) -> Option<CaptureLocation> {
    let latitude = tags
        .get("XMP-exif:GPSLatitude")
        .and_then(location::number)?;
    let longitude = tags
        .get("XMP-exif:GPSLongitude")
        .and_then(location::number)?;
    location::is_fix(latitude, longitude).then(|| CaptureLocation {
        latitude,
        longitude,
        altitude_m: tags.get("Composite:GPSAltitude").and_then(location::number),
        accuracy_m: None,
        heading_deg: None,
        precision: LocationPrecision::Exact,
        speed_mps: None,
        direction_ref: None,
        datum: None,
    })
}

/// `base` with what the sidecar's `sidecar_tags` say: its value beats the embedded one, field by
/// field; its date replaces the whole time (value, zone and source); a field it lacks is unchanged.
#[must_use]
pub fn merge_sidecar(
    mut base: CaptureMetadata,
    sidecar_tags: &Map<String, Value>,
) -> CaptureMetadata {
    let wanted: Map<String, Value> = SIDECAR_TAGS
        .iter()
        .filter_map(|key| Some(((*key).to_owned(), sidecar_tags.get(*key)?.clone())))
        .collect();
    let when = clock::sidecar_clock(&wanted, &DATES);
    let place = sidecar_location(&wanted);
    let words = keywords(&wanted);
    let mut changed = when.is_some() || place.is_some() || !words.is_empty();
    let mut put = |slot: &mut Option<String>, value: Option<String>| {
        if value.is_some() {
            *slot = value;
            changed = true;
        }
    };
    put(&mut base.camera_make, text(wanted.get("XMP-tiff:Make")));
    put(&mut base.camera_model, text(wanted.get("XMP-tiff:Model")));
    put(&mut base.lens_model, text(wanted.get("XMP-aux:Lens")));
    put(&mut base.software, text(wanted.get("XMP-xmp:CreatorTool")));
    put(
        &mut base.title,
        first_text(&wanted, &TITLE_TAGS, TITLE_MAX, false),
    );
    put(
        &mut base.caption,
        first_text(&wanted, &CAPTION_TAGS, CAPTION_MAX, true),
    );
    if let Some(o) = orientation(wanted.get("XMP-tiff:Orientation")) {
        base.orientation = Some(o);
        changed = true;
    }
    if !words.is_empty() {
        base.keywords_read = words;
    }
    if let Some(c) = when.as_ref() {
        base.taken_local.clone_from(&c.local);
        base.taken_utc.clone_from(&c.utc);
        base.offset_minutes = c.offset_minutes;
        base.time_source = c.source;
        base.offset_source = c.offset_source;
        base.time_precision = c.precision;
    }
    if let Some(fix) = place {
        base.location = Some(fix);
        base.has_location = true;
    }
    if !changed {
        return base;
    }
    if base.exif_status == ExifStatus::Absent
        || (base.exif_status == ExifStatus::Malformed && when.is_some())
    {
        base.exif_status = ExifStatus::Ok;
    }
    base
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn candidates_are_the_name_without_extension_then_the_whole_name() {
        let names = sidecar_candidates(Path::new("/s/a/IMG_1.jpg"));
        assert_eq!(
            names,
            [
                PathBuf::from("/s/a/IMG_1.xmp"),
                PathBuf::from("/s/a/IMG_1.jpg.xmp")
            ]
        );
        assert_eq!(
            sidecar_candidates(Path::new("/s/a/x.tar.jpg"))[0],
            PathBuf::from("/s/a/x.tar.xmp")
        );
        assert_eq!(
            sidecar_candidates(Path::new("/s/a/noext")),
            [PathBuf::from("/s/a/noext.xmp")]
        );
    }

    #[tokio::test]
    async fn the_first_regular_file_is_found_and_a_link_is_not() {
        let dir = tempfile::tempdir().unwrap();
        let photo = dir.path().join("a.jpg");
        std::fs::write(&photo, b"x").unwrap();
        assert_eq!(find(&photo).await, None);
        let outside = dir.path().join("elsewhere.txt");
        std::fs::write(&outside, b"x").unwrap();
        std::os::unix::fs::symlink(&outside, dir.path().join("a.xmp")).unwrap();
        assert_eq!(find(&photo).await, None, "a link is not a sidecar");
        std::fs::write(dir.path().join("a.jpg.xmp"), b"x").unwrap();
        assert_eq!(find(&photo).await, Some(dir.path().join("a.jpg.xmp")));
        std::fs::remove_file(dir.path().join("a.xmp")).unwrap();
        std::fs::write(dir.path().join("a.xmp"), b"x").unwrap();
        assert_eq!(find(&photo).await, Some(dir.path().join("a.xmp")));
    }

    #[test]
    fn the_read_asks_for_every_sidecar_tag_and_then_the_error_key() {
        assert_eq!(SIDECAR_READ_TAGS[..SIDECAR_TAGS.len()], SIDECAR_TAGS);
        assert_eq!(SIDECAR_READ_TAGS[SIDECAR_TAGS.len()], FILE_ERROR_KEY);
    }
}
