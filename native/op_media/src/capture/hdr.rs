//! Whether a photo is HDR, and how, read from the tags ExifTool printed for it: a port of
//! `src/domain/capture_hdr.py`, held to it by the cases of `contracts/json/capture_cases.json`.
//!
//! The order is fixed: a gain map first, then a PQ or HLG transfer characteristic of a HEIF or AVIF
//! still, then `none`. A file ExifTool printed no `File:MIMEType` for (unreadable, or an outage)
//! has no tag table, so its kind is `None`: unknown, never a guess.
//!
//! Pages read: ExifTool's `XMP-hdrgm` (Adobe gain map) and `XMP-HDRGainMap` (Apple gain map) tables
//! (<https://exiftool.org/TagNames/XMP.html>), the `QuickTime` tags `AuxiliaryImageType` and
//! `TransferCharacteristics` (<https://exiftool.org/TagNames/QuickTime.html>; the values are ITU-T
//! H.273 code points, 16 = PQ and 18 = HLG), `-ee3` for the images embedded in a file
//! (<https://exiftool.org/exiftool_pod.html#ee-NUM>). `crs:HDREditMode`, `GCamera:HDRPMakerNote` and
//! `Apple:HDRHeadroom` are never signals: they are set on files that are not HDR.

use std::path::Path;
use std::time::Duration;

use serde_json::{Map, Value};

use super::location;
use crate::exiftool::{ExifToolError, ExifToolPool};

const MIME_TAG: &str = "File:MIMEType";
/// Adobe's gain map version, in the XMP of the primary image of an Ultra HDR JPEG or a gain map AVIF.
const ADOBE_GAIN_MAP_TAG: &str = "XMP-hdrgm:Version";
/// Apple's gain map version, in the XMP of the gain map image. The gain map is the second image of
/// an Apple JPEG, so [`read_second_image`] reads the embedded images when the first read shows
/// several pictures and no other gain map signal, and merges the value under this key.
const APPLE_GAIN_MAP_TAG: &str = "XMP-HDRGainMap:HDRGainMapVersion";
const AUX_TYPE_TAG: &str = "QuickTime:AuxiliaryImageType";
const BRANDS_TAG: &str = "QuickTime:CompatibleBrands";
const TRANSFER_TAG: &str = "QuickTime:TransferCharacteristics";
/// The count of images of a JPEG's multi-picture file.
const MPF_COUNT_TAG: &str = "MPF0:NumberOfImages";

/// The tags the first read asks for besides the capture tags. They never count as "the file has a
/// capture tag": `File:MIMEType` is printed for every readable file.
pub const HDR_TAGS: [&str; 7] = [
    MIME_TAG,
    ADOBE_GAIN_MAP_TAG,
    APPLE_GAIN_MAP_TAG,
    AUX_TYPE_TAG,
    BRANDS_TAG,
    TRANSFER_TAG,
    MPF_COUNT_TAG,
];

/// The tag the read of the embedded images asks for; `-ee3` names the keys `Doc<n>:<tag>`.
const SECOND_IMAGE_TAGS: [&str; 1] = [APPLE_GAIN_MAP_TAG];
const SECOND_IMAGE_NAME: &str = "HDRGainMapVersion";
/// How long the read of the embedded images of one JPEG may take.
const SECOND_IMAGE_BOUND: Duration = Duration::from_secs(30);

const STILL_MIMES: [&str; 3] = ["image/heic", "image/heif", "image/avif"];
const PQ: f64 = 16.0;
const HLG: f64 = 18.0;
const TMAP_BRAND: &str = "tmap";
const AUX_GAIN_MAP: &str = "hdrgainmap";

fn has(tags: &Map<String, Value>, key: &str) -> bool {
    tags.get(key).is_some_and(|v| !v.is_null())
}

fn has_brand(value: Option<&Value>) -> bool {
    match value {
        Some(Value::Array(items)) => items.iter().any(is_tmap),
        Some(other) => is_tmap(other),
        None => false,
    }
}

fn is_tmap(value: &Value) -> bool {
    value.as_str().is_some_and(|b| b.trim() == TMAP_BRAND)
}

fn is_gain_map(tags: &Map<String, Value>) -> bool {
    has(tags, ADOBE_GAIN_MAP_TAG)
        || has(tags, APPLE_GAIN_MAP_TAG)
        || tags
            .get(AUX_TYPE_TAG)
            .and_then(Value::as_str)
            .is_some_and(|aux| aux.to_lowercase().contains(AUX_GAIN_MAP))
        || has_brand(tags.get(BRANDS_TAG))
}

/// `gain_map`, `pq`, `hlg` or `none` for the file `tags` describe; `None` when ExifTool printed no
/// tag table for it.
#[must_use]
pub fn hdr_kind(tags: &Map<String, Value>) -> Option<&'static str> {
    let mime = tags.get(MIME_TAG)?.as_str()?;
    if is_gain_map(tags) {
        return Some("gain_map");
    }
    if STILL_MIMES.contains(&mime.trim().to_lowercase().as_str()) {
        let transfer = tags.get(TRANSFER_TAG).and_then(location::number);
        if transfer == Some(PQ) {
            return Some("pq");
        }
        if transfer == Some(HLG) {
            return Some("hlg");
        }
    }
    Some("none")
}

/// Whether a JPEG with several pictures and no gain map signal yet may carry Apple's gain map as its
/// second image, which only a read of the embedded images shows.
#[must_use]
pub fn needs_second_image(tags: &Map<String, Value>) -> bool {
    tags.get(MPF_COUNT_TAG)
        .and_then(Value::as_f64)
        .is_some_and(|count| count > 1.0)
        && tags.get(MIME_TAG).and_then(Value::as_str) == Some("image/jpeg")
        && hdr_kind(tags) == Some("none")
}

/// Put Apple's gain map version into `tags` when any embedded image of `embedded` (the keys
/// `Doc<n>:<tag>`) has one.
pub fn merge_second_image(tags: &mut Map<String, Value>, embedded: &Map<String, Value>) {
    let found = embedded
        .iter()
        .find(|(key, value)| !value.is_null() && key.rsplit(':').next() == Some(SECOND_IMAGE_NAME));
    if let Some((_, value)) = found {
        tags.insert(APPLE_GAIN_MAP_TAG.to_owned(), value.clone());
    }
}

/// Read the embedded images of `path` into `tags` when the first read showed a JPEG that may carry
/// Apple's gain map as its second picture.
///
/// # Errors
///
/// The pool's [`ExifToolError`]; the caller treats it as the first read's own.
pub async fn read_second_image(
    pool: &ExifToolPool,
    path: &Path,
    tags: &mut Map<String, Value>,
) -> Result<(), ExifToolError> {
    if needs_second_image(tags) {
        let embedded = pool
            .read_embedded(path, &SECOND_IMAGE_TAGS, SECOND_IMAGE_BOUND)
            .await?;
        merge_second_image(tags, &embedded);
    }
    Ok(())
}
