//! The capture document: [`CaptureMetadata`] as the dictionary Python's `dataclasses.asdict`
//! gives `src.domain.capture_metadata.CaptureMetadata`, the `expected` form of
//! `contracts/json/capture_cases.json`. It is lossless: a client rebuilds the same
//! `CaptureMetadata` from it, and applies the location policy afterwards.

use serde_json::{Value, json};

use super::{
    CaptureLocation, CaptureMetadata, DirectionRef, ExifStatus, FaceRegion, LocationPrecision,
    OffsetSource, RegionSource, TimePrecision, TimeSource,
};

fn float(value: Option<f64>) -> Value {
    value.map_or(Value::Null, |v| json!(v))
}

fn region(r: &FaceRegion) -> Value {
    json!({
        "name": r.name,
        "source": match r.source {
            RegionSource::Mwg => "mwg",
            RegionSource::Mp => "mp",
        },
        "x": r.x,
        "y": r.y,
        "w": r.w,
        "h": r.h,
        "applied_w": r.applied.map(|(w, _)| w),
        "applied_h": r.applied.map(|(_, h)| h),
    })
}

fn location(fix: &CaptureLocation) -> Value {
    json!({
        "latitude": fix.latitude,
        "longitude": fix.longitude,
        "altitude_m": float(fix.altitude_m),
        "accuracy_m": float(fix.accuracy_m),
        "heading_deg": float(fix.heading_deg),
        "precision": match fix.precision {
            LocationPrecision::Exact => "exact",
            LocationPrecision::Coarse => "coarse",
        },
        "speed_mps": float(fix.speed_mps),
        "direction_ref": fix.direction_ref.map(|r| match r {
            DirectionRef::True => "T",
            DirectionRef::Magnetic => "M",
        }),
        "datum": fix.datum,
    })
}

/// The capture document of `meta`: every field of the Python dataclass, `null` where it is
/// absent, `location` a nested object or `null`.
#[must_use]
pub fn capture_document(meta: &CaptureMetadata) -> Value {
    json!({
        "exif_status": match meta.exif_status {
            ExifStatus::Ok => "ok",
            ExifStatus::Absent => "absent",
            ExifStatus::Malformed => "malformed",
            ExifStatus::Unknown => "unknown",
        },
        "parser": meta.parser,
        "taken_local": meta.taken_local,
        "taken_utc": meta.taken_utc,
        "offset_minutes": meta.offset_minutes,
        "time_source": match meta.time_source {
            TimeSource::ExifOriginal => "exif_original",
            TimeSource::ExifDigitized => "exif_digitized",
            TimeSource::GpsUtc => "gps_utc",
            TimeSource::Container => "container",
            TimeSource::Sidecar => "sidecar",
            TimeSource::None => "none",
        },
        "offset_source": match meta.offset_source {
            OffsetSource::ExifOffset => "exif_offset",
            OffsetSource::GpsUtcDelta => "gps_utc_delta",
            OffsetSource::ContainerOffset => "container_offset",
            OffsetSource::MakeTable => "make_table",
            OffsetSource::None => "none",
        },
        "time_precision": meta.time_precision.map(|p| match p {
            TimePrecision::Subsecond => "subsecond",
            TimePrecision::Second => "second",
        }),
        "camera_make": meta.camera_make,
        "camera_model": meta.camera_model,
        "lens_model": meta.lens_model,
        "focal_length_mm": float(meta.focal_length_mm),
        "focal_length_35mm": float(meta.focal_length_35mm),
        "orientation": meta.orientation,
        "location": meta.location.as_ref().map_or(Value::Null, location),
        "has_location": meta.has_location,
        "camera_serial": meta.camera_serial,
        "software": meta.software,
        "title": meta.title,
        "caption": meta.caption,
        "keywords_read": meta.keywords_read,
        "exported_edits": meta.exported_edits,
        "face_regions": meta.face_regions.iter().map(region).collect::<Vec<_>>(),
        "projection": meta.projection,
        "content_identifier": meta.content_identifier,
        "hdr_kind": meta.hdr_kind,
    })
}
