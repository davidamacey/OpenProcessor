//! A copy of one original with the place it was taken rewritten (chapter 9, the zip export).
//!
//! The copy is made by ExifTool's `-o`, which writes the changed file under a new name and leaves
//! the source as it is (<https://exiftool.org/exiftool_pod.html#o-OUTFILE>); nothing here edits an
//! original. Two choices:
//!
//! * [`LocationChoice::Drop`] deletes every tag ExifTool files under its family-2 group `Location`
//!   (`-Location:all=`; the EXIF `GPS` group, the place tags of `XMP-exif`, `XMP-iptcCore`,
//!   `XMP-iptcExt`, `XMP-photoshop` and `IPTC`, and the others it knows of;
//!   <https://exiftool.org/exiftool_pod.html>, "Family 2 groups" and "-TAG=": a group is deleted by
//!   assigning it nothing). ExifTool cannot write every format or every maker note, so the copy is
//!   then read back and [`rewrite_copy`] refuses it ([`LocationError::LocationRemains`]) while
//!   any `Location` tag, a derived `Composite:GPS*` one included, is still in it.
//! * [`LocationChoice::Coarse`] removes the same GPS tags and the sublocation and location names
//!   (`XMP-iptcCore:Location`, the `Sublocation`, `LocationName` and `LocationId` of the shown and
//!   created locations, `IPTC:Sub-location`), keeps city, state and country, and writes the
//!   position back to two decimals (about 1 km) in the EXIF `GPS` group, without altitude: the
//!   rule of `src/domain/location_policy.py` (`coarse_location`).
//!
//! * [`LocationChoice::Strip`] removes every tag and keeps only the colour profile and the
//!   orientation (an allow-list copy, [`allow_list`]); it is refused ([`LocationError::DetailsRemain`])
//!   while the copy holds anything else.
//!
//! [`share_copy`] makes the allow-list form of `coarse` and `drop` for a share: every tag removed,
//! then only what the choice serves (date and time, camera, lens, exposure and, for `coarse`, the
//! town and above and a position to two decimals) copied back, read back and refused otherwise.
//! The owner's own `coarse` and `drop` copies ([`rewrite_copy`]) rewrite only the place.
//!
//! The position is read as the signed decimal degrees of `Composite:GPSLatitude` and
//! `Composite:GPSLongitude`, which ExifTool builds from whichever group holds the fix.

use std::path::Path;

use crate::exiftool::{ExifToolError, ExifToolPool};
use crate::sidecar::allow_list::{self, Served};

/// Decimals kept by [`LocationChoice::Coarse`]; `COARSE_DECIMALS` of `src/domain/location_policy.py`.
pub const COARSE_DECIMALS: usize = 2;

/// The tags that give a photo's position as signed decimal degrees.
const POSITION_TAGS: [&str; 2] = ["Composite:GPSLatitude", "Composite:GPSLongitude"];

/// What the copy says about where the photo was taken.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LocationChoice {
    /// The position rounded to two decimals; sublocation and location names removed.
    Coarse,
    /// No position and no place name.
    Drop,
    /// No detail at all: the picture, its colour profile and its orientation.
    Strip,
}

impl LocationChoice {
    /// The choice named `name` (`coarse`, `drop` or `strip`); `keep` is not a rewrite and is refused.
    #[must_use]
    pub fn parse(name: &str) -> Option<Self> {
        match name {
            "coarse" => Some(Self::Coarse),
            "drop" => Some(Self::Drop),
            "strip" => Some(Self::Strip),
            _ => None,
        }
    }
}

/// Why a copy was not made.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LocationError {
    /// A position the file holds is not a number.
    BadPosition,
    /// The copy of a `drop` still holds these tags (family 1 name, as ExifTool lists them).
    LocationRemains(Vec<String>),
    /// The copy of an allow-list choice still holds these tags (family 1 name, as ExifTool lists
    /// them): tags that are neither the container's structure nor served.
    DetailsRemain(Vec<String>),
    /// ExifTool did not make the file.
    ExifTool(ExifToolError),
}

impl std::fmt::Display for LocationError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::BadPosition => write!(f, "the file's position is not a number"),
            Self::LocationRemains(tags) => {
                write!(f, "the copy still holds a place: {}", tags.join(", "))
            }
            Self::DetailsRemain(tags) => {
                write!(f, "the copy still holds details: {}", tags.join(", "))
            }
            Self::ExifTool(e) => write!(f, "{e}"),
        }
    }
}

impl std::error::Error for LocationError {}

impl From<ExifToolError> for LocationError {
    fn from(error: ExifToolError) -> Self {
        Self::ExifTool(error)
    }
}

/// The tags removed by both choices: every GPS tag of the EXIF `GPS` group and of `XMP-exif`, and
/// the sublocation and location names.
const REMOVED_BY_BOTH: [&str; 9] = [
    "-GPS:all=",
    "-XMP-exif:GPS*=",
    "-XMP-iptcCore:Location=",
    "-XMP-iptcExt:LocationShownSublocation=",
    "-XMP-iptcExt:LocationShownLocationName=",
    "-XMP-iptcExt:LocationShownLocationId=",
    "-XMP-iptcExt:LocationCreatedSublocation=",
    "-XMP-iptcExt:LocationCreatedLocationName=",
    "-XMP-iptcExt:LocationCreatedLocationId=",
];

/// What only `drop` removes: every tag of ExifTool's family-2 group `Location`, which holds the city,
/// state and country names too (the sublocation names are removed by both).
const REMOVED_BY_DROP: &str = "-Location:all=";

/// What the read-back of a `drop` copy asks for: the same group, derived `Composite` tags included.
const LOCATION_GROUP: [&str; 1] = ["Location:all"];

/// `-IPTC:Sub-location=`, removed by both choices.
const IPTC_SUBLOCATION: &str = "-IPTC:Sub-location=";

/// The position `lat`, `lon` rounded to [`COARSE_DECIMALS`], or `None` when rounding lands on
/// (0, 0), which is no location (`coarse_location` of `src/domain/location_policy.py`).
///
/// # Errors
///
/// [`LocationError::BadPosition`] when a value is not a finite number inside the range of a
/// latitude or longitude.
pub fn round_position(lat: f64, lon: f64) -> Result<Option<(f64, f64)>, LocationError> {
    if !lat.is_finite() || !lon.is_finite() || lat.abs() > 90.0 || lon.abs() > 180.0 {
        return Err(LocationError::BadPosition);
    }
    let round = |v: f64| {
        format!("{v:.COARSE_DECIMALS$}")
            .parse::<f64>()
            .map_err(|_| LocationError::BadPosition)
    };
    let (lat, lon) = (round(lat)?, round(lon)?);
    Ok(if lat == 0.0 && lon == 0.0 {
        None
    } else {
        Some((lat, lon))
    })
}

/// The position as the EXIF `GPS` assignments of a copy: two decimals, hemisphere in the `Ref` tags.
fn position_assignments(lat: f64, lon: f64) -> Vec<String> {
    let places = COARSE_DECIMALS;
    vec![
        format!("-GPS:GPSLatitude={:.places$}", lat.abs()),
        format!("-GPS:GPSLatitudeRef={}", if lat < 0.0 { "S" } else { "N" }),
        format!("-GPS:GPSLongitude={:.places$}", lon.abs()),
        format!("-GPS:GPSLongitudeRef={}", if lon < 0.0 { "W" } else { "E" }),
    ]
}

/// The rounded `position` of a `coarse` copy, `None` for a file with no position or one that
/// rounds to (0, 0).
fn rounded_position(position: Option<(f64, f64)>) -> Result<Option<(f64, f64)>, LocationError> {
    match position {
        Some((lat, lon)) => round_position(lat, lon),
        None => Ok(None),
    }
}

/// What an allow-list copy of `choice` serves.
fn served_by(choice: LocationChoice) -> Served {
    match choice {
        LocationChoice::Strip => Served::Nothing,
        LocationChoice::Drop => Served::Taken,
        LocationChoice::Coarse => Served::TakenWithTown,
    }
}

/// The assignments of the owner's copy: the removals of `choice`, and for `coarse` the rounded
/// `position` (the unrounded fix of the file, if it has one) as EXIF `GPS` tags. A `strip` is
/// the allow-list copy of [`share_assignments`] that serves nothing.
///
/// # Errors
///
/// [`LocationError::BadPosition`] for a position out of range.
pub fn assignments(
    choice: LocationChoice,
    position: Option<(f64, f64)>,
) -> Result<Vec<String>, LocationError> {
    if choice == LocationChoice::Strip {
        return share_assignments(choice, position);
    }
    let mut out: Vec<String> = REMOVED_BY_BOTH.iter().map(|t| (*t).to_owned()).collect();
    out.push(IPTC_SUBLOCATION.to_owned());
    match choice {
        LocationChoice::Drop => out.push(REMOVED_BY_DROP.to_owned()),
        LocationChoice::Coarse => {
            if let Some((lat, lon)) = rounded_position(position)? {
                out.extend(position_assignments(lat, lon));
            }
        }
        LocationChoice::Strip => {}
    }
    Ok(out)
}

/// The assignments of an allow-list copy: every tag removed, then what `choice` serves copied back
/// from the original ([`allow_list::arguments`]), and for `coarse` the rounded `position` written.
///
/// # Errors
///
/// [`LocationError::BadPosition`] for a position out of range.
pub fn share_assignments(
    choice: LocationChoice,
    position: Option<(f64, f64)>,
) -> Result<Vec<String>, LocationError> {
    let mut out = allow_list::arguments(served_by(choice));
    if choice == LocationChoice::Coarse
        && let Some((lat, lon)) = rounded_position(position)?
    {
        out.extend(position_assignments(lat, lon));
    }
    Ok(out)
}

/// The signed position the file at `source` holds, `None` when it holds none.
async fn read_position(
    pool: &ExifToolPool,
    source: &Path,
) -> Result<Option<(f64, f64)>, LocationError> {
    let tags = pool.read(source, &POSITION_TAGS).await?;
    match (
        tags.get(POSITION_TAGS[0])
            .and_then(serde_json::Value::as_f64),
        tags.get(POSITION_TAGS[1])
            .and_then(serde_json::Value::as_f64),
    ) {
        (Some(lat), Some(lon)) => Ok(Some((lat, lon))),
        (None, None) => Ok(None),
        _ => Err(LocationError::BadPosition),
    }
}

/// How much of the original's other tags a copy keeps.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Details {
    /// Only the place is rewritten; every other tag stays (the owner's `coarse` and `drop`).
    PlaceOnly,
    /// Every tag is removed and only what the choice serves is copied back (a share, and `strip`).
    AllowList,
}

/// Write a copy of the file at `source` to `out` (which must not exist) with its place rewritten
/// as `choice` says; a `strip` removes every tag. The source is read, never written.
///
/// # Errors
///
/// [`LocationError::BadPosition`] for a position the file holds that is not a number;
/// [`LocationError::ExifTool`] when ExifTool could not read the position or did not make the
/// copy (a format it cannot write); [`LocationError::LocationRemains`] when a `drop` copy still
/// holds a place and [`LocationError::DetailsRemain`] when a `strip` copy still holds a detail
/// (the file at `out` is left for the caller to remove).
pub async fn rewrite_copy(
    pool: &ExifToolPool,
    source: &Path,
    out: &Path,
    choice: LocationChoice,
) -> Result<(), LocationError> {
    let details = if choice == LocationChoice::Strip {
        Details::AllowList
    } else {
        Details::PlaceOnly
    };
    make_copy(pool, source, out, choice, details).await
}

/// Write the allow-list copy of the file at `source` to `out` for a share: every tag removed, then
/// only what `choice` serves, the colour profile and the orientation put back, and the copy read
/// back and refused while it holds anything else. The source is read, never written.
///
/// # Errors
///
/// As [`rewrite_copy`], with [`LocationError::DetailsRemain`] for every choice.
pub async fn share_copy(
    pool: &ExifToolPool,
    source: &Path,
    out: &Path,
    choice: LocationChoice,
) -> Result<(), LocationError> {
    make_copy(pool, source, out, choice, Details::AllowList).await
}

async fn make_copy(
    pool: &ExifToolPool,
    source: &Path,
    out: &Path,
    choice: LocationChoice,
    details: Details,
) -> Result<(), LocationError> {
    let position = match choice {
        LocationChoice::Coarse => read_position(pool, source).await?,
        LocationChoice::Drop | LocationChoice::Strip => None,
    };
    let assignments = match details {
        Details::PlaceOnly => assignments(choice, position)?,
        Details::AllowList => share_assignments(choice, position)?,
    };
    pool.write_copy(source, out, &assignments).await?;
    match details {
        Details::AllowList => {
            let left = allow_list::leftovers(&pool.read_everything(out).await?, served_by(choice));
            if !left.is_empty() {
                return Err(LocationError::DetailsRemain(left));
            }
        }
        Details::PlaceOnly if choice == LocationChoice::Drop => {
            let left = remaining(&pool.read(out, &LOCATION_GROUP).await?);
            if !left.is_empty() {
                return Err(LocationError::LocationRemains(left));
            }
        }
        Details::PlaceOnly => {}
    }
    Ok(())
}

/// The tag names a read-back of [`LOCATION_GROUP`] answered, sorted (`SourceFile` is not a tag).
fn remaining(tags: &serde_json::Map<String, serde_json::Value>) -> Vec<String> {
    let mut names: Vec<String> = tags
        .keys()
        .filter(|k| k.as_str() != "SourceFile")
        .cloned()
        .collect();
    names.sort();
    names
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_coarse_and_drop_are_rewrites() {
        assert_eq!(
            LocationChoice::parse("coarse"),
            Some(LocationChoice::Coarse)
        );
        assert_eq!(LocationChoice::parse("drop"), Some(LocationChoice::Drop));
        for other in ["keep", "", "Drop", "coarse "] {
            assert_eq!(LocationChoice::parse(other), None, "{other:?}");
        }
    }

    #[test]
    fn a_strip_is_a_rewrite_with_its_own_name() {
        assert_eq!(LocationChoice::parse("strip"), Some(LocationChoice::Strip));
        assert_eq!(LocationChoice::parse("Strip"), None);
    }

    #[test]
    fn a_strip_removes_everything_and_copies_back_the_profile_and_the_orientation_only() {
        let got = assignments(LocationChoice::Strip, Some((48.1, -122.9))).unwrap();
        assert_eq!(got[0], "-all=");
        let from = got.iter().position(|a| a == "-tagsFromFile").unwrap();
        assert_eq!(
            &got[from..],
            ["-tagsFromFile", "@", "-icc_profile", "-orientation"]
        );
        assert!(got.iter().all(|a| !a.starts_with("-GPS:GPSL")), "{got:?}");
    }

    #[test]
    fn a_share_drop_serves_the_camera_and_the_time_and_writes_no_position() {
        let got = share_assignments(LocationChoice::Drop, Some((48.1, -122.9))).unwrap();
        assert_eq!(got[0], "-all=");
        assert!(got.iter().any(|a| a == "-DateTimeOriginal"), "{got:?}");
        assert!(got.iter().any(|a| a == "-Model"), "{got:?}");
        assert!(
            got.iter()
                .all(|a| !a.starts_with("-GPS") && !a.contains("City")),
            "{got:?}"
        );
        let from = got.iter().position(|a| a == "-tagsFromFile").unwrap();
        assert!(
            got[from..].iter().all(|a| !a.contains("Serial")),
            "no serial number is copied back: {got:?}"
        );
    }

    #[test]
    fn a_share_coarse_serves_the_town_and_writes_the_rounded_position_after_the_copy() {
        let got =
            share_assignments(LocationChoice::Coarse, Some((48.123_456, -122.987_654))).unwrap();
        assert!(got.iter().any(|a| a == "-IPTC:City"), "{got:?}");
        let copied = got.iter().position(|a| a == "-tagsFromFile").unwrap();
        let written = got
            .iter()
            .position(|a| a == "-GPS:GPSLatitude=48.12")
            .unwrap();
        assert!(
            written > copied,
            "the rounded position is written after the copy: {got:?}"
        );
        for expected in [
            "-GPS:GPSLatitudeRef=N",
            "-GPS:GPSLongitude=122.99",
            "-GPS:GPSLongitudeRef=W",
        ] {
            assert!(got.iter().any(|a| a == expected), "{expected}");
        }
        let none = share_assignments(LocationChoice::Coarse, None).unwrap();
        assert!(none.iter().all(|a| !a.starts_with("-GPS:GPSL")), "{none:?}");
    }

    #[test]
    fn the_owners_coarse_and_drop_are_not_allow_lists() {
        for choice in [LocationChoice::Coarse, LocationChoice::Drop] {
            let got = assignments(choice, None).unwrap();
            assert!(
                !got.iter().any(|a| a == "-all=" || a == "-tagsFromFile"),
                "{got:?}"
            );
        }
    }

    #[test]
    fn a_refused_strip_names_the_details_that_remain() {
        let shown =
            LocationError::DetailsRemain(vec!["IFD0:Make".to_owned(), "XMP-dc:Title".to_owned()])
                .to_string();
        assert!(
            shown.contains("IFD0:Make") && shown.contains("XMP-dc:Title"),
            "{shown}"
        );
    }

    #[test]
    fn a_drop_removes_the_whole_location_group_and_writes_nothing() {
        let got = assignments(LocationChoice::Drop, Some((48.123, -122.987))).unwrap();
        for tag in [
            "-Location:all=",
            "-GPS:all=",
            "-XMP-exif:GPS*=",
            "-IPTC:Sub-location=",
        ] {
            assert!(got.iter().any(|a| a == tag), "{tag} is not removed");
        }
        assert!(
            got.iter().all(|a| a.ends_with('=')),
            "a drop assigns no value: {got:?}"
        );
    }

    #[test]
    fn a_coarse_copy_does_not_remove_the_whole_location_group() {
        let got = assignments(LocationChoice::Coarse, None).unwrap();
        assert!(!got.iter().any(|a| a == "-Location:all="), "{got:?}");
    }

    #[test]
    fn the_read_back_names_every_tag_left_and_not_the_source_file() {
        let none: serde_json::Map<String, serde_json::Value> =
            serde_json::from_str(r#"{"SourceFile": "x.jpg"}"#).unwrap();
        assert!(remaining(&none).is_empty());
        let some: serde_json::Map<String, serde_json::Value> = serde_json::from_str(
            r#"{"SourceFile": "x.jpg", "IPTC:ContentLocationName": "Lake", "GPS:GPSLatitude": 1.0}"#,
        )
        .unwrap();
        assert_eq!(
            remaining(&some),
            ["GPS:GPSLatitude", "IPTC:ContentLocationName"]
        );
        let shown = LocationError::LocationRemains(remaining(&some)).to_string();
        assert!(shown.contains("IPTC:ContentLocationName"), "{shown}");
    }

    #[test]
    fn a_coarse_copy_keeps_city_state_and_country_and_writes_two_decimals() {
        let got = assignments(LocationChoice::Coarse, Some((48.123_456, -122.987_654))).unwrap();
        for kept in [
            "-XMP-photoshop:City=",
            "-XMP-photoshop:State=",
            "-XMP-photoshop:Country=",
            "-IPTC:City=",
            "-IPTC:Province-State=",
            "-IPTC:Country-PrimaryLocationName=",
            "-XMP-iptcCore:CountryCode=",
        ] {
            assert!(!got.iter().any(|a| a == kept), "{kept} must stay");
        }
        for removed in [
            "-GPS:all=",
            "-XMP-exif:GPS*=",
            "-XMP-iptcCore:Location=",
            "-IPTC:Sub-location=",
            "-XMP-iptcExt:LocationShownSublocation=",
            "-XMP-iptcExt:LocationCreatedSublocation=",
        ] {
            assert!(got.iter().any(|a| a == removed), "{removed} must go");
        }
        for written in [
            "-GPS:GPSLatitude=48.12",
            "-GPS:GPSLatitudeRef=N",
            "-GPS:GPSLongitude=122.99",
            "-GPS:GPSLongitudeRef=W",
        ] {
            assert!(got.iter().any(|a| a == written), "{written} is missing");
        }
    }

    #[test]
    fn a_coarse_copy_of_a_photo_with_no_position_writes_none() {
        let got = assignments(LocationChoice::Coarse, None).unwrap();
        assert!(got.iter().all(|a| !a.starts_with("-GPS:GPSL")), "{got:?}");
    }

    #[test]
    fn rounding_is_two_decimals_and_a_position_that_rounds_to_zero_is_none() {
        assert_eq!(
            round_position(-33.865_143, 151.209_9).unwrap(),
            Some((-33.87, 151.21))
        );
        assert_eq!(round_position(0.004, -0.004).unwrap(), None);
        assert_eq!(round_position(0.004, 10.0).unwrap(), Some((0.0, 10.0)));
        for (lat, lon) in [
            (91.0, 0.0),
            (0.0, 181.0),
            (f64::NAN, 0.0),
            (0.0, f64::INFINITY),
        ] {
            assert_eq!(round_position(lat, lon), Err(LocationError::BadPosition));
        }
    }

    #[test]
    fn a_negative_zero_latitude_is_north() {
        let got = assignments(LocationChoice::Coarse, Some((-0.001, 10.5))).unwrap();
        assert!(got.iter().any(|a| a == "-GPS:GPSLatitude=0.00"), "{got:?}");
        assert!(got.iter().any(|a| a == "-GPS:GPSLatitudeRef=N"), "{got:?}");
    }
}
