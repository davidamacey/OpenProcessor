//! A copy of one original with the place it was taken rewritten (chapter 9, the zip export).
//!
//! The copy is made by ExifTool's `-o`, which writes the changed file under a new name and leaves
//! the source as it is (<https://exiftool.org/exiftool_pod.html#o-OUTFILE>); nothing here edits an
//! original. Two choices:
//!
//! * [`LocationChoice::Drop`] deletes every tag that says where a photo was taken: the EXIF `GPS`
//!   group (<https://exiftool.org/TagNames/GPS.html>), the `GPS*` tags of `XMP-exif`, the place
//!   names of `XMP-iptcCore` (`Location`, `CountryCode`), `XMP-iptcExt` (`LocationShown`,
//!   `LocationCreated`), `XMP-photoshop` (`City`, `State`, `Country`) and `IPTC` (`City`,
//!   `Sub-location`, `Province-State`, `Country-PrimaryLocationName`,
//!   `Country-PrimaryLocationCode`) (<https://exiftool.org/TagNames/XMP.html>,
//!   <https://exiftool.org/TagNames/IPTC.html>). Deleting a group or a tag by assigning it nothing
//!   is the documented way (<https://exiftool.org/exiftool_pod.html>, "-TAG=").
//! * [`LocationChoice::Coarse`] removes the same GPS tags and the sublocation and location names
//!   (`XMP-iptcCore:Location`, the `Sublocation`, `LocationName` and `LocationId` of the shown and
//!   created locations, `IPTC:Sub-location`), keeps city, state and country, and writes the
//!   position back to two decimals (about 1 km) in the EXIF `GPS` group, without altitude: the
//!   rule of `src/domain/location_policy.py` (`coarse_location`).
//!
//! The position is read as the signed decimal degrees of `Composite:GPSLatitude` and
//! `Composite:GPSLongitude`, which ExifTool builds from whichever group holds the fix.

use std::path::Path;

use crate::exiftool::{ExifToolError, ExifToolPool};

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
}

impl LocationChoice {
    /// The choice named `name` (`coarse` or `drop`); `keep` is not a rewrite and is refused.
    #[must_use]
    pub fn parse(name: &str) -> Option<Self> {
        match name {
            "coarse" => Some(Self::Coarse),
            "drop" => Some(Self::Drop),
            _ => None,
        }
    }
}

/// Why a copy was not made.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LocationError {
    /// A position the file holds is not a number.
    BadPosition,
    /// ExifTool did not make the file.
    ExifTool(ExifToolError),
}

impl std::fmt::Display for LocationError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::BadPosition => write!(f, "the file's position is not a number"),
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

/// The tags only `drop` removes: the sublocation of `IPTC` is removed by both, the city, state and
/// country names and codes only here.
const REMOVED_BY_DROP: [&str; 10] = [
    "-XMP-iptcCore:CountryCode=",
    "-XMP-iptcExt:LocationShown=",
    "-XMP-iptcExt:LocationCreated=",
    "-XMP-photoshop:City=",
    "-XMP-photoshop:State=",
    "-XMP-photoshop:Country=",
    "-IPTC:City=",
    "-IPTC:Province-State=",
    "-IPTC:Country-PrimaryLocationName=",
    "-IPTC:Country-PrimaryLocationCode=",
];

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

/// The assignments of a copy: the removals of `choice`, and for `coarse` the rounded `position`
/// (the unrounded fix of the file, if it has one) as EXIF `GPS` tags.
///
/// # Errors
///
/// [`LocationError::BadPosition`] for a position out of range.
pub fn assignments(
    choice: LocationChoice,
    position: Option<(f64, f64)>,
) -> Result<Vec<String>, LocationError> {
    let mut out: Vec<String> = REMOVED_BY_BOTH.iter().map(|t| (*t).to_owned()).collect();
    out.push(IPTC_SUBLOCATION.to_owned());
    match choice {
        LocationChoice::Drop => out.extend(REMOVED_BY_DROP.iter().map(|t| (*t).to_owned())),
        LocationChoice::Coarse => {
            let rounded = match position {
                Some((lat, lon)) => round_position(lat, lon)?,
                None => None,
            };
            if let Some((lat, lon)) = rounded {
                let places = COARSE_DECIMALS;
                out.push(format!("-GPS:GPSLatitude={:.places$}", lat.abs()));
                out.push(format!(
                    "-GPS:GPSLatitudeRef={}",
                    if lat < 0.0 { "S" } else { "N" }
                ));
                out.push(format!("-GPS:GPSLongitude={:.places$}", lon.abs()));
                out.push(format!(
                    "-GPS:GPSLongitudeRef={}",
                    if lon < 0.0 { "W" } else { "E" }
                ));
            }
        }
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

/// Write a copy of the file at `source` to `out` (which must not exist) with its place rewritten
/// as `choice` says. The source is read, never written.
///
/// # Errors
///
/// [`LocationError::BadPosition`] for a position the file holds that is not a number;
/// [`LocationError::ExifTool`] when ExifTool could not read the position or did not make the
/// copy (a format it cannot write).
pub async fn rewrite_copy(
    pool: &ExifToolPool,
    source: &Path,
    out: &Path,
    choice: LocationChoice,
) -> Result<(), LocationError> {
    let position = match choice {
        LocationChoice::Coarse => read_position(pool, source).await?,
        LocationChoice::Drop => None,
    };
    let assignments = assignments(choice, position)?;
    pool.write_copy(source, out, &assignments).await?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    const GROUPS_OF_A_DROP: [&str; 13] = [
        "-GPS:all=",
        "-XMP-exif:GPS*=",
        "-XMP-iptcCore:Location=",
        "-XMP-iptcExt:LocationShown=",
        "-XMP-iptcExt:LocationCreated=",
        "-XMP-photoshop:City=",
        "-XMP-photoshop:State=",
        "-XMP-photoshop:Country=",
        "-IPTC:City=",
        "-IPTC:Sub-location=",
        "-IPTC:Province-State=",
        "-IPTC:Country-PrimaryLocationName=",
        "-XMP-iptcCore:CountryCode=",
    ];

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
    fn a_drop_removes_every_group_that_locates_a_photo_and_writes_nothing() {
        let got = assignments(LocationChoice::Drop, Some((48.123, -122.987))).unwrap();
        for tag in GROUPS_OF_A_DROP {
            assert!(got.iter().any(|a| a == tag), "{tag} is not removed");
        }
        assert!(
            got.iter().all(|a| a.ends_with('=')),
            "a drop assigns no value: {got:?}"
        );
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
