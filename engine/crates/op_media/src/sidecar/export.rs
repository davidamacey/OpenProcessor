//! A copy of one photo for a file that leaves the app: its place rewritten as the export's location
//! choice says and, where the person allows it, tags written into it (plan 17 section 9).
//!
//! One ExifTool run writes the copy with `-o`, which creates a new file and never touches the source
//! (<https://exiftool.org/exiftool_pod.html#o-OUTFILE>): the removals of the choice
//! ([`crate::sidecar::location`]), the position, and the tags, in that order, so a tag is written after
//! the removal that could have taken it. The source is read, never written; the caller owns the folder
//! of `out` (value files of multi-line tags are made beside it) and removes it.
//!
//! The request carries the rules of the choice, and a request that breaks one is refused before
//! ExifTool runs:
//!
//! * `strip` and an allow-list copy (a share's) write no tag and no position;
//! * `drop` writes no position;
//! * `keep` must have something to write (a copy with nothing to say is the source's own bytes, which
//!   the caller sends without a copy);
//! * the tags are the names of [`COPY_TAGS`](crate::sidecar::COPY_TAGS) and no others, so a place tag
//!   cannot arrive as a tag.
//!
//! The copy is then read back: a `drop` for any tag of the family-2 group `Location`, a `strip` or an
//! allow-list copy for any tag the choice does not serve; a copy that still holds one is refused.

use std::path::Path;

use crate::exiftool::ExifToolPool;
use crate::sidecar::location::{
    LOCATION_GROUP, LocationChoice, LocationError, assignments, read_position, remaining,
    round_position, served_by, share_assignments,
};
use crate::sidecar::{TagValues, allow_list, check_copy_tags, tag_assignments};

/// Decimals of a position kept as it is (`keep`): about 0.1 m.
const KEEP_DECIMALS: usize = 6;

/// A position in signed decimal degrees, the altitude in metres above sea level (negative below).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Position {
    /// Latitude, -90 to 90.
    pub latitude: f64,
    /// Longitude, -180 to 180.
    pub longitude: f64,
    /// Altitude in metres; only `keep` writes it.
    pub altitude_m: Option<f64>,
}

/// What to make of one source file.
#[derive(Debug, Clone, PartialEq)]
pub struct ExportRequest {
    /// What the copy says about the place.
    pub choice: LocationChoice,
    /// A share's copy: every tag removed and only what the choice serves copied back.
    pub allow_list: bool,
    /// The stored position of the photo. `keep` writes it, `coarse` writes it rounded (without it the
    /// file's own position is read and rounded); a source that holds no EXIF (a burned copy) needs it.
    pub position: Option<Position>,
    /// The tags to write, names from [`COPY_TAGS`](crate::sidecar::COPY_TAGS).
    pub tags: TagValues,
}

impl ExportRequest {
    /// A copy that rewrites only the place (the owner's `coarse`, `drop` or `strip`).
    #[must_use]
    pub fn place_only(choice: LocationChoice) -> Self {
        Self {
            choice,
            allow_list: false,
            position: None,
            tags: TagValues::new(),
        }
    }

    /// The allow-list copy of a share.
    #[must_use]
    pub fn allow_list(choice: LocationChoice) -> Self {
        Self {
            allow_list: true,
            ..Self::place_only(choice)
        }
    }

    /// Whether the copy is read back for what the choice serves (every tag that is not served is a
    /// refusal) and removes every tag first.
    fn is_allow_list(&self) -> bool {
        self.allow_list || self.choice == LocationChoice::Strip
    }
}

/// Check the rules of the request before anything runs.
///
/// # Errors
///
/// [`LocationError::Refused`] naming the broken rule, [`LocationError::Tags`] for a tag outside the
/// list or a value out of bounds, [`LocationError::BadPosition`] for a position out of range.
pub fn check_request(request: &ExportRequest) -> Result<(), LocationError> {
    if request.allow_list && request.choice == LocationChoice::Keep {
        return Err(LocationError::Refused(
            "a keep copy is not an allow-list copy",
        ));
    }
    if request.is_allow_list() && (!request.tags.is_empty() || request.position.is_some()) {
        return Err(LocationError::Refused(
            "a strip or allow-list copy writes no tag and no position",
        ));
    }
    if request.choice == LocationChoice::Drop && request.position.is_some() {
        return Err(LocationError::Refused("a drop copy writes no position"));
    }
    if request.choice == LocationChoice::Keep
        && request.tags.is_empty()
        && request.position.is_none()
    {
        return Err(LocationError::Refused("a keep copy with nothing to write"));
    }
    check_copy_tags(&request.tags).map_err(LocationError::Tags)?;
    if let Some(p) = request.position {
        round_position(p.latitude, p.longitude)?;
    }
    Ok(())
}

/// The position `keep` writes: the EXIF `GPS` tags with the hemisphere in the `Ref` tags, the altitude
/// when there is one, and the position the file's XMP carried removed so no stale copy remains.
fn keep_position(position: Position) -> Vec<String> {
    let places = KEEP_DECIMALS;
    let mut out = vec![
        "-XMP-exif:GPS*=".to_owned(),
        format!("-GPS:GPSLatitude={:.places$}", position.latitude.abs()),
        format!(
            "-GPS:GPSLatitudeRef={}",
            if position.latitude < 0.0 { "S" } else { "N" }
        ),
        format!("-GPS:GPSLongitude={:.places$}", position.longitude.abs()),
        format!(
            "-GPS:GPSLongitudeRef={}",
            if position.longitude < 0.0 { "W" } else { "E" }
        ),
    ];
    if let Some(altitude) = position.altitude_m.filter(|a| a.is_finite()) {
        out.push(format!("-GPS:GPSAltitude={:.3}", altitude.abs()));
        out.push(format!(
            "-GPS:GPSAltitudeRef={}",
            if altitude < 0.0 { "1" } else { "0" }
        ));
    }
    out
}

/// The place assignments of the request: the removals of the choice and the position it writes.
async fn place_assignments(
    pool: &ExifToolPool,
    source: &Path,
    request: &ExportRequest,
) -> Result<Vec<String>, LocationError> {
    let stored = request.position.map(|p| (p.latitude, p.longitude));
    if request.is_allow_list() {
        let file = match request.choice {
            LocationChoice::Coarse => read_position(pool, source).await?,
            _ => None,
        };
        return share_assignments(request.choice, file);
    }
    match request.choice {
        LocationChoice::Coarse => {
            let position = match stored {
                Some(_) => stored,
                None => read_position(pool, source).await?,
            };
            assignments(request.choice, position)
        }
        LocationChoice::Keep => Ok(request.position.map_or_default(keep_position)),
        LocationChoice::Drop | LocationChoice::Strip => assignments(request.choice, None),
    }
}

/// Write the copy of the file at `source` to `out` (which must not exist) as `request` says. The
/// source is read, never written.
///
/// # Errors
///
/// A [`check_request`] error before ExifTool runs; [`LocationError::ExifTool`] when ExifTool could not
/// read the position or did not make the copy (a format it cannot write); [`LocationError::Io`] for a
/// value file; [`LocationError::LocationRemains`] when a `drop` copy still holds a place and
/// [`LocationError::DetailsRemain`] when a `strip` or allow-list copy still holds a detail (the file
/// at `out` is left for the caller to remove).
pub async fn export_copy(
    pool: &ExifToolPool,
    source: &Path,
    out: &Path,
    request: &ExportRequest,
) -> Result<(), LocationError> {
    check_request(request)?;
    let mut arguments = place_assignments(pool, source, request).await?;
    if !request.tags.is_empty() {
        let scratch = out.parent().unwrap_or_else(|| Path::new("."));
        arguments.extend(
            tag_assignments(scratch, &request.tags)
                .await
                .map_err(|e| LocationError::Io(e.to_string()))?,
        );
    }
    pool.write_copy(source, out, &arguments).await?;
    if request.is_allow_list() {
        let served = served_by(request.choice).ok_or(LocationError::Refused(
            "a keep copy is not an allow-list copy",
        ))?;
        let left = allow_list::leftovers(&pool.read_everything(out).await?, served);
        if !left.is_empty() {
            return Err(LocationError::DetailsRemain(left));
        }
    } else if request.choice == LocationChoice::Drop {
        let left = remaining(&pool.read(out, &LOCATION_GROUP).await?);
        if !left.is_empty() {
            return Err(LocationError::LocationRemains(left));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tags(pairs: &[(&str, &str)]) -> TagValues {
        pairs
            .iter()
            .map(|(k, v)| ((*k).to_owned(), vec![(*v).to_owned()]))
            .collect()
    }

    fn keep_with(pairs: &[(&str, &str)]) -> ExportRequest {
        ExportRequest {
            tags: tags(pairs),
            ..ExportRequest::place_only(LocationChoice::Keep)
        }
    }

    #[test]
    fn a_strip_or_allow_list_copy_writes_no_tag_and_no_position() {
        let mut strip = ExportRequest::place_only(LocationChoice::Strip);
        assert_eq!(check_request(&strip), Ok(()));
        strip.tags = tags(&[("XMP-dc:Title", "x")]);
        assert!(matches!(
            check_request(&strip),
            Err(LocationError::Refused(_))
        ));
        let mut share = ExportRequest::allow_list(LocationChoice::Coarse);
        assert_eq!(check_request(&share), Ok(()));
        share.position = Some(Position {
            latitude: 1.0,
            longitude: 2.0,
            altitude_m: None,
        });
        assert!(matches!(
            check_request(&share),
            Err(LocationError::Refused(_))
        ));
    }

    #[test]
    fn a_drop_copy_with_a_position_is_refused_and_a_place_tag_is_no_tag() {
        let mut drop = ExportRequest::place_only(LocationChoice::Drop);
        drop.position = Some(Position {
            latitude: 48.1,
            longitude: -122.9,
            altitude_m: Some(3.0),
        });
        assert_eq!(
            check_request(&drop),
            Err(LocationError::Refused("a drop copy writes no position"))
        );
        for place in [
            "GPS:GPSLatitude",
            "XMP-exif:GPSLatitude",
            "IPTC:City",
            "XMP-photoshop:City",
            "XMP-iptcExt:LocationShownSublocation",
        ] {
            let mut request = ExportRequest::place_only(LocationChoice::Drop);
            request.tags = tags(&[(place, "48.1")]);
            assert!(
                matches!(check_request(&request), Err(LocationError::Tags(_))),
                "{place}"
            );
        }
    }

    #[test]
    fn a_keep_copy_needs_something_to_write_and_an_allow_list_copy_is_never_a_keep() {
        assert_eq!(
            check_request(&ExportRequest::place_only(LocationChoice::Keep)),
            Err(LocationError::Refused("a keep copy with nothing to write"))
        );
        assert!(matches!(
            check_request(&ExportRequest::allow_list(LocationChoice::Keep)),
            Err(LocationError::Refused(_))
        ));
        assert_eq!(
            check_request(&keep_with(&[("XMP-xmp:Rating", "-1")])),
            Ok(())
        );
    }

    #[test]
    fn only_the_names_a_copy_may_hold_pass() {
        for name in [
            "MWG:Keywords",
            "MWG:Description",
            "XMP-iptcExt:PersonInImage",
            "XMP-xmp:Rating",
            "ExifIFD:DateTimeOriginal",
            "XMP-dc:Creator",
        ] {
            assert_eq!(check_request(&keep_with(&[(name, "x")])), Ok(()), "{name}");
        }
        for name in [
            "EXIF:Orientation",
            "IFD0:Artist",
            "-o",
            "XMP-dc:Subject",
            "",
        ] {
            assert!(
                matches!(
                    check_request(&keep_with(&[(name, "x")])),
                    Err(LocationError::Tags(_))
                ),
                "{name:?}"
            );
        }
    }

    #[test]
    fn a_position_out_of_range_is_refused() {
        let mut request = ExportRequest::place_only(LocationChoice::Keep);
        request.position = Some(Position {
            latitude: 91.0,
            longitude: 0.0,
            altitude_m: None,
        });
        assert_eq!(check_request(&request), Err(LocationError::BadPosition));
    }

    #[test]
    fn a_kept_position_is_written_exact_with_its_hemisphere_and_clears_the_xmp_copy() {
        let got = keep_position(Position {
            latitude: -33.865_143,
            longitude: 151.209_9,
            altitude_m: Some(-12.5),
        });
        assert_eq!(got[0], "-XMP-exif:GPS*=");
        for expected in [
            "-GPS:GPSLatitude=33.865143",
            "-GPS:GPSLatitudeRef=S",
            "-GPS:GPSLongitude=151.209900",
            "-GPS:GPSLongitudeRef=E",
            "-GPS:GPSAltitude=12.500",
            "-GPS:GPSAltitudeRef=1",
        ] {
            assert!(got.iter().any(|a| a == expected), "{expected}: {got:?}");
        }
        let flat = keep_position(Position {
            latitude: 1.0,
            longitude: 2.0,
            altitude_m: None,
        });
        assert!(flat.iter().all(|a| !a.contains("Altitude")), "{flat:?}");
    }
}
