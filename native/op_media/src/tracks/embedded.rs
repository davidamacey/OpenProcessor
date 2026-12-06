//! The timed fixes of a video: ExifTool's embedded documents (`-ee3 -a -G3:4 -n`) as points.
//!
//! ExifTool numbers every timed metadata sample as a document (`Doc<n>:`). One sample can hold
//! several values of a tag (a GoPro GPMF sample packs about 18 fixes, `GPS5`); with `-a` they all
//! come, named `Doc<n>:Copy<m>:<tag>`, the last of a document's values with no copy number, so
//! the order of a document's values of a tag is the copy numbers ascending, the unnumbered one
//! last (<https://exiftool.org/exiftool_pod.html>, `-a` and `-G4`). The i-th latitude, longitude,
//! altitude and speed of a document are the i-th fix.
//!
//! A document has one `GPSDateTime` (GoPro's `GPSU` is the time of the sample's first fix) and
//! one `SampleTime`, the sample's decoding time on the media timeline
//! (<https://exiftool.org/TagNames/QuickTime.html>, the `Stream` tags). The fixes of a sample are
//! spread over its `SampleDuration`: fix i of n is `i x SampleDuration / n` after the first, in
//! both clocks. A document that carries a time for every fix keeps those times, and its media
//! time is `SampleTime + (the fix's time - the first fix's time)`.
//!
//! A GoPro sample also carries `GPSF`, ExifTool's `GPSMeasureMode`: 0 means the camera had no
//! satellite lock, and the fixes of that sample are dropped (see [`read_points`]). It also carries
//! `GPSP`, ExifTool's `GPSHPositioningError`: the dilution of precision, and a GoPro sample with a
//! value above [`MAX_GOPRO_DOP`] is dropped too. A fix that cannot be reached from its neighbours at
//! any speed a camera moves at is a glitch and is dropped by [`drop_jumps`].

use std::collections::BTreeMap;

use serde_json::Value;

use super::time::parse_gps_time;
use crate::exiftool::Tags;

/// The tags of the second pass.
pub(super) const EMBEDDED_TAGS: [&str; 12] = [
    "GPSMeasureMode",
    "GPSHPositioningError",
    "SampleTime",
    "SampleDuration",
    "GPSDateTime",
    "GPSLatitude",
    "GPSLongitude",
    "GPSAltitude",
    "GPSSpeed",
    "GPSSpeedRef",
    "GPSTrack",
    "GPSTrackRef",
];

const KMH_TO_MPS: f64 = 1.0 / 3.6;
const MPH_TO_MPS: f64 = 0.447_04;
const KNOT_TO_MPS: f64 = 1_852.0 / 3_600.0;

/// One timed fix.
#[derive(Debug, Clone, PartialEq)]
pub struct Point {
    /// Seconds since the Unix epoch, UTC.
    pub t_utc: f64,
    /// Seconds on the video's media timeline, when the format has a timed track.
    pub t_media_s: Option<f64>,
    /// Degrees north.
    pub lat: f64,
    /// Degrees east.
    pub lon: f64,
    /// Metres above the datum.
    pub alt_m: Option<f64>,
    /// Metres per second.
    pub speed_mps: Option<f64>,
    /// Degrees clockwise from north.
    pub heading_deg: Option<f64>,
}

/// The unit of `GPSSpeed` when no `GPSSpeedRef` says: ExifTool's embedded formats are km/h, and
/// GoPro's depends on the ExifTool version (see [`gopro_speed_unit`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum SpeedUnit {
    MetresPerSecond,
    KilometresPerHour,
}

/// The first ExifTool that gives GoPro speeds in km/h.
const GOPRO_KMH_FROM: (u32, u32) = (13, 4);

/// The unit of the `GPSSpeed` and `GPSSpeed3D` of a GoPro `gpmd` track. GPMF stores them in m/s;
/// ExifTool 13.04 "Convert GoPro `GPSSpeed` and `GPSSpeed3D` from m/s to km/h" (Changes,
/// <https://exiftool.org/history.html>), and its GoPro tag table says "stored as m/s but converted
/// to km/h when extracted" (<https://exiftool.org/TagNames/GoPro.html>). Neither prints a
/// `GPSSpeedRef`, so the version of the process that answered decides.
pub(super) fn gopro_speed_unit(exiftool: (u32, u32)) -> SpeedUnit {
    if exiftool >= GOPRO_KMH_FROM {
        SpeedUnit::KilometresPerHour
    } else {
        SpeedUnit::MetresPerSecond
    }
}

/// The values of one document, by tag, each list in file order.
#[derive(Default)]
struct Document<'a> {
    values: BTreeMap<&'a str, Vec<(u64, &'a Value)>>,
}

impl<'a> Document<'a> {
    fn list(&self, tag: &str) -> Vec<&'a Value> {
        let mut found = self.values.get(tag).cloned().unwrap_or_default();
        found.sort_by_key(|(order, _)| *order);
        found.into_iter().map(|(_, v)| v).collect()
    }

    fn first_number(&self, tag: &str) -> Option<f64> {
        self.list(tag)
            .first()
            .and_then(|v| v.as_f64())
            .filter(|v| v.is_finite())
    }

    fn numbers(&self, tag: &str) -> Vec<Option<f64>> {
        self.list(tag)
            .into_iter()
            .map(|v| v.as_f64().filter(|n| n.is_finite()))
            .collect()
    }

    fn texts(&self, tag: &str) -> Vec<&'a str> {
        self.list(tag)
            .into_iter()
            .filter_map(Value::as_str)
            .collect()
    }
}

/// `(document number, copy order, tag)` of a key `Doc<n>[:Copy<m>]:<tag>`; the unnumbered value
/// of a document sorts last.
fn doc_key(key: &str) -> Option<(u32, u64, &str)> {
    let mut parts = key.split(':');
    let doc = parts.next()?.strip_prefix("Doc")?.parse().ok()?;
    let second = parts.next()?;
    match parts.next() {
        None => Some((doc, u64::MAX, second)),
        Some(tag) => Some((doc, second.strip_prefix("Copy")?.parse().ok()?, tag)),
    }
}

fn documents(tags: &Tags) -> BTreeMap<u32, Document<'_>> {
    let mut found: BTreeMap<u32, Document<'_>> = BTreeMap::new();
    for (key, value) in tags {
        if let Some((doc, order, tag)) = doc_key(key) {
            found
                .entry(doc)
                .or_default()
                .values
                .entry(tag)
                .or_default()
                .push((order, value));
        }
    }
    found
}

fn speed_mps(value: f64, reference: Option<&str>, unit: SpeedUnit) -> f64 {
    match reference {
        Some("M") => value * MPH_TO_MPS,
        Some("N") => value * KNOT_TO_MPS,
        Some("K") => value * KMH_TO_MPS,
        _ => match unit {
            SpeedUnit::KilometresPerHour => value * KMH_TO_MPS,
            SpeedUnit::MetresPerSecond => value,
        },
    }
}

fn plausible(lat: f64, lon: f64) -> bool {
    lat.abs() <= 90.0 && lon.abs() <= 180.0 && !(lat == 0.0 && lon == 0.0)
}

/// Round to `decimals` places, so a sum of floats does not print as 8.000000000000002.
fn rounded(value: f64, decimals: i32) -> f64 {
    let scale = 10_f64.powi(decimals);
    (value * scale).round() / scale
}

/// The fixes of one document, in order; a document with no usable time gives none.
fn fixes(doc: &Document<'_>, unit: SpeedUnit) -> Vec<Point> {
    let (lat, lon) = (doc.numbers("GPSLatitude"), doc.numbers("GPSLongitude"));
    let count = lat.len().min(lon.len());
    let times: Vec<f64> = doc
        .texts("GPSDateTime")
        .into_iter()
        .filter_map(parse_gps_time)
        .collect();
    let (Some(first), true) = (times.first().copied(), count > 0) else {
        return Vec::new();
    };
    let sample_time = doc.first_number("SampleTime");
    let spread = doc.first_number("SampleDuration").unwrap_or(0.0);
    let (alt, speed, heading) = (
        doc.numbers("GPSAltitude"),
        doc.numbers("GPSSpeed"),
        doc.numbers("GPSTrack"),
    );
    let speed_ref = doc.texts("GPSSpeedRef").first().copied();
    let mut points = Vec::with_capacity(count);
    for i in 0..count {
        let (Some(la), Some(lo)) = (lat[i], lon[i]) else {
            continue;
        };
        if !plausible(la, lo) {
            continue;
        }
        #[expect(
            clippy::cast_precision_loss,
            reason = "a sample holds a few dozen fixes"
        )]
        let spread_offset = spread * i as f64 / count as f64;
        let t_utc = if times.len() >= count {
            times[i]
        } else {
            first + spread_offset
        };
        let offset = if times.len() >= count {
            t_utc - first
        } else {
            spread_offset
        };
        points.push(Point {
            t_utc,
            t_media_s: sample_time.map(|s| rounded(s + offset, 3)),
            lat: la,
            lon: lo,
            alt_m: alt.get(i).copied().flatten().map(|a| rounded(a, 3)),
            speed_mps: speed
                .get(i)
                .copied()
                .flatten()
                .map(|s| rounded(speed_mps(s, speed_ref, unit), 3)),
            heading_deg: heading.get(i).copied().flatten().map(|h| rounded(h, 2)),
        });
    }
    points
}

/// Whether a GPMF `GPSF` value (`GPSMeasureMode` with `-n`) is a satellite lock: 0 is none, 2 and 3
/// are a 2D and a 3D lock (<https://github.com/gopro/gpmf-parser>, "GPSF").
fn has_lock(mode: f64) -> bool {
    mode >= 2.0
}

/// Every fix of an answer of the second pass, in time order, with no thinning.
///
/// A sample recorded with no lock holds a stale or wild position (the `GPS5` of a camera that has
/// not found its satellites), so its fixes are no fixes. `GPSF` is sticky metadata, "data of type
/// sticky doesn't need to be re-transmitted if it is not changing" (the gpmf-parser README): a
/// sample that does not carry it keeps the last value of an earlier sample. Until the first value
/// the clip has said nothing about a lock, and a format with no such tag (a camm or a subtitle
/// track) never does; both keep their fixes. `GPSP` is sticky the same way: with `max_dop` set (a
/// GoPro clip) a sample whose last value is above it gives no fix either.
pub(super) fn read_points(tags: &Tags, unit: SpeedUnit, max_dop: Option<f64>) -> Vec<Point> {
    let mut mode: Option<f64> = None;
    let mut dop: Option<f64> = None;
    let mut points: Vec<Point> = Vec::new();
    for doc in documents(tags).values() {
        if let Some(own) = doc.numbers("GPSMeasureMode").into_iter().flatten().last() {
            mode = Some(own);
        }
        if let Some(own) = doc
            .numbers("GPSHPositioningError")
            .into_iter()
            .flatten()
            .last()
        {
            dop = Some(own);
        }
        let precise = max_dop.is_none_or(|limit| dop.is_none_or(|d| d <= limit));
        if mode.is_none_or(has_lock) && precise {
            points.extend(fixes(doc, unit));
        }
    }
    points.sort_by(|a, b| a.t_utc.total_cmp(&b.t_utc));
    points
}

/// The largest dilution of precision of a GoPro sample whose fixes are kept. GoPro's gpmf-parser
/// README lists `GPSP` as "GPS Precision - Dilution of Precision (DOP x100)" and says "under 500 is
/// good" (<https://github.com/gopro/gpmf-parser>); ExifTool divides it by 100 into
/// `GPSHPositioningError` (<https://exiftool.org/TagNames/GoPro.html>), so the limit is 5.0.
pub(super) const MAX_GOPRO_DOP: f64 = 5.0;

/// The fastest a camera is taken to move between two neighbouring fixes, in metres per second. A
/// GPS receiver stops reporting a position above 1,000 knots (515 m/s) under the `CoCom` limits that
/// the Wassenaar Arrangement's export rules for GNSS receivers set, so no receiver's own track
/// holds a faster move: a step that implies more is a wrong fix, not a journey.
const MAX_SPEED_MPS: f64 = 515.0;
/// The shortest time a step is taken to last, so two fixes of one instant at two places are a jump.
const MIN_STEP_S: f64 = 0.001;
/// The mean radius of the Earth in metres (IUGG), for the great-circle distance.
const EARTH_RADIUS_M: f64 = 6_371_008.8;

/// The great-circle distance of two fixes in metres (haversine).
fn distance_m(a: &Point, b: &Point) -> f64 {
    let (la, lb) = (a.lat.to_radians(), b.lat.to_radians());
    let half = ((la - lb) / 2.0).sin().powi(2)
        + la.cos() * lb.cos() * ((a.lon - b.lon).to_radians() / 2.0).sin().powi(2);
    2.0 * EARTH_RADIUS_M * half.min(1.0).sqrt().asin()
}

fn reachable(from: &Point, to: &Point) -> bool {
    let seconds = (to.t_utc - from.t_utc).abs().max(MIN_STEP_S);
    distance_m(from, to) / seconds <= MAX_SPEED_MPS
}

/// The median of `values`, which are not empty.
fn median(mut values: Vec<f64>) -> f64 {
    values.sort_by(f64::total_cmp);
    values[values.len() / 2]
}

/// The points that can follow one another at a speed a receiver reports, in time order.
///
/// A wrong fix (a multipath jump, a position held from another place) is far from both neighbours.
/// The walk starts from the fix nearest the median position of the track, which belongs to the
/// bulk of it however many wrong fixes there are at either end, and goes both ways keeping a fix
/// only when it is reachable from the last one kept, so a run of wrong fixes is dropped whole and
/// the walk resumes at the first fix that fits again. `points` are in time order.
pub(super) fn drop_jumps(points: Vec<Point>) -> Vec<Point> {
    if points.len() < 3 {
        return points;
    }
    let centre = (
        median(points.iter().map(|p| p.lat).collect()),
        median(points.iter().map(|p| p.lon).collect()),
    );
    let Some(seed) = (0..points.len()).min_by(|&i, &j| {
        let off =
            |k: usize| (points[k].lat - centre.0).powi(2) + (points[k].lon - centre.1).powi(2);
        off(i).total_cmp(&off(j))
    }) else {
        return points;
    };
    let mut keep = vec![false; points.len()];
    keep[seed] = true;
    let mut last = seed;
    for i in seed + 1..points.len() {
        if reachable(&points[last], &points[i]) {
            keep[i] = true;
            last = i;
        }
    }
    last = seed;
    for i in (0..seed).rev() {
        if reachable(&points[last], &points[i]) {
            keep[i] = true;
            last = i;
        }
    }
    points
        .into_iter()
        .zip(keep)
        .filter_map(|(p, kept)| kept.then_some(p))
        .collect()
}

/// One point per second: the first of each second, then the last point of all (which is kept even
/// when its second already has a point). Each kept point keeps its own media time.
#[expect(
    clippy::float_cmp,
    reason = "`floor()` gives whole seconds, so equal seconds compare exactly"
)]
pub(super) fn thin_per_second(points: Vec<Point>) -> Vec<Point> {
    let Some(last) = points.last().cloned() else {
        return points;
    };
    let mut kept: Vec<Point> = Vec::new();
    let mut second = f64::NAN;
    for point in points {
        let this = point.t_utc.floor();
        if this != second {
            second = this;
            kept.push(point);
        }
    }
    if kept.last() != Some(&last) {
        kept.push(last);
    }
    kept
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    fn tags(value: &Value) -> Tags {
        value.as_object().unwrap().clone()
    }

    fn point(t: f64) -> Point {
        Point {
            t_utc: t,
            t_media_s: None,
            lat: 1.0,
            lon: 2.0,
            alt_m: None,
            speed_mps: None,
            heading_deg: None,
        }
    }

    #[test]
    fn keys_are_documents_and_copies_and_the_unnumbered_value_is_last() {
        assert_eq!(
            doc_key("Doc3:GPSLatitude"),
            Some((3, u64::MAX, "GPSLatitude"))
        );
        assert_eq!(
            doc_key("Doc3:Copy17:GPSLatitude"),
            Some((3, 17, "GPSLatitude"))
        );
        assert_eq!(doc_key("Main:GPSLatitude"), None);
        assert_eq!(doc_key("Doc3:Track1:GPSLatitude"), None);
        let t = tags(&json!({
            "Doc1:Copy2:GPSLatitude": 12.0,
            "Doc1:Copy1:GPSLatitude": 11.0,
            "Doc1:GPSLatitude": 13.0,
            "Doc1:GPSLongitude": 1.0,
            "Doc1:Copy1:GPSLongitude": 2.0,
            "Doc1:Copy2:GPSLongitude": 3.0,
            "Doc1:GPSDateTime": "2023:10:10 12:00:00.000"
        }));
        let lats: Vec<f64> = read_points(&t, SpeedUnit::KilometresPerHour, None)
            .iter()
            .map(|p| p.lat)
            .collect();
        assert_eq!(lats, [11.0, 12.0, 13.0]);
    }

    #[test]
    fn the_fixes_of_one_sample_are_spread_over_its_duration_in_both_clocks() {
        let mut t = serde_json::Map::new();
        for i in 0..4 {
            t.insert(
                format!("Doc1:Copy{}:GPSLatitude", i + 1),
                json!(10.0 + f64::from(i)),
            );
            t.insert(
                format!("Doc1:Copy{}:GPSLongitude", i + 1),
                json!(20.0 + f64::from(i)),
            );
        }
        t.insert("Doc1:GPSDateTime".into(), json!("2023:10:10 12:00:00.000"));
        t.insert("Doc1:SampleTime".into(), json!(8.0));
        t.insert("Doc1:SampleDuration".into(), json!(1.0));
        let points = read_points(&t, SpeedUnit::MetresPerSecond, None);
        let media: Vec<_> = points.iter().map(|p| p.t_media_s).collect();
        assert_eq!(media, [Some(8.0), Some(8.25), Some(8.5), Some(8.75)]);
        assert_eq!(points[3].t_utc - points[0].t_utc, 0.75);
    }

    #[test]
    fn a_document_with_a_time_for_every_fix_keeps_those_times() {
        let t = tags(&json!({
            "Doc1:Copy1:GPSLatitude": 10.0,
            "Doc1:GPSLatitude": 10.5,
            "Doc1:Copy1:GPSLongitude": 20.0,
            "Doc1:GPSLongitude": 20.5,
            "Doc1:Copy1:GPSDateTime": "2023:10:10 12:00:00.0Z",
            "Doc1:GPSDateTime": "2023:10:10 12:00:00.4Z",
            "Doc1:SampleTime": 3.0
        }));
        let p = read_points(&t, SpeedUnit::KilometresPerHour, None);
        assert_eq!(p[1].t_media_s, Some(3.4));
        assert!((p[1].t_utc - p[0].t_utc - 0.4).abs() < 1e-6);
    }

    #[test]
    fn no_sample_time_means_no_media_time_and_no_gps_time_means_no_point() {
        let t = tags(&json!({
            "Doc1:GPSLatitude": 10.0, "Doc1:GPSLongitude": 20.0,
            "Doc1:GPSDateTime": "2023:10:10 12:00:00Z",
            "Doc2:GPSLatitude": 11.0, "Doc2:GPSLongitude": 21.0
        }));
        let p = read_points(&t, SpeedUnit::KilometresPerHour, None);
        assert_eq!(p.len(), 1);
        assert_eq!(p[0].t_media_s, None);
    }

    #[test]
    fn a_point_at_zero_zero_or_off_the_globe_is_dropped() {
        let t = tags(&json!({
            "Doc1:GPSLatitude": 0.0, "Doc1:GPSLongitude": 0.0, "Doc1:GPSDateTime": "2023:10:10 12:00:00Z",
            "Doc2:GPSLatitude": 91.0, "Doc2:GPSLongitude": 5.0, "Doc2:GPSDateTime": "2023:10:10 12:00:01Z",
            "Doc3:GPSLatitude": 0.0, "Doc3:GPSLongitude": 5.0, "Doc3:GPSDateTime": "2023:10:10 12:00:02Z"
        }));
        let p = read_points(&t, SpeedUnit::KilometresPerHour, None);
        assert_eq!(p.len(), 1);
        assert_eq!(p[0].lon, 5.0);
    }

    /// Samples of one fix each, one second apart, with the `GPSMeasureMode` ExifTool prints for
    /// them (`GPSF`: 0 no lock, 2 or 3 a 2D or 3D lock). The first value of a tag has no copy
    /// number in `Doc1`, the later ones are `Doc<n>:Copy<n-1>`, as ExifTool names them with `-a`.
    fn samples(modes: &[Option<u32>]) -> Tags {
        let mut t = serde_json::Map::new();
        for (i, mode) in modes.iter().enumerate() {
            let doc = i + 1;
            let copy = if i == 0 {
                String::new()
            } else {
                format!("Copy{i}:")
            };
            t.insert(
                format!("Doc{doc}:{copy}GPSLatitude"),
                json!(10.0 + i as f64),
            );
            t.insert(
                format!("Doc{doc}:{copy}GPSLongitude"),
                json!(20.0 + i as f64),
            );
            t.insert(
                format!("Doc{doc}:{copy}GPSDateTime"),
                json!(format!("2023:10:10 12:00:{i:02}.000")),
            );
            if let Some(mode) = mode {
                t.insert(format!("Doc{doc}:{copy}GPSMeasureMode"), json!(mode));
            }
        }
        t
    }

    fn lats(t: &Tags) -> Vec<f64> {
        read_points(t, SpeedUnit::MetresPerSecond, None)
            .iter()
            .map(|p| p.lat)
            .collect()
    }

    #[test]
    fn a_sample_recorded_with_no_satellite_lock_gives_no_fix() {
        // GPSF 0 = no lock, 2 = 2D, 3 = 3D (https://github.com/gopro/gpmf-parser README).
        let t = samples(&[Some(3), Some(0), Some(2)]);
        assert_eq!(lats(&t), [10.0, 12.0]);
    }

    #[test]
    fn a_clip_with_no_locked_sample_has_no_fix_at_all() {
        let t = samples(&[Some(0), Some(0), Some(0)]);
        assert!(read_points(&t, SpeedUnit::MetresPerSecond, None).is_empty());
    }

    #[test]
    fn a_sample_without_a_lock_value_follows_the_last_one_the_clip_gave() {
        // GPMF's GPSF is sticky: a payload that does not repeat it keeps the previous value; before
        // the first value nothing is known, so those fixes stay.
        let t = samples(&[None, Some(3), None, Some(0), None, Some(2)]);
        assert_eq!(lats(&t), [10.0, 11.0, 12.0, 15.0]);
    }

    #[test]
    fn a_clip_that_never_says_whether_it_had_a_lock_keeps_its_fixes() {
        let t = samples(&[None, None]);
        assert_eq!(lats(&t), [10.0, 11.0]);
    }

    #[test]
    fn speed_is_metres_per_second_whatever_the_source_unit() {
        assert_eq!(speed_mps(36.0, None, SpeedUnit::KilometresPerHour), 10.0);
        assert_eq!(speed_mps(10.0, None, SpeedUnit::MetresPerSecond), 10.0);
        assert_eq!(speed_mps(36.0, Some("K"), SpeedUnit::MetresPerSecond), 10.0);
        assert!((speed_mps(10.0, Some("M"), SpeedUnit::KilometresPerHour) - 4.4704).abs() < 1e-9);
        assert!(
            (speed_mps(10.0, Some("N"), SpeedUnit::KilometresPerHour) - 5.144_444).abs() < 1e-5
        );
    }

    #[test]
    fn gopro_speed_is_km_per_hour_from_exiftool_13_04_and_metres_per_second_before() {
        // ExifTool's Changes, version 13.04: "Convert GoPro GPSSpeed and GPSSpeed3D from m/s to
        // km/h" (https://exiftool.org/history.html).
        assert_eq!(gopro_speed_unit((12, 76)), SpeedUnit::MetresPerSecond);
        assert_eq!(gopro_speed_unit((13, 3)), SpeedUnit::MetresPerSecond);
        assert_eq!(gopro_speed_unit((13, 4)), SpeedUnit::KilometresPerHour);
        assert_eq!(gopro_speed_unit((13, 25)), SpeedUnit::KilometresPerHour);
        assert_eq!(gopro_speed_unit((14, 0)), SpeedUnit::KilometresPerHour);
        // the same value read by each side is the same speed: 3.6 km/h is 1 m/s
        let by_new = speed_mps(3.6, None, gopro_speed_unit((13, 25)));
        let by_old = speed_mps(1.0, None, gopro_speed_unit((12, 76)));
        assert!((by_new - by_old).abs() < 1e-12);
    }

    fn fix(t: f64, lat: f64, lon: f64) -> Point {
        Point {
            t_utc: t,
            t_media_s: None,
            lat,
            lon,
            alt_m: None,
            speed_mps: None,
            heading_deg: None,
        }
    }

    /// A walk north at about 1.1 m/s: one fix a second, 0.00001 degrees of latitude each.
    fn walk(seconds: u32) -> Vec<Point> {
        (0..seconds)
            .map(|i| fix(f64::from(i), 47.0 + f64::from(i) * 1e-5, 8.0))
            .collect()
    }

    fn times(points: &[Point]) -> Vec<f64> {
        points.iter().map(|p| p.t_utc).collect()
    }

    #[test]
    fn a_fix_33_degrees_of_longitude_away_between_two_neighbours_is_dropped() {
        let mut points = walk(10);
        points[5].lon += 33.0;
        let kept = drop_jumps(points);
        assert_eq!(times(&kept), [0.0, 1.0, 2.0, 3.0, 4.0, 6.0, 7.0, 8.0, 9.0]);
        assert!(kept.iter().all(|p| (p.lon - 8.0).abs() < 1e-9));
    }

    #[test]
    fn a_run_of_wrong_fixes_is_dropped_whole_and_the_walk_resumes_where_it_fits() {
        let mut points = walk(12);
        for p in &mut points[4..8] {
            p.lon += 12.5;
        }
        assert_eq!(
            times(&drop_jumps(points)),
            [0.0, 1.0, 2.0, 3.0, 8.0, 9.0, 10.0, 11.0]
        );
    }

    #[test]
    fn a_wrong_first_or_last_fix_is_dropped_and_the_rest_stays() {
        let mut points = walk(8);
        points[0].lat += 20.0;
        points[7].lon -= 40.0;
        assert_eq!(times(&drop_jumps(points)), [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    }

    #[test]
    fn a_wrong_run_at_the_start_does_not_take_the_track_with_it() {
        let mut points = walk(20);
        for p in &mut points[..6] {
            p.lon += 33.0;
        }
        let kept = drop_jumps(points);
        assert_eq!(kept.len(), 14);
        assert!(kept.iter().all(|p| (p.lon - 8.0).abs() < 1e-9));
    }

    #[test]
    fn a_long_move_over_a_long_gap_is_a_journey_and_stays() {
        // 100 km in an hour is 28 m/s: the camera was switched off while the car drove
        let mut points = walk(3);
        points.extend((0..3).map(|i| fix(3600.0 + f64::from(i), 47.9, 8.0)));
        assert_eq!(drop_jumps(points).len(), 6);
    }

    #[test]
    fn two_fixes_of_one_instant_at_two_places_are_a_jump() {
        let mut points = walk(6);
        points.push(fix(5.0, 47.5, 8.0));
        points.sort_by(|a, b| a.t_utc.total_cmp(&b.t_utc));
        assert_eq!(drop_jumps(points).len(), 6);
    }

    #[test]
    fn a_track_of_one_or_two_fixes_is_left_alone() {
        assert_eq!(drop_jumps(Vec::new()).len(), 0);
        assert_eq!(drop_jumps(walk(2)).len(), 2);
    }

    #[test]
    fn a_gopro_sample_with_a_dilution_of_precision_above_5_gives_no_fix() {
        // GPSP 999 is a DOP of 9.99 (ExifTool prints GPSHPositioningError = GPSP / 100); the value
        // is sticky like GPSF, so the third sample keeps the last one it was given
        let mut t = samples(&[Some(3), Some(3), Some(3), Some(3)]);
        t.insert("Doc1:GPSHPositioningError".into(), json!(1.2));
        t.insert("Doc2:Copy1:GPSHPositioningError".into(), json!(9.99));
        t.insert("Doc4:Copy3:GPSHPositioningError".into(), json!(4.99));
        let got: Vec<f64> = read_points(&t, SpeedUnit::MetresPerSecond, Some(MAX_GOPRO_DOP))
            .iter()
            .map(|p| p.lat)
            .collect();
        assert_eq!(got, [10.0, 13.0]);
        assert_eq!(lats(&t), [10.0, 11.0, 12.0, 13.0]);
    }

    #[test]
    fn thinning_keeps_the_first_of_each_second_and_the_last_point() {
        let points: Vec<Point> = [0.0, 0.3, 0.9, 1.0, 1.5, 2.2, 2.9]
            .iter()
            .map(|t| point(*t))
            .collect();
        let kept: Vec<f64> = thin_per_second(points).iter().map(|p| p.t_utc).collect();
        assert_eq!(kept, [0.0, 1.0, 2.2, 2.9]);
        assert!(thin_per_second(Vec::new()).is_empty());
        assert_eq!(thin_per_second(vec![point(5.0)]).len(), 1);
    }
}
