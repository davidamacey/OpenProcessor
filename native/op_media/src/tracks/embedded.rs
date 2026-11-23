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

use std::collections::BTreeMap;

use serde_json::Value;

use super::time::parse_gps_time;
use crate::exiftool::Tags;

/// The tags of the second pass.
pub(super) const EMBEDDED_TAGS: [&str; 10] = [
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

/// The unit of `GPSSpeed` when no `GPSSpeedRef` says: GoPro's is m/s, ExifTool's other embedded
/// formats are km/h.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum SpeedUnit {
    MetresPerSecond,
    KilometresPerHour,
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

/// Every fix of an answer of the second pass, in time order, with no thinning.
pub(super) fn read_points(tags: &Tags, unit: SpeedUnit) -> Vec<Point> {
    let mut points: Vec<Point> = documents(tags)
        .values()
        .flat_map(|doc| fixes(doc, unit))
        .collect();
    points.sort_by(|a, b| a.t_utc.total_cmp(&b.t_utc));
    points
}

/// One point per second: the first of each second, then the last point of all (which is kept even
/// when its second already has a point). Each kept point keeps its own media time.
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
        let lats: Vec<f64> = read_points(&t, SpeedUnit::KilometresPerHour)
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
        let points = read_points(&t, SpeedUnit::MetresPerSecond);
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
        let p = read_points(&t, SpeedUnit::KilometresPerHour);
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
        let p = read_points(&t, SpeedUnit::KilometresPerHour);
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
        let p = read_points(&t, SpeedUnit::KilometresPerHour);
        assert_eq!(p.len(), 1);
        assert_eq!(p[0].lon, 5.0);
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
