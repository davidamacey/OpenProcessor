//! A video's stream facts and its embedded GPS track, read by path through ExifTool without
//! decoding a frame (the `tracks` call, `INTERFACE.md` section 14).
//!
//! Two passes, both on the pool of the call (see [`crate::exiftool::TracksSettings`]):
//!
//! 1. `-j -G1 -n -u -b` of the stream tags ([`Streams`]) and the tags that reveal a timed-metadata
//!    track (a `meta` handler's sample description such as GoPro `gpmd` or `camm`, a text or
//!    subtitle handler, a `GPSDataList` atom). A file with none has no track and no second pass.
//! 2. `-j -ee3 -a -G3:4 -n` of the timed documents: per sample the time, the position, the
//!    altitude, the speed and the heading ([`Point`]).
//!
//! The points are ordered by time, a point at (0, 0) or off the globe is dropped, they are thinned
//! to one per second, a fix no receiver could have reached from its neighbours is dropped, and they
//! are cut into segments of at most [`SEGMENT_POINTS`] points.

mod codec;
mod embedded;
mod entry;
mod moov;
mod start;
mod streams;
mod time;

use std::path::Path;
use std::time::Duration;

use serde_json::{Value, json};

pub use codec::{audio_codec_string, video_bit_depth, video_codec_string};
pub use embedded::Point;
use embedded::{
    EMBEDDED_TAGS, MAX_GOPRO_DOP, SpeedUnit, drop_jumps, gopro_speed_unit, read_points,
    thin_per_second,
};
pub use streams::{AudioStream, Container, HEAD_BYTES, Streams, Transfer, VideoStream};
use streams::{FIRST_PASS_TAGS, read_streams};
use time::iso_utc;

use crate::exiftool::{ExifToolError, ExifToolPool};

/// The version of this reader's output, sent with every answer. The API stores it with the video
/// (`library_videos.tracks_reader`) and reads a file again whose stored version is not the one it
/// expects, so change it with any change that alters which points or stream facts a file gives
/// (`tracks@2`: fixes with no satellite lock are dropped; `tracks@3`: GoPro speeds follow the
/// ExifTool version's unit; `tracks@4`: a GoPro sample with a dilution of precision above 5 and a fix
/// no receiver could have reached from its neighbours are dropped; `tracks@5`: a QuickTime movie with no
/// `ftyp` brand and a video track is a `mov`, not an unknown container; `tracks@6`: an AV1 video gets its
/// `av01.P.LLT.DD` codecs value and bit depth from the `av1C` box, and the `hvcC` and `colr` of an Apple movie's
/// video entry are read from the file's own boxes, ExifTool giving none of them there; `tracks@7`: the length is what the video and audio tracks play, not the movie
/// header, which a longer data or subtitle track stretches; `tracks@8`: the same, now that the first pass asks ExifTool for `TrackDuration`, which `tracks@7` never did, so it still gave the header's; `tracks@9`: `streams.start_offset_s`, the start of the presentation on the movie timeline), and change `TRACKS_READER_VERSION` in `src/domain/gps_track.py` with it.
pub const READER_VERSION: &str = "tracks@9";
/// The most points of one segment: an hour at one point per second.
pub const SEGMENT_POINTS: usize = 3_600;
/// More segments than this is a refusal, not a long answer.
pub const MAX_SEGMENTS: usize = 50;

/// What the `tracks` call knows of one file.
#[derive(Debug, Clone, PartialEq)]
pub struct FileTracks {
    /// The file holds at least one usable timed fix.
    pub has_track: bool,
    /// Make and model.
    pub device: Option<String>,
    /// The Apple content identifier of a Live Photo's clip.
    pub content_identifier: Option<String>,
    /// The stream facts.
    pub streams: Streams,
    /// The thinned points, in time order, cut into segments.
    pub segments: Vec<Vec<Point>>,
}

/// Why the tracks of a file were not read.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TracksError {
    /// ExifTool did not answer.
    ExifTool(ExifToolError),
    /// The thinned track needs more than [`MAX_SEGMENTS`] segments.
    TooManySegments {
        /// The number of segments it would need.
        segments: usize,
    },
}

impl std::fmt::Display for TracksError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::ExifTool(e) => e.fmt(f),
            Self::TooManySegments { segments } => write!(
                f,
                "the track needs {segments} segments of at most {SEGMENT_POINTS} points; at most {MAX_SEGMENTS} are kept"
            ),
        }
    }
}

impl std::error::Error for TracksError {}

impl From<ExifToolError> for TracksError {
    fn from(error: ExifToolError) -> Self {
        Self::ExifTool(error)
    }
}

/// Read the streams and the embedded track of the video at `path`; each of the two passes may
/// take `bound`.
///
/// # Errors
///
/// [`TracksError::ExifTool`] when a pass fails (see [`ExifToolError`]);
/// [`TracksError::TooManySegments`] for a track of more than 50 x 3,600 thinned points.
pub async fn read_tracks(
    pool: &ExifToolPool,
    path: &Path,
    bound: Duration,
) -> Result<FileTracks, TracksError> {
    let first = pool.read_binary(path, &FIRST_PASS_TAGS, bound).await?;
    let (mut streams, hints) = read_streams(&first);
    add_entry_facts(&mut streams, path).await;
    add_start_offset(&mut streams, path).await;
    let mut points = Vec::new();
    if hints.timed_metadata {
        let unit = if hints.gopro {
            gopro_speed_unit(pool.version())
        } else {
            SpeedUnit::KilometresPerHour
        };
        let second = pool.read_embedded(path, &EMBEDDED_TAGS, bound).await?;
        let max_dop = hints.gopro.then_some(MAX_GOPRO_DOP);
        points = drop_jumps(thin_per_second(read_points(&second, unit, max_dop)));
    }
    let segments = segments_of(points)?;
    Ok(FileTracks {
        has_track: !segments.is_empty(),
        device: hints.device,
        content_identifier: hints.content_identifier,
        streams,
        segments,
    })
}

/// The facts of the video's sample entry that ExifTool left out (an Apple movie's `hvcC` and `colr`), read from
/// the file's own boxes. A file the walk cannot read keeps the facts it has.
async fn add_entry_facts(streams: &mut Streams, path: &Path) {
    let Some(video) = streams.video.as_mut().filter(|v| v.lacks_entry_facts()) else {
        return;
    };
    if let Ok(Some(entry)) = entry::read_entry_boxes(path).await {
        video.fill_from(&entry);
    }
}

/// Where the file's presentation starts on its movie timeline, from its edit lists. A file that is not an ISO base
/// media or QuickTime movie, or that the walk cannot read, keeps no value.
async fn add_start_offset(streams: &mut Streams, path: &Path) {
    if streams.container.is_none() {
        return;
    }
    streams.start_offset_s = start::read_start_offset_s(path).await.ok().flatten();
}

fn segments_of(points: Vec<Point>) -> Result<Vec<Vec<Point>>, TracksError> {
    let segments = points.len().div_ceil(SEGMENT_POINTS);
    if segments > MAX_SEGMENTS {
        return Err(TracksError::TooManySegments { segments });
    }
    Ok(points
        .chunks(SEGMENT_POINTS)
        .map(<[Point]>::to_vec)
        .collect())
}

fn point_document(point: &Point) -> Value {
    json!({
        "t_utc": iso_utc(point.t_utc),
        "t_media_s": point.t_media_s,
        "lat": point.lat,
        "lon": point.lon,
        "alt_m": point.alt_m,
        "speed_mps": point.speed_mps,
        "heading_deg": point.heading_deg,
    })
}

/// The `tracks` object of an item of the answer.
#[must_use]
pub fn tracks_document(tracks: &FileTracks) -> Value {
    json!({
        "reader": READER_VERSION,
        "has_track": tracks.has_track,
        "device": tracks.device,
        "content_identifier": tracks.content_identifier,
        "streams": tracks.streams.document(),
        "segments": tracks.segments.iter().map(|points| json!({
            "points": points.iter().map(point_document).collect::<Vec<_>>(),
        })).collect::<Vec<_>>(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn point(t: f64) -> Point {
        Point {
            t_utc: t,
            t_media_s: Some(t),
            lat: 1.0,
            lon: 2.0,
            alt_m: Some(3.0),
            speed_mps: None,
            heading_deg: None,
        }
    }

    #[test]
    fn segments_hold_at_most_3600_points_and_more_than_50_are_refused() {
        let points: Vec<Point> = (0..=SEGMENT_POINTS).map(|i| point(i as f64)).collect();
        let segments = segments_of(points).unwrap();
        assert_eq!(segments.iter().map(Vec::len).collect::<Vec<_>>(), [3600, 1]);
        let full = vec![point(0.0); MAX_SEGMENTS * SEGMENT_POINTS];
        assert_eq!(segments_of(full).unwrap().len(), MAX_SEGMENTS);
        let over = vec![point(0.0); MAX_SEGMENTS * SEGMENT_POINTS + 1];
        assert_eq!(
            segments_of(over).unwrap_err(),
            TracksError::TooManySegments {
                segments: MAX_SEGMENTS + 1
            }
        );
        assert!(segments_of(Vec::new()).unwrap().is_empty());
    }

    #[test]
    fn the_document_has_the_wire_names_and_iso_times() {
        let tracks = FileTracks {
            has_track: true,
            device: Some("GoPro HERO10".into()),
            content_identifier: None,
            streams: Streams::default(),
            segments: vec![vec![point(1_696_939_200.0)]],
        };
        let doc = tracks_document(&tracks);
        let p = &doc["segments"][0]["points"][0];
        assert_eq!(p["t_utc"], "2023-10-10T12:00:00.000Z");
        assert_eq!(p["t_media_s"], 1_696_939_200.0);
        assert!(p["speed_mps"].is_null());
        assert_eq!(doc["reader"], READER_VERSION);
        assert_eq!(doc["device"], "GoPro HERO10");
        assert!(doc["content_identifier"].is_null());
        assert!(doc["streams"]["audio"].is_null());
    }
}
