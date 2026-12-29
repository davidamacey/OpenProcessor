//! What a container says of a clip as a whole, for a caller that picks frames by their time and knows
//! nothing of the file: how the picture is turned before it is shown, the time of every frame, and
//! where the file breaks off. The product's own videos do not ask for it: their facts come with the
//! request.
//!
//! The turn of an MP4 or MOV track is the matrix of its header (ISO/IEC 14496-12 section 8.3.2) followed
//! by the movie's (8.2.2), which maps the point (p, q) of the stored picture to
//! `(a p + c q + x, b p + d q + y)`; the same definition, and the order of the two, in the maintained
//! reader: FFmpeg's `libavutil/display.h` and `mov_read_tkhd` of `libavformat/mov.c`. The turn of a
//! Matroska track is the pose of its projection (<https://www.matroska.org/technical/elements.html>,
//! `ProjectionPoseRoll`: counter-clockwise degrees; a yaw of 180 mirrors, and comes first), read as
//! `mkv_create_display_matrix` of `libavformat/matroskadec.c` reads it.

#![forbid(unsafe_code)]

use std::io::{Read, Seek, SeekFrom};

use mp4_atom::Matrix;

use crate::error::VideoError;

/// How a stored picture is turned before it is shown: a clockwise turn, then a mirroring of left and
/// right.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Orientation {
    /// 0, 90, 180 or 270 degrees clockwise.
    pub rotation_deg: i32,
    /// Left and right are swapped after the turn.
    pub mirrored: bool,
}

/// How far a matrix or a pose may be from a quarter turn: what is lost where a writer rounds a sine.
const TURN_TOLERANCE: f64 = 0.01;

/// What a clip's container says of its frames.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ClipFacts {
    /// How its pictures are turned; `None` for an angle that is no quarter turn.
    pub orientation: Option<Orientation>,
    /// The presentation time of every shown frame the file holds, in microseconds from the
    /// presentation start, in decode order.
    pub frames: Vec<i64>,
    /// The time the last frame of the video stops being shown.
    pub end_us: i64,
    /// The time of the first frame the file lists or announces and does not hold.
    pub missing_us: Option<i64>,
}

impl ClipFacts {
    /// The facts of the `listed` frames, `(start, end)` in decode order. The file holds them up to
    /// `held`: a decoder stops at the first one it lacks, whatever follows it.
    pub(crate) fn of_listed(
        orientation: Option<Orientation>,
        listed: &[(i64, i64)],
        held: usize,
    ) -> Self {
        let (there, lacking) = listed.split_at(held.min(listed.len()));
        let missing_us = lacking.iter().map(|f| f.0).filter(|&at| at >= 0).min();
        let before = |at: i64| at >= 0 && missing_us.is_none_or(|missing| at < missing);
        let last = listed.iter().map(|f| f.0).max().unwrap_or(0);
        Self {
            orientation,
            frames: there.iter().map(|f| f.0).filter(|&at| before(at)).collect(),
            // a last frame of no stated length is still shown
            end_us: listed
                .iter()
                .map(|f| f.1)
                .max()
                .unwrap_or(0)
                .max(last.saturating_add(1)),
            missing_us,
        }
    }
}

impl Orientation {
    /// The orientation of a track's `matrix` under the movie's; `None` for one that is no quarter turn
    /// with or without a mirroring. Scale and place are not looked at, as no reader applies them, and a
    /// matrix of zeros is one its writer left out.
    #[must_use]
    pub fn of_matrices(track: &Matrix, movie: &Matrix) -> Option<Self> {
        if [track, movie].iter().any(|m| m.u != 0 || m.v != 0) {
            return None;
        }
        let ([a, b, c, d], [e, f, g, h]) = (linear(track), linear(movie));
        Self::of_linear([a * e + b * g, a * f + b * h, c * e + d * g, c * f + d * h])
    }

    /// `p' = a p + c q`, `q' = b p + d q`, with y down.
    fn of_linear([a, b, c, d]: [f64; 4]) -> Option<Self> {
        let mirrored = a * d - b * c < 0.0;
        // the mirroring is the last step: undone, what is left is a turn
        let a = if mirrored { -a } else { a };
        let c = if mirrored { -c } else { c };
        let small = |part: f64, whole: f64| part.abs() <= TURN_TOLERANCE * whole.abs();
        let rotation_deg = if small(b, a) && small(c, d) && a * d > 0.0 {
            if a > 0.0 { 0 } else { 180 }
        } else if small(a, b) && small(d, c) && b * c < 0.0 {
            if b > 0.0 { 90 } else { 270 }
        } else {
            return None;
        };
        Some(Self {
            rotation_deg,
            mirrored,
        })
    }

    /// The orientation of a Matroska projection's pose, degrees. A projection that is not flat says
    /// where a viewer looks, which turns no picture.
    fn of_pose(pose: Pose) -> Option<Self> {
        if pose.kind != 0 {
            return Some(Self::default());
        }
        let mirrored = matches!(pose.yaw, 180.0 | -180.0);
        if pose.pitch != 0.0 || !(mirrored || pose.yaw == 0.0) || !pose.roll.is_finite() {
            return None;
        }
        // the pose mirrors first and turns after; turning first turns the other way
        let clockwise = if mirrored { pose.roll } else { -pose.roll };
        let (sin, cos) = clockwise.to_radians().sin_cos();
        let turn = Self::of_linear([cos, sin, -sin, cos])?;
        Some(Self { mirrored, ..turn })
    }
}

fn linear(m: &Matrix) -> [f64; 4] {
    let parts = [m.a, m.b, m.c, m.d];
    if parts == [0; 4] {
        return [1.0, 0.0, 0.0, 1.0];
    }
    parts.map(|v| f64::from(v) / 65_536.0)
}

/// The elements that lead a segment and mislead `matroska-demuxer` 0.8.1.
pub(crate) const SEEK_HEAD: u32 = 0x114D_9B74;
pub(crate) const CRC_32: u32 = 0xBF;

/// The elements of a Matroska file this module reads; `matroska-demuxer` 0.8.1 knows no projection.
mod id {
    pub(super) const SEGMENT: u32 = 0x1853_8067;
    pub(super) const TRACKS: u32 = 0x1654_AE6B;
    pub(super) const TRACK_ENTRY: u32 = 0xAE;
    pub(super) const TRACK_NUMBER: u32 = 0xD7;
    pub(super) const VIDEO: u32 = 0xE0;
    pub(super) const PROJECTION: u32 = 0x7670;
    pub(super) const PROJECTION_TYPE: u32 = 0x7671;
    pub(super) const POSE_YAW: u32 = 0x7673;
    pub(super) const POSE_PITCH: u32 = 0x7674;
    pub(super) const POSE_ROLL: u32 = 0x7675;
}

/// The largest `Tracks` element read.
const MAX_TRACKS_BYTES: u64 = 16 * 1024 * 1024;
/// The most elements looked at before `Tracks` is found, and the most in one element.
const MAX_ELEMENTS: usize = 1_000_000;
const MAX_CHILDREN: usize = 100_000;

#[derive(Debug, Clone, Copy, Default)]
struct Pose {
    kind: u64,
    yaw: f64,
    pitch: f64,
    roll: f64,
}

/// What the Matroska demuxer does not tell of a file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct SegmentFacts {
    pub(crate) orientation: Option<Orientation>,
    /// The file ends before the segment does.
    pub(crate) cut: bool,
}

fn damaged(what: &str) -> VideoError {
    VideoError::Container(format!("the Matroska file has {what}"))
}

/// An EBML number of 1 to 8 bytes (RFC 8794 section 4): its value with the length marker, its bytes,
/// and its value without the marker (`None` when every bit is set, a size that is not known).
fn number(file: &mut impl Read) -> Result<(u64, Option<u64>), VideoError> {
    let short = |_| damaged("an element that is cut short");
    let mut first = [0_u8; 1];
    file.read_exact(&mut first).map_err(short)?;
    let more = first[0].leading_zeros();
    if more > 7 {
        return Err(damaged("a number longer than 8 bytes"));
    }
    let mut value = u64::from(first[0]);
    for _ in 0..more {
        let mut next = [0_u8; 1];
        file.read_exact(&mut next).map_err(short)?;
        value = value << 8 | u64::from(next[0]);
    }
    let bits = 7 * (more + 1);
    let content = value & ((1 << bits) - 1);
    let known = content != (1 << bits) - 1;
    Ok((value, known.then_some(content)))
}

/// The next element's id and size.
fn header(file: &mut impl Read) -> Result<(u32, Option<u64>), VideoError> {
    let (id, _) = number(file)?;
    let id = u32::try_from(id).map_err(|_| damaged("an element id longer than 4 bytes"))?;
    Ok((id, number(file)?.1))
}

/// The children of the element whose content is `bytes`.
fn children(mut bytes: &[u8]) -> Result<Vec<(u32, &[u8])>, VideoError> {
    let mut found = Vec::new();
    while !bytes.is_empty() {
        let (id, size) = header(&mut bytes)?;
        let size = size
            .and_then(|size| usize::try_from(size).ok())
            .ok_or_else(|| damaged("an element of no size in its track list"))?;
        let (content, rest) = bytes
            .split_at_checked(size)
            .ok_or_else(|| damaged("an element that is cut short"))?;
        if found.len() >= MAX_CHILDREN {
            return Err(damaged("a track list of too many small parts"));
        }
        found.push((id, content));
        bytes = rest;
    }
    Ok(found)
}

fn unsigned(bytes: &[u8]) -> u64 {
    bytes
        .iter()
        .fold(0, |value, byte| value << 8 | u64::from(*byte))
}

/// A float element: 0, 4 or 8 bytes (RFC 8794 section 7.3).
fn float(bytes: &[u8]) -> Result<f64, VideoError> {
    if bytes.is_empty() {
        return Ok(0.0);
    }
    if let Ok(four) = <[u8; 4]>::try_from(bytes) {
        return Ok(f64::from(f32::from_be_bytes(four)));
    }
    <[u8; 8]>::try_from(bytes)
        .map(f64::from_be_bytes)
        .map_err(|_| damaged("a float of an odd length"))
}

/// The pose of the projection of the track `number`.
fn pose_of(tracks: &[u8], number: u64) -> Result<Pose, VideoError> {
    let mut pose = Pose::default();
    for (id, entry) in children(tracks)? {
        if id != id::TRACK_ENTRY {
            continue;
        }
        let entry = children(entry)?;
        let is = |&(id, bytes): &(u32, &[u8])| id == id::TRACK_NUMBER && unsigned(bytes) == number;
        if !entry.iter().any(is) {
            continue;
        }
        for (_, video) in entry.iter().filter(|e| e.0 == id::VIDEO) {
            for (_, projection) in children(video)?.iter().filter(|e| e.0 == id::PROJECTION) {
                for (id, bytes) in children(projection)? {
                    match id {
                        id::PROJECTION_TYPE => pose.kind = unsigned(bytes),
                        id::POSE_YAW => pose.yaw = float(bytes)?,
                        id::POSE_PITCH => pose.pitch = float(bytes)?,
                        id::POSE_ROLL => pose.roll = float(bytes)?,
                        _ => {}
                    }
                }
            }
        }
    }
    Ok(pose)
}

/// The place and the id of the first element inside the segment; `None` for a file that has none in order.
pub(crate) fn first_child(file: &mut (impl Read + Seek)) -> Option<(u64, u32)> {
    let (_, size) = header(file).ok()?;
    let size = i64::try_from(size?).ok()?;
    file.seek(SeekFrom::Current(size)).ok()?;
    let (segment, _) = header(file).ok()?;
    if segment != id::SEGMENT {
        return None;
    }
    let at = file.stream_position().ok()?;
    header(file).ok().map(|(id, _)| (at, id))
}

/// The facts of the Matroska `file` of `file_len` bytes about its video track `track`.
pub(crate) fn of_segment(
    file: &mut (impl Read + Seek),
    file_len: u64,
    track: u64,
) -> Result<SegmentFacts, VideoError> {
    let lost = |_| damaged("a place that cannot be read");
    file.seek(SeekFrom::Start(0)).map_err(lost)?;
    let mut cut = false;
    for _ in 0..MAX_ELEMENTS {
        let (id, size) = header(file)?;
        let at = file.stream_position().map_err(lost)?;
        match (id, size) {
            (id::SEGMENT, size) => {
                cut = size.is_some_and(|size| at.saturating_add(size) > file_len);
            }
            (id::TRACKS, Some(size)) if size <= MAX_TRACKS_BYTES => {
                let mut bytes = Vec::new();
                file.take(size).read_to_end(&mut bytes).map_err(lost)?;
                return Ok(SegmentFacts {
                    orientation: Orientation::of_pose(pose_of(&bytes, track)?),
                    cut,
                });
            }
            (_, Some(size)) if id != id::TRACKS => {
                file.seek(SeekFrom::Start(at.saturating_add(size)))
                    .map_err(lost)?;
            }
            _ => break,
        }
    }
    Err(damaged("no list of tracks that can be read"))
}

#[cfg(test)]
mod tests;
