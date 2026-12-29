//! MP4 and MOV files read into packets for the decoder.
//!
//! The container is read with `mp4-atom` 0.17.1 (<https://docs.rs/mp4-atom/0.17.1/mp4_atom/>): the
//! top-level atoms are walked by header and skipped by seeking, so a large `mdat` is never read,
//! `moov` is decoded, and the sample tables of the first video track become one in-memory list of
//! samples (file offset, size, decode and composition time, key frame). Packets are read from the
//! file when asked for.
//!
//! Rules, from the codec matrix of run RV5 (`docs/research/video_engine.md`):
//! - H.264, HEVC, VP9 and AV1 are accepted; any other video codec is [`VideoError::Unsupported`]
//!   (the prepared copy cures it); a file with no video track is [`VideoError::NoVideo`];
//! - a file with no `moov`, a damaged `moov` or a sample that points outside the file is unreadable;
//! - a fragmented file (`moov` with `mvex`) takes its samples from the `moof` boxes that follow
//!   (`crate::fragments`); `WebM` and Matroska are [`crate::matroska`] ([`open`] picks by the first
//!   bytes); Ogg is [`VideoError::Unsupported`], and the prepared copy is an MP4;
//! - presentation time is the movie timeline of the file less its start, the way FFmpeg's
//!   `start_time` counts it: a track's samples sit where its edit list puts them (ISO/IEC 14496-12
//!   8.6.6: an empty edit is a dwell, the first non-empty edit's `media_time` is the media shown
//!   first, a track with no edit list is shown from its earliest composition time), and the start
//!   is the earliest first shown sample over the audio and video tracks. A video that starts
//!   after its audio therefore starts after zero. The edit's `segment_duration` is where the track stops
//!   being shown (0 and a fragmented file, whose length the edit cannot know, have no such end, as
//!   `mov_fix_index` of FFmpeg's `libavformat/mov.c` has it); frames outside the edit are decoded where
//!   others need them and not shown.

#![forbid(unsafe_code)]

use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::os::unix::fs::FileExt;
use std::path::Path;

use mp4_atom::{
    Atom, Co64, Codec, Header, Moov, ReadAtom, ReadFrom, Stbl, StscEntry, StszSamples, Trak,
};

use crate::annexb::{length_prefixed_to_annexb, push_parameter_sets};
use crate::error::VideoError;
use crate::facts::{ClipFacts, Orientation};
use crate::fragments;
use crate::matroska::{EBML_MAGIC, MatroskaDemuxer};
use crate::reading::{Reading, lighten};

/// The largest sample read: a key frame of an 8K stream is a few megabytes.
pub const MAX_SAMPLE_BYTES: u32 = 128 * 1024 * 1024;
/// The most top-level atoms looked at before `moov` is found.
const MAX_TOP_LEVEL: usize = 10_000;

/// The video codecs NVDEC decodes that this crate demuxes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VideoCodec {
    /// H.264 / AVC.
    H264,
    /// H.265 / HEVC.
    Hevc,
    /// VP9.
    Vp9,
    /// AV1.
    Av1,
}

/// What the container says about the video.
#[derive(Debug, Clone, PartialEq)]
pub struct StreamInfo {
    /// The codec.
    pub codec: VideoCodec,
    /// The sample entry's width in pixels (the container's, which a decoder's own crop may differ from).
    pub width: u32,
    /// The sample entry's height in pixels.
    pub height: u32,
    /// The track's length in seconds.
    pub duration_s: f64,
    /// How many samples the track lists.
    pub samples: usize,
    /// Where the presentation starts on the container's own timeline, in seconds: the earliest
    /// first shown sample of the audio and video tracks (FFmpeg's `start_time`). Packet times
    /// count from it.
    pub start_s: f64,
}

/// One access unit, in the form the decoder's parser takes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Packet {
    /// Annex B for H.264 and HEVC, the file's own bytes for VP9 and AV1; ahead of a key frame, the
    /// parameter sets.
    pub data: Vec<u8>,
    /// Presentation time in microseconds from the presentation start; negative for a frame the
    /// edit list does not show.
    pub pts_us: i64,
    /// A key frame (random access point).
    pub key: bool,
    /// The first packet after a seek: the parser forgets the pictures before it.
    pub discontinuity: bool,
}

/// Where packets come from: a file's demuxer, or a stub in the engine's tests.
pub trait PacketSource: Send {
    /// The stream's facts.
    fn info(&self) -> &StreamInfo;
    /// Positions at the key frame at or before `t_s` (the first frame when `t_s` precedes it);
    /// returns that key frame's presentation time in seconds.
    fn seek(&mut self, t_s: f64) -> f64;
    /// The next packet in decode order, `None` at the end.
    ///
    /// # Errors
    ///
    /// [`VideoError::SampleTable`] or [`VideoError::Io`] for a sample that cannot be read, and
    /// [`VideoError::Bitstream`] for one that is not well formed.
    fn next_packet(&mut self) -> Result<Option<Packet>, VideoError>;
    /// The facts of the whole clip, for a caller that picks its frames by time. The place of the next
    /// packet stays.
    ///
    /// # Errors
    ///
    /// [`VideoError::Container`] or [`VideoError::Io`] for a file that cannot be read, and, unless a
    /// source says otherwise, [`VideoError::Unsupported`].
    fn clip_facts(&mut self) -> Result<ClipFacts, VideoError> {
        Err(VideoError::Unsupported(
            "a source that lists no frames".into(),
        ))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Sample {
    pub(crate) offset: u64,
    pub(crate) size: u32,
    /// Composition time minus the edit's media time, in media timescale units.
    pub(crate) pts: i64,
    /// How long it is shown, in media timescale units.
    pub(crate) duration: u32,
    pub(crate) key: bool,
}

/// How a sample's bytes become a packet.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Wire {
    /// Length-prefixed NAL units to Annex B, with these parameter sets (already Annex B) ahead of a key frame.
    Nal {
        length_size: u8,
        parameter_sets: Vec<u8>,
    },
    /// The sample as it is, with this header (AV1's sequence header OBU) ahead of a key frame.
    Raw { header: Vec<u8> },
}

/// Opens `path` with the demuxer its first bytes name: Matroska for an EBML document, the MP4
/// demuxer for anything else (which refuses what is not an MP4 or MOV file).
///
/// # Errors
///
/// As [`Mp4Demuxer::open`] and [`MatroskaDemuxer::open`].
pub fn open(path: &Path) -> Result<Box<dyn PacketSource>, VideoError> {
    open_as(path, Reading::VIDEO)
}

/// Opens the clip at `path`, which another app sent, as [`open`] opens a video of the product. Its reader
/// may cost less, a file that breaks off gives the frames before the break ([`ClipFacts::missing_us`]),
/// and one whose edit list has several parts is refused.
///
/// # Errors
///
/// As [`open`], and [`VideoError::Unsupported`] for an edit list this crate does not follow.
pub fn open_clip(path: &Path) -> Result<Box<dyn PacketSource>, VideoError> {
    open_as(path, Reading::CLIP)
}

fn open_as(path: &Path, reading: Reading) -> Result<Box<dyn PacketSource>, VideoError> {
    let io = |source| VideoError::Io {
        path: path.to_path_buf(),
        source,
    };
    let mut head = [0_u8; 4];
    let got = File::open(path).map_err(io)?.read(&mut head).map_err(io)?;
    if head[..got] == EBML_MAGIC {
        Ok(Box::new(MatroskaDemuxer::open_as(path, reading)?))
    } else {
        Ok(Box::new(Mp4Demuxer::open_as(path, reading)?))
    }
}

/// A demuxer over an MP4 or MOV file.
#[derive(Debug)]
pub struct Mp4Demuxer {
    file: File,
    file_len: u64,
    timescale: u32,
    samples: Vec<Sample>,
    next: usize,
    after_seek: bool,
    wire: Wire,
    info: StreamInfo,
    /// Added to a sample's media time (microseconds from its edit's `media_time`) to give its
    /// time from the presentation start: the track's dwell less the start.
    shift_us: i64,
    edit: Edit,
    orientation: Option<Orientation>,
}

impl Mp4Demuxer {
    /// Opens `path` and reads its first video track's sample tables.
    ///
    /// # Errors
    ///
    /// [`VideoError::Io`] when the file cannot be read, [`VideoError::Container`] for a file that
    /// is not an MP4 or MOV or whose `moov` is damaged or missing, [`VideoError::NoVideo`] for a
    /// file with no video track, [`VideoError::Unsupported`] for a codec or container form this
    /// crate does not take, [`VideoError::SampleTable`] for tables that disagree.
    pub fn open(path: &Path) -> Result<Self, VideoError> {
        Self::open_as(path, Reading::VIDEO)
    }

    fn open_as(path: &Path, reading: Reading) -> Result<Self, VideoError> {
        let io = |source| VideoError::Io {
            path: path.to_path_buf(),
            source,
        };
        let mut file = File::open(path).map_err(io)?;
        let file_len = file.metadata().map_err(io)?.len();
        let moov = read_moov(&mut file, file_len, path, reading)?;
        Self::from_moov(file, file_len, &moov, reading)
    }

    fn from_moov(
        mut file: File,
        file_len: u64,
        moov: &Moov,
        reading: Reading,
    ) -> Result<Self, VideoError> {
        if moov.trak.len() > reading.tracks {
            return Err(VideoError::Container(format!(
                "{} tracks are more than the {} read",
                moov.trak.len(),
                reading.tracks
            )));
        }
        let trak = first_video_track(moov)?;
        let stbl = &trak.mdia.minf.stbl;
        let timescale = trak.mdia.mdhd.timescale;
        if timescale == 0 {
            return Err(VideoError::Container("the track's timescale is 0".into()));
        }
        let (codec, width, height, wire) = sample_entry(&stbl.stsd.codecs)?;
        let place = Placement::of(trak, moov.mvhd.timescale)?;
        if reading.clip && !place.simple {
            return Err(VideoError::Unsupported(
                "an edit list of several parts".into(),
            ));
        }
        let (mut samples, earliest, audio_start_us) = if moov.mvex.is_none() {
            (
                build_samples(stbl, place.media_time(), reading)?,
                Earliest::of_tables(stbl, place.media_time),
                audio_start_us(moov),
            )
        } else {
            let (mut samples, audio) =
                fragments::read_samples(&mut file, file_len, (moov, trak), reading)?;
            let mut earliest = Earliest::default();
            for s in &mut samples {
                earliest.see(s.pts, place.media_time);
                s.pts -= place.media_time();
            }
            (samples, earliest, audio)
        };
        if !samples.iter().any(|s| s.key) {
            return Err(VideoError::SampleTable("the track has no key frame".into()));
        }
        let video_start_us = place.start_us(&earliest);
        let start_us = audio_start_us.map_or(video_start_us, |audio| audio.min(video_start_us));
        let edit = place.edit(&samples, moov.mvex.is_some());
        // nothing after the last frame the edit shows is needed
        let needed = samples.iter().rposition(|s| edit.shows(s.pts));
        samples.truncate(needed.map_or(samples.len(), |last| last + 1));
        let shown = samples.iter().map(|s| s.pts).filter(|&pts| edit.shows(pts));
        let duration_s = shown.max().map_or(0.0, |last| {
            let media_start_us = video_start_us - place.dwell_us;
            (ticks_to_us(last, timescale) - media_start_us).max(0) as f64 / 1e6
        });
        let info = StreamInfo {
            codec,
            width,
            height,
            duration_s,
            samples: samples.len(),
            start_s: start_us as f64 / 1e6,
        };
        Ok(Self {
            file,
            file_len,
            timescale,
            samples,
            next: 0,
            after_seek: false,
            wire,
            info,
            shift_us: place.dwell_us - start_us,
            edit,
            orientation: Orientation::of_matrices(&trak.tkhd.matrix, &moov.mvhd.matrix),
        })
    }

    fn pts_us(&self, pts: i64) -> i64 {
        ticks_to_us(pts, self.timescale).saturating_add(self.shift_us)
    }

    /// The time of a sample at `pts` as its packet carries it: negative for one the edit does not show.
    fn shown_us(&self, pts: i64) -> i64 {
        let at = self.pts_us(pts);
        if self.edit.shows(pts) || at < 0 {
            at
        } else {
            -1 - at
        }
    }

    /// Whether the file holds the bytes of `sample`.
    fn holds(&self, sample: &Sample) -> bool {
        let end = sample.offset.checked_add(u64::from(sample.size));
        end.is_some_and(|end| end <= self.file_len)
    }

    fn read_sample(&self, sample: &Sample) -> Result<Vec<u8>, VideoError> {
        if sample.size > MAX_SAMPLE_BYTES {
            return Err(VideoError::SampleTable(format!(
                "a sample of {} bytes is larger than the {MAX_SAMPLE_BYTES} the demuxer reads",
                sample.size
            )));
        }
        if !self.holds(sample) {
            return Err(VideoError::SampleTable(format!(
                "a sample at {} of {} bytes lies past the end of the {}-byte file",
                sample.offset, sample.size, self.file_len
            )));
        }
        let mut bytes = vec![0_u8; sample.size as usize];
        self.file
            .read_exact_at(&mut bytes, sample.offset)
            .map_err(|e| VideoError::SampleTable(format!("a sample cannot be read: {e}")))?;
        Ok(bytes)
    }
}

impl PacketSource for Mp4Demuxer {
    fn info(&self) -> &StreamInfo {
        &self.info
    }

    fn seek(&mut self, t_s: f64) -> f64 {
        let target = (t_s.max(0.0) * 1e6) as i64;
        // The last key frame whose presentation time is not after the target; the first frame
        // when the target precedes every key frame.
        let at = self
            .samples
            .iter()
            .enumerate()
            .filter(|(_, s)| s.key && self.pts_us(s.pts) <= target)
            .max_by_key(|(_, s)| s.pts)
            .map_or(0, |(i, _)| i);
        self.next = at;
        self.after_seek = at != 0;
        self.samples
            .get(at)
            .map_or(0.0, |s| self.pts_us(s.pts).max(0) as f64 / 1e6)
    }

    fn next_packet(&mut self) -> Result<Option<Packet>, VideoError> {
        let Some(sample) = self.samples.get(self.next).copied() else {
            return Ok(None);
        };
        // A sample that cannot be turned into a packet is passed over: the next call reads the
        // next one, so a damaged sample is lost and not a loop on the same bytes.
        self.next += 1;
        let bytes = self.read_sample(&sample)?;
        let mut data = Vec::with_capacity(bytes.len() + 64);
        match &self.wire {
            Wire::Nal {
                length_size,
                parameter_sets,
            } => {
                if sample.key {
                    data.extend_from_slice(parameter_sets);
                }
                length_prefixed_to_annexb(&bytes, *length_size, &mut data)?;
            }
            Wire::Raw { header } => {
                if sample.key {
                    data.extend_from_slice(header);
                }
                data.extend_from_slice(&bytes);
            }
        }
        let packet = Packet {
            data,
            pts_us: self.shown_us(sample.pts),
            key: sample.key,
            discontinuity: std::mem::take(&mut self.after_seek),
        };
        Ok(Some(packet))
    }

    fn clip_facts(&mut self) -> Result<ClipFacts, VideoError> {
        let times = |s: &Sample| {
            let start = self.shown_us(s.pts);
            if start < 0 {
                return (start, start);
            }
            let end = s.pts.saturating_add(i64::from(s.duration));
            (
                start,
                self.pts_us(self.edit.end.map_or(end, |last| end.min(last))),
            )
        };
        let listed: Vec<(i64, i64)> = self.samples.iter().map(times).collect();
        let held = self.samples.iter().take_while(|s| self.holds(s)).count();
        Ok(ClipFacts::of_listed(self.orientation, &listed, held))
    }
}

/// Reads the top-level atoms up to `moov` and decodes it.
fn read_moov(
    file: &mut File,
    file_len: u64,
    path: &Path,
    reading: Reading,
) -> Result<Moov, VideoError> {
    let mut head = [0_u8; 12];
    let got = file.read(&mut head).map_err(|source| VideoError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    if head[..got].starts_with(&EBML_MAGIC) {
        return Err(VideoError::Unsupported(
            "WebM or Matroska (open it with the Matroska demuxer)".into(),
        ));
    }
    if head[..got].starts_with(b"OggS") {
        return Err(VideoError::Unsupported("Ogg (no demuxer)".into()));
    }
    let container = |e: mp4_atom::Error| VideoError::Container(e.to_string());
    let seek_err = |source| VideoError::Io {
        path: path.to_path_buf(),
        source,
    };
    file.seek(SeekFrom::Start(0)).map_err(seek_err)?;
    for _ in 0..MAX_TOP_LEVEL {
        let Some(header) = <Option<Header> as ReadFrom>::read_from(file).map_err(container)? else {
            break;
        };
        if header.kind == Moov::KIND {
            let size = header.size.map_or(file_len, |s| s as u64);
            if size > reading.index_bytes {
                return Err(VideoError::Container(format!(
                    "moov of {size} bytes is larger than the {} read",
                    reading.index_bytes
                )));
            }
            let mut body = file.take(size);
            if !reading.clip {
                return Moov::read_atom(&header, &mut body).map_err(container);
            }
            let mut bytes = Vec::new();
            body.read_to_end(&mut bytes).map_err(seek_err)?;
            lighten(&mut bytes)?;
            return Moov::read_atom(&header, &mut bytes.as_slice()).map_err(container);
        }
        let Some(size) = header.size else {
            break;
        };
        file.seek(SeekFrom::Current(i64::try_from(size).map_err(|_| {
            VideoError::Container("an atom of absurd size".into())
        })?))
        .map_err(seek_err)?;
    }
    Err(VideoError::Container("the file has no moov atom".into()))
}

fn first_video_track(moov: &Moov) -> Result<&Trak, VideoError> {
    moov.trak
        .iter()
        .find(|t| t.mdia.hdlr.handler.as_ref() == b"vide")
        .ok_or_else(|| {
            VideoError::NoVideo(format!("{} track(s), none of them video", moov.trak.len()))
        })
}

/// The codec, the sample entry's size, and how its samples become packets.
fn sample_entry(codecs: &[Codec]) -> Result<(VideoCodec, u32, u32, Wire), VideoError> {
    let Some(entry) = codecs.first() else {
        return Err(VideoError::NoVideo("the track has no sample entry".into()));
    };
    let size = |v: &mp4_atom::Visual| (u32::from(v.width), u32::from(v.height));
    match entry {
        Codec::Avc1(c) => Ok(avc(&c.visual, &c.avcc)),
        Codec::Avc3(c) => Ok(avc(&c.visual, &c.avcc)),
        Codec::Hev1(c) => Ok(hevc(&c.visual, &c.hvcc)),
        Codec::Hvc1(c) => Ok(hevc(&c.visual, &c.hvcc)),
        Codec::Vp09(c) => {
            let (w, h) = size(&c.visual);
            Ok((VideoCodec::Vp9, w, h, Wire::Raw { header: Vec::new() }))
        }
        Codec::Av01(c) => {
            let (w, h) = size(&c.visual);
            Ok((
                VideoCodec::Av1,
                w,
                h,
                Wire::Raw {
                    header: c.av1c.config_obus.clone(),
                },
            ))
        }
        other => Err(VideoError::Unsupported(format!(
            "video codec {}",
            codec_name(other)
        ))),
    }
}

fn codec_name(codec: &Codec) -> String {
    let debug = format!("{codec:?}");
    debug
        .split(['(', ' ', '{'])
        .next()
        .unwrap_or("unknown")
        .to_owned()
}

fn avc(visual: &mp4_atom::Visual, avcc: &mp4_atom::Avcc) -> (VideoCodec, u32, u32, Wire) {
    let mut parameter_sets = Vec::new();
    push_parameter_sets(
        avcc.sequence_parameter_sets
            .iter()
            .chain(&avcc.picture_parameter_sets)
            .map(Vec::as_slice),
        &mut parameter_sets,
    );
    (
        VideoCodec::H264,
        u32::from(visual.width),
        u32::from(visual.height),
        Wire::Nal {
            length_size: avcc.length_size,
            parameter_sets,
        },
    )
}

fn hevc(visual: &mp4_atom::Visual, hvcc: &mp4_atom::Hvcc) -> (VideoCodec, u32, u32, Wire) {
    let mut parameter_sets = Vec::new();
    push_parameter_sets(
        hvcc.arrays
            .iter()
            .flat_map(|a| a.nalus.iter().map(Vec::as_slice)),
        &mut parameter_sets,
    );
    (
        VideoCodec::Hevc,
        u32::from(visual.width),
        u32::from(visual.height),
        Wire::Nal {
            length_size: hvcc.length_size_minus_one.saturating_add(1),
            parameter_sets,
        },
    )
}

/// Microseconds in `ticks` of a `timescale` (a zero timescale reads as microseconds).
fn ticks_to_us(ticks: i64, timescale: u32) -> i64 {
    let us = i128::from(ticks) * 1_000_000 / i128::from(timescale.max(1));
    i64::try_from(us).unwrap_or(if us < 0 { i64::MIN } else { i64::MAX })
}

/// Where a track's media sits on the movie timeline (ISO/IEC 14496-12 8.6.6, edit list box).
#[derive(Debug, Clone, Copy)]
pub(crate) struct Placement {
    /// The leading empty edits (`media_time` -1): the track shows nothing for this long.
    dwell_us: i64,
    /// The media time of the first non-empty edit, in the media timescale; `None` without one.
    pub(crate) media_time: Option<i64>,
    /// How long the first non-empty edit shows, in the media timescale; `None` when it does not say.
    length: Option<i64>,
    /// The list has one part at the usual rate, or none: what this crate follows whole.
    simple: bool,
    timescale: u32,
}

/// The media a track shows, in the media timescale from the start of its edit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Edit {
    start: i64,
    /// The first time that is not shown.
    end: Option<i64>,
}

impl Edit {
    /// Of a track whose every sample is shown.
    const ALL: Self = Self {
        start: i64::MIN,
        end: None,
    };

    fn shows(&self, pts: i64) -> bool {
        pts >= self.start && self.end.is_none_or(|end| pts < end)
    }
}

impl Placement {
    pub(crate) fn of(trak: &Trak, movie_timescale: u32) -> Result<Self, VideoError> {
        let timescale = trak.mdia.mdhd.timescale;
        if timescale == 0 {
            return Err(VideoError::Container("the track's timescale is 0".into()));
        }
        let mut dwell_us = 0_i64;
        let mut media_time = None;
        let mut length = None;
        let entries = trak
            .edts
            .as_ref()
            .and_then(|e| e.elst.as_ref())
            .map_or(&[][..], |l| l.entries.as_slice());
        for entry in entries {
            match entry.media_time {
                None => {
                    if movie_timescale == 0 {
                        return Err(VideoError::Container("the movie's timescale is 0".into()));
                    }
                    let ticks = i64::try_from(entry.segment_duration).map_err(|_| {
                        VideoError::Container("an empty edit's duration is out of range".into())
                    })?;
                    dwell_us = dwell_us.saturating_add(ticks_to_us(ticks, movie_timescale));
                }
                Some(t) => {
                    media_time = Some(i64::try_from(t).map_err(|_| {
                        VideoError::Container("an edit's media time is out of range".into())
                    })?);
                    let ticks = u128::from(entry.segment_duration) * u128::from(timescale);
                    length = ticks
                        .checked_div(u128::from(movie_timescale))
                        .and_then(|ticks| i64::try_from(ticks).ok())
                        .filter(|&ticks| ticks > 0);
                    break;
                }
            }
        }
        let mut shows = entries.iter().filter(|e| e.media_time.is_some());
        let first = shows.next();
        let usual =
            first.is_none_or(|e| (e.media_rate.integer(), e.media_rate.decimal()) == (1, 0));
        let simple = usual && shows.next().is_none();
        Ok(Self {
            dwell_us,
            media_time,
            // an edit this crate does not follow whole says nothing of where the track ends
            length: length.filter(|_| simple),
            simple,
            timescale,
        })
    }

    /// The media time the samples are counted from.
    fn media_time(&self) -> i64 {
        self.media_time.unwrap_or(0)
    }

    /// What the track shows of its `samples`, whose times count from the edit. An edit that shows none of
    /// them is not one to go by, and that of a file in fragments cannot know their length.
    fn edit(&self, samples: &[Sample], in_fragments: bool) -> Edit {
        let edit = self.media_time.map(|_| Edit {
            start: 0,
            end: self.length.filter(|_| !in_fragments),
        });
        edit.filter(|edit| samples.iter().any(|s| edit.shows(s.pts)))
            .unwrap_or(Edit::ALL)
    }

    /// The movie-timeline time, from the start of the movie, of the track's first shown sample.
    pub(crate) fn start_us(&self, earliest: &Earliest) -> i64 {
        let first = earliest.shown.or(earliest.any).unwrap_or(0);
        self.dwell_us
            .saturating_add(ticks_to_us(first - self.media_time(), self.timescale))
    }
}

/// The earliest composition time (`dts + ctts`) of a track, in its media timescale.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct Earliest {
    /// Among the samples at or after the edit's `media_time` (the ones the edit shows); every
    /// sample when there is no edit.
    shown: Option<i64>,
    /// Among every sample, for an edit that shows none of them.
    any: Option<i64>,
}

impl Earliest {
    /// Takes a sample at `pts` into account; `floor` is the edit's `media_time`.
    pub(crate) fn see(&mut self, pts: i64, floor: Option<i64>) {
        let sooner = |best: Option<i64>| Some(best.map_or(pts, |best| best.min(pts)));
        self.any = sooner(self.any);
        if floor.is_none_or(|floor| pts >= floor) {
            self.shown = sooner(self.shown);
        }
    }

    /// From the run-length tables, in time proportional to their runs, not to the samples.
    fn of_tables(stbl: &Stbl, floor: Option<i64>) -> Self {
        Self {
            shown: earliest_composition(stbl, floor),
            any: earliest_composition(stbl, None),
        }
    }
}

/// The smallest `dts + ctts` of the sample tables, among the samples at or after `floor`.
///
/// Within a stretch where `stts` and `ctts` both hold one value the times rise with the sample
/// (a decode delta is never negative), so each stretch needs only its first time, or the first
/// that reaches `floor`.
fn earliest_composition(stbl: &Stbl, floor: Option<i64>) -> Option<i64> {
    let deltas = &stbl.stts.entries;
    let offsets: &[mp4_atom::CttsEntry] = stbl.ctts.as_ref().map_or(&[], |c| &c.entries);
    let mut best: Option<i64> = None;
    let (mut di, mut d_left) = (0_usize, deltas.first().map_or(0, |e| e.sample_count));
    let (mut oi, mut o_left) = (0_usize, offsets.first().map_or(0, |e| e.sample_count));
    let mut dts = 0_i64;
    while di < deltas.len() {
        if d_left == 0 {
            di += 1;
            d_left = deltas.get(di).map_or(0, |e| e.sample_count);
            continue;
        }
        while o_left == 0 && oi < offsets.len() {
            oi += 1;
            o_left = offsets.get(oi).map_or(0, |e| e.sample_count);
        }
        let delta = i64::from(deltas[di].sample_delta);
        // the offsets are spent after the last `ctts` run: the rest have none
        let (offset, run) = offsets
            .get(oi)
            .map_or((0, d_left), |o| (o.sample_offset, d_left.min(o_left)));
        let first = dts.saturating_add(offset);
        let candidate = match floor {
            Some(f) if first < f => (delta > 0)
                .then(|| {
                    let k = (i128::from(f) - i128::from(first) + i128::from(delta) - 1)
                        / i128::from(delta);
                    (k < i128::from(run)).then(|| i128::from(first) + k * i128::from(delta))
                })
                .flatten()
                .and_then(|t| i64::try_from(t).ok()),
            _ => Some(first),
        };
        best = match (best, candidate) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (a, b) => a.or(b),
        };
        dts = dts.saturating_add(delta.saturating_mul(i64::from(run)));
        d_left -= run;
        if oi < offsets.len() {
            o_left -= run;
        }
    }
    best
}

/// The audio tracks of the movie.
pub(crate) fn audio_tracks(moov: &Moov) -> impl Iterator<Item = &Trak> {
    let sound = |t: &&Trak| t.mdia.hdlr.handler.as_ref() == b"soun";
    moov.trak.iter().filter(sound)
}

/// The movie-timeline start of the earliest audio track, `None` when there is none or none can
/// be read: the audio only ever moves the start earlier, so a damaged audio track is not a
/// reason to refuse the video.
fn audio_start_us(moov: &Moov) -> Option<i64> {
    let starts = audio_tracks(moov).filter_map(|trak| {
        let place = Placement::of(trak, moov.mvhd.timescale).ok()?;
        let earliest = Earliest::of_tables(&trak.mdia.minf.stbl, place.media_time);
        Some(place.start_us(&earliest))
    });
    starts.min()
}

/// Expands the sample tables into one entry per sample.
fn build_samples(
    stbl: &Stbl,
    media_time: i64,
    reading: Reading,
) -> Result<Vec<Sample>, VideoError> {
    let table = |what: String| VideoError::SampleTable(what);
    // The count is a `u32` of the file: it is bounded before any vector of that length is built
    // (`vec![size; 0xFFFF_FFF0]` is a 16 GiB allocation, and a failed allocation aborts the process).
    let claimed = match &stbl.stsz.samples {
        StszSamples::Identical { count, .. } => *count as usize,
        StszSamples::Different { sizes } => sizes.len(),
    };
    if claimed == 0 {
        return Err(VideoError::NoVideo(
            "the video track lists no samples".into(),
        ));
    }
    if claimed > reading.samples {
        return Err(table(format!(
            "{claimed} samples are more than the {} read",
            reading.samples
        )));
    }
    let sizes: Vec<u32> = match &stbl.stsz.samples {
        StszSamples::Identical { size, .. } => vec![*size; claimed],
        StszSamples::Different { sizes } => sizes.clone(),
    };
    let mut samples = place_samples(stbl, &sizes)?;
    apply_times(stbl, &mut samples, media_time)?;
    mark_key_frames(stbl, &mut samples)?;
    Ok(samples)
}

/// Offsets: the chunk offsets and the `stsc` runs say where each sample starts.
fn place_samples(stbl: &Stbl, sizes: &[u32]) -> Result<Vec<Sample>, VideoError> {
    let table = |what: String| VideoError::SampleTable(what);
    let count = sizes.len();
    let offsets: Vec<u64> = match (&stbl.stco, &stbl.co64) {
        (_, Some(Co64 { entries })) => entries.clone(),
        (Some(stco), None) => stco.entries.iter().map(|o| u64::from(*o)).collect(),
        (None, None) => return Err(table("neither stco nor co64 is present".into())),
    };
    let runs = &stbl.stsc.entries;
    if runs.is_empty() {
        return Err(table("stsc lists no runs".into()));
    }
    // the run of a chunk is the last one that starts at or before it: one behind which another starts no
    // later is never that, and the rest rise with the chunks
    let mut rising: Vec<&StscEntry> = Vec::new();
    for run in runs.iter().rev() {
        if rising
            .last()
            .is_none_or(|later| run.first_chunk < later.first_chunk)
        {
            rising.push(run);
        }
    }
    let mut current = None;
    let mut samples = Vec::with_capacity(count);
    for (chunk_idx, chunk_offset) in offsets.iter().enumerate() {
        let chunk_no = u32::try_from(chunk_idx + 1).map_err(|_| table("too many chunks".into()))?;
        if samples.len() == count {
            break;
        }
        while let Some(run) = rising.pop_if(|run| run.first_chunk <= chunk_no) {
            current = Some(run);
        }
        let run = current
            .ok_or_else(|| table(format!("chunk {chunk_no} precedes the first stsc run")))?;
        let mut offset = *chunk_offset;
        for _ in 0..run.samples_per_chunk {
            let Some(size) = sizes.get(samples.len()).copied() else {
                break;
            };
            samples.push(Sample {
                offset,
                size,
                pts: 0,
                duration: 0,
                key: false,
            });
            offset = offset.saturating_add(u64::from(size));
        }
    }
    if samples.len() != count {
        return Err(table(format!(
            "the chunks hold {} samples and stsz lists {count}",
            samples.len()
        )));
    }
    Ok(samples)
}

/// Decode times from `stts`, composition offsets from `ctts`, less the edit's media time.
fn apply_times(stbl: &Stbl, samples: &mut [Sample], media_time: i64) -> Result<(), VideoError> {
    let table = |what: String| VideoError::SampleTable(what);
    let count = samples.len();
    let mut dts = 0_i64;
    let mut at = 0_usize;
    for run in &stbl.stts.entries {
        for _ in 0..run.sample_count {
            let Some(slot) = samples.get_mut(at) else {
                return Err(table("stts lists more samples than stsz".into()));
            };
            slot.pts = dts;
            slot.duration = run.sample_delta;
            dts += i64::from(run.sample_delta);
            at += 1;
        }
    }
    if at != count {
        return Err(table(format!("stts lists {at} samples and stsz {count}")));
    }
    let mut at = 0_usize;
    for run in stbl.ctts.iter().flat_map(|c| &c.entries) {
        for _ in 0..run.sample_count {
            let Some(slot) = samples.get_mut(at) else {
                return Err(table("ctts lists more samples than stsz".into()));
            };
            slot.pts += run.sample_offset;
            at += 1;
        }
    }
    for sample in samples {
        sample.pts -= media_time;
    }
    Ok(())
}

/// Key frames: `stss` lists them (1-based); without it every sample is one.
fn mark_key_frames(stbl: &Stbl, samples: &mut [Sample]) -> Result<(), VideoError> {
    let count = samples.len();
    match &stbl.stss {
        None => samples.iter_mut().for_each(|s| s.key = true),
        Some(stss) => {
            for no in &stss.entries {
                let idx = (*no as usize)
                    .checked_sub(1)
                    .filter(|i| *i < count)
                    .ok_or_else(|| {
                        VideoError::SampleTable(format!("stss names sample {no} of {count}"))
                    })?;
                samples[idx].key = true;
            }
        }
    }
    if samples.iter().any(|s| s.key) {
        Ok(())
    } else {
        Err(VideoError::SampleTable("the track has no key frame".into()))
    }
}
