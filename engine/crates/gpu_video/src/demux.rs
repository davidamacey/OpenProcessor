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
//! - presentation time starts at the first edit's media time, or at the earliest composition time
//!   without an edit list.

#![forbid(unsafe_code)]

use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::os::unix::fs::FileExt;
use std::path::Path;

use mp4_atom::{Atom, Co64, Codec, Header, Moov, ReadAtom, ReadFrom, Stbl, StszSamples, Trak};

use crate::annexb::{length_prefixed_to_annexb, push_parameter_sets};
use crate::error::VideoError;
use crate::fragments;
use crate::matroska::{EBML_MAGIC, MatroskaDemuxer};

/// The largest `moov` decoded. A two-hour 60 fps video has a table of a few tens of megabytes.
pub const MAX_MOOV_BYTES: u64 = 256 * 1024 * 1024;
/// The most samples one track may list.
pub const MAX_SAMPLES: usize = 8 * 1024 * 1024;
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
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Sample {
    pub(crate) offset: u64,
    pub(crate) size: u32,
    /// Composition time minus the presentation start, in media timescale units.
    pub(crate) pts: i64,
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
    let io = |source| VideoError::Io {
        path: path.to_path_buf(),
        source,
    };
    let mut head = [0_u8; 4];
    let got = File::open(path).map_err(io)?.read(&mut head).map_err(io)?;
    if head[..got] == EBML_MAGIC {
        Ok(Box::new(MatroskaDemuxer::open(path)?))
    } else {
        Ok(Box::new(Mp4Demuxer::open(path)?))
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
        let io = |source| VideoError::Io {
            path: path.to_path_buf(),
            source,
        };
        let mut file = File::open(path).map_err(io)?;
        let file_len = file.metadata().map_err(io)?.len();
        let moov = read_moov(&mut file, file_len, path)?;
        Self::from_moov(file, file_len, &moov)
    }

    fn from_moov(mut file: File, file_len: u64, moov: &Moov) -> Result<Self, VideoError> {
        let trak = first_video_track(moov)?;
        let stbl = &trak.mdia.minf.stbl;
        let timescale = trak.mdia.mdhd.timescale;
        if timescale == 0 {
            return Err(VideoError::Container("the track's timescale is 0".into()));
        }
        let (codec, width, height, wire) = sample_entry(&stbl.stsd.codecs)?;
        let samples = match &moov.mvex {
            None => {
                let start = presentation_start(trak, stbl)?;
                build_samples(stbl, start)?
            }
            Some(mvex) => {
                let trex = mvex.trex.iter().find(|t| t.track_id == trak.tkhd.track_id);
                let mut samples =
                    fragments::read_samples(&mut file, file_len, trak.tkhd.track_id, trex)?;
                let start = fragment_start(trak, &samples)?;
                for s in &mut samples {
                    s.pts -= start;
                }
                samples
            }
        };
        if !samples.iter().any(|s| s.key) {
            return Err(VideoError::SampleTable("the track has no key frame".into()));
        }
        let duration_s = samples
            .iter()
            .map(|s| s.pts)
            .max()
            .map_or(0.0, |last| last.max(0) as f64 / f64::from(timescale));
        let info = StreamInfo {
            codec,
            width,
            height,
            duration_s,
            samples: samples.len(),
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
        })
    }

    fn pts_us(&self, pts: i64) -> i64 {
        let us = i128::from(pts) * 1_000_000 / i128::from(self.timescale);
        i64::try_from(us).unwrap_or(if us < 0 { i64::MIN } else { i64::MAX })
    }

    fn read_sample(&self, sample: &Sample) -> Result<Vec<u8>, VideoError> {
        if sample.size > MAX_SAMPLE_BYTES {
            return Err(VideoError::SampleTable(format!(
                "a sample of {} bytes is larger than the {MAX_SAMPLE_BYTES} the demuxer reads",
                sample.size
            )));
        }
        let end = sample.offset.checked_add(u64::from(sample.size));
        if end.is_none_or(|end| end > self.file_len) {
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
        let target = (t_s.max(0.0) * f64::from(self.timescale)) as i64;
        // The last key frame whose presentation time is not after the target; the first frame
        // when the target precedes every key frame.
        let at = self
            .samples
            .iter()
            .enumerate()
            .filter(|(_, s)| s.key && s.pts <= target)
            .max_by_key(|(_, s)| s.pts)
            .map_or(0, |(i, _)| i);
        self.next = at;
        self.after_seek = at != 0;
        self.samples
            .get(at)
            .map_or(0.0, |s| s.pts.max(0) as f64 / f64::from(self.timescale))
    }

    fn next_packet(&mut self) -> Result<Option<Packet>, VideoError> {
        let Some(sample) = self.samples.get(self.next).copied() else {
            return Ok(None);
        };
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
            pts_us: self.pts_us(sample.pts),
            key: sample.key,
            discontinuity: std::mem::take(&mut self.after_seek),
        };
        self.next += 1;
        Ok(Some(packet))
    }
}

/// Reads the top-level atoms up to `moov` and decodes it.
fn read_moov(file: &mut File, file_len: u64, path: &Path) -> Result<Moov, VideoError> {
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
            if size > MAX_MOOV_BYTES {
                return Err(VideoError::Container(format!(
                    "moov of {size} bytes is larger than the {MAX_MOOV_BYTES} read"
                )));
            }
            let mut body = file.take(size);
            return Moov::read_atom(&header, &mut body).map_err(container);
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

/// The presentation start of a fragmented track: its first edit's media time, else its earliest
/// composition time.
fn fragment_start(trak: &Trak, samples: &[Sample]) -> Result<i64, VideoError> {
    let edit = trak
        .edts
        .as_ref()
        .and_then(|e| e.elst.as_ref())
        .and_then(|l| l.entries.iter().find_map(|e| e.media_time));
    match edit {
        Some(media_time) => i64::try_from(media_time)
            .map_err(|_| VideoError::Container("an edit's media time is out of range".into())),
        None => Ok(samples.iter().map(|s| s.pts).min().unwrap_or(0)),
    }
}

/// The composition time (media timescale) the presentation starts at.
fn presentation_start(trak: &Trak, stbl: &Stbl) -> Result<i64, VideoError> {
    let edit = trak
        .edts
        .as_ref()
        .and_then(|e| e.elst.as_ref())
        .and_then(|l| l.entries.iter().find_map(|e| e.media_time));
    if let Some(media_time) = edit {
        return i64::try_from(media_time)
            .map_err(|_| VideoError::Container("an edit's media time is out of range".into()));
    }
    // No edit list: the earliest composition time. The first decode-order sample has it unless
    // frames reorder, so the offsets are scanned.
    let min_offset = stbl
        .ctts
        .as_ref()
        .and_then(|c| c.entries.iter().map(|e| e.sample_offset).min())
        .unwrap_or(0);
    Ok(min_offset)
}

/// Expands the sample tables into one entry per sample.
fn build_samples(stbl: &Stbl, start: i64) -> Result<Vec<Sample>, VideoError> {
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
    if claimed > MAX_SAMPLES {
        return Err(table(format!(
            "{claimed} samples are more than the {MAX_SAMPLES} read"
        )));
    }
    let sizes: Vec<u32> = match &stbl.stsz.samples {
        StszSamples::Identical { size, .. } => vec![*size; claimed],
        StszSamples::Different { sizes } => sizes.clone(),
    };
    let mut samples = place_samples(stbl, &sizes)?;
    apply_times(stbl, &mut samples, start)?;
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
    let mut samples = Vec::with_capacity(count);
    for (chunk_idx, chunk_offset) in offsets.iter().enumerate() {
        let chunk_no = u32::try_from(chunk_idx + 1).map_err(|_| table("too many chunks".into()))?;
        let run = runs
            .iter()
            .rev()
            .find(|r| r.first_chunk <= chunk_no)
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

/// Decode times from `stts`, composition offsets from `ctts`, less the presentation start.
fn apply_times(stbl: &Stbl, samples: &mut [Sample], start: i64) -> Result<(), VideoError> {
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
        sample.pts -= start;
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
