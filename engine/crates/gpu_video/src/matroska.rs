//! `WebM` and Matroska files read into packets for the decoder.
//!
//! The container is read with `matroska-demuxer` 0.8.1
//! (<https://docs.rs/matroska-demuxer/0.8.1/matroska_demuxer/>, licence Zlib OR MIT OR Apache-2.0,
//! the maintained Matroska demuxer; written here only what it does not do): the first video track
//! becomes the stream, its frames become packets in decode order, and a seek lands on the key
//! frame at or before the time asked for.
//!
//! Codecs follow the MP4 rule ([`crate::demux`]): H.264 and HEVC (their `CodecPrivate` is the
//! `avcC` or `hvcC` record, read here for the length size and parameter sets), VP9, and AV1 (the
//! `CodecPrivate` is an `av1C` record whose config OBUs follow a four-byte header); VP8 and every
//! other codec is [`VideoError::Unsupported`], which the prepared copy cures.
//!
//! A track's `ContentEncoding` of header stripping (the one every frame loses the same leading
//! bytes to, which mkvmerge does for some codecs) is undone: the stripped bytes come back at the
//! front of each frame. Every other encoding (zlib, bzlib, lzo1x, encryption) is refused by name.
//!
//! Presentation time starts where the file's first audio or video frame is shown, the way
//! FFmpeg's `start_time` takes it (the earliest start over the audio and video tracks): the
//! earliest block timestamp of each of those tracks among its first frames (the first cluster;
//! a block's timestamp is a presentation time, so a frame that is decoded later may be shown
//! earlier). A video that starts after its audio therefore starts after zero.

#![forbid(unsafe_code)]

use std::fs::File;
use std::io::BufReader;
use std::path::{Path, PathBuf};

use matroska_demuxer::{
    ContentCompAlgo, ContentEncoding, ContentEncodingValue, DemuxError, Frame, MatroskaFile,
    TrackType,
};

use crate::annexb::{length_prefixed_to_annexb, push_parameter_sets};
use crate::demux::{Packet, PacketSource, StreamInfo, VideoCodec, Wire};
use crate::error::VideoError;

/// The first bytes of an EBML document, which Matroska and `WebM` files are.
pub const EBML_MAGIC: [u8; 4] = [0x1A, 0x45, 0xDF, 0xA3];
/// How far ahead of a seek's target the first search for a key frame starts, in seconds.
const FIRST_WINDOW_S: u64 = 5;
/// The largest frame read: a key frame of an 8K stream is a few megabytes.
const MAX_FRAME_BYTES: usize = 128 * 1024 * 1024;

type Reader = BufReader<File>;

/// A demuxer over a `WebM` or Matroska file.
pub struct MatroskaDemuxer {
    path: PathBuf,
    file: MatroskaFile<Reader>,
    track: u64,
    /// Nanoseconds per timestamp tick.
    scale_ns: u64,
    /// The earliest first frame of the audio and video tracks, which presentation time counts from.
    origin: u64,
    /// The first video frame in file order: the key frame a seek to the start lands on.
    video_first: u64,
    wire: Wire,
    /// The bytes the file's header stripping removed from the front of every frame.
    prefix: Vec<u8>,
    info: StreamInfo,
    after_seek: bool,
}

fn container(e: &DemuxError) -> VideoError {
    VideoError::Container(e.to_string())
}

fn open_file(path: &Path) -> Result<MatroskaFile<Reader>, VideoError> {
    let io = |source| VideoError::Io {
        path: path.to_path_buf(),
        source,
    };
    let file = File::open(path).map_err(io)?;
    MatroskaFile::open(BufReader::new(file)).map_err(|e| match e {
        DemuxError::IoError(source) => io(source),
        other => container(&other),
    })
}

impl MatroskaDemuxer {
    /// Opens `path` and finds its first video track.
    ///
    /// # Errors
    ///
    /// [`VideoError::Io`] when the file cannot be read, [`VideoError::Container`] for a file that
    /// is not a Matroska document or is damaged, [`VideoError::NoVideo`] for a file with no video
    /// track (or one that holds no frame), [`VideoError::Unsupported`] for a codec NVDEC lacks.
    pub fn open(path: &Path) -> Result<Self, VideoError> {
        let mut file = open_file(path)?;
        let scale_ns = file.info().timestamp_scale().get();
        let duration_ticks = file.info().duration();
        let audio: Vec<u64> = file
            .tracks()
            .iter()
            .filter(|t| t.track_type() == TrackType::Audio)
            .map(|t| t.track_number().get())
            .collect();
        let prefix;
        let (track, codec, width, height, wire) = {
            let video = file
                .tracks()
                .iter()
                .find(|t| t.track_type() == TrackType::Video)
                .ok_or_else(|| {
                    VideoError::NoVideo(format!(
                        "{} track(s), none of them video",
                        file.tracks().len()
                    ))
                })?;
            let settings = video.video().ok_or_else(|| {
                VideoError::Container("the video track has no video settings".into())
            })?;
            let (codec, wire) = codec_of(video.codec_id(), video.codec_private())?;
            prefix = frame_prefix(video.content_encodings())?;
            (
                video.track_number().get(),
                codec,
                u32::try_from(settings.pixel_width().get()).unwrap_or(u32::MAX),
                u32::try_from(settings.pixel_height().get()).unwrap_or(u32::MAX),
                wire,
            )
        };
        let (origin, video_first) = find_start(&mut file, track, &audio)?;
        let duration_s = duration_ticks.map_or(0.0, |d| d * scale_ns as f64 / 1e9);
        let info = StreamInfo {
            codec,
            width,
            height,
            duration_s,
            samples: 0,
            start_s: origin as f64 * scale_ns as f64 / 1e9,
        };
        Ok(Self {
            path: path.to_path_buf(),
            file: open_file(path)?,
            track,
            scale_ns,
            origin,
            video_first,
            wire,
            prefix,
            info,
            after_seek: false,
        })
    }

    fn pts_us(&self, timestamp: u64) -> i64 {
        let ticks = i128::from(timestamp) - i128::from(self.origin);
        let us = ticks * i128::from(self.scale_ns) / 1000;
        i64::try_from(us).unwrap_or(if us < 0 { i64::MIN } else { i64::MAX })
    }

    /// The next frame of the video track, `None` at the end of the file.
    fn next_video_frame(&mut self) -> Result<Option<Frame>, VideoError> {
        let mut frame = Frame::default();
        loop {
            if !self
                .file
                .next_frame(&mut frame)
                .map_err(|e| container(&e))?
            {
                return Ok(None);
            }
            if frame.track == self.track {
                if frame.data.len() > MAX_FRAME_BYTES {
                    return Err(VideoError::SampleTable(format!(
                        "a frame of {} bytes is larger than the {MAX_FRAME_BYTES} the demuxer reads",
                        frame.data.len()
                    )));
                }
                return Ok(Some(frame));
            }
        }
    }

    /// The timestamp of the last key frame at or before `target`.
    ///
    /// The crate's `seek` goes through the Cues (which index the key frames) to the cluster at or
    /// before a time, so each try reads only a window ahead of the target; the window doubles
    /// until it holds a key frame. A file with no Cues is scanned from its start by `seek`
    /// itself, as before.
    fn key_before(&mut self, target: u64) -> Result<u64, VideoError> {
        let ticks_per_s = 1_000_000_000 / self.scale_ns;
        let mut window = FIRST_WINDOW_S.saturating_mul(ticks_per_s).max(1);
        loop {
            let from = target.saturating_sub(window);
            let at_start = from <= self.video_first;
            // frames come after the time given: one tick earlier keeps a key frame at `from`
            self.file
                .seek(if at_start { 0 } else { from - 1 })
                .map_err(|e| container(&e))?;
            let mut key = None;
            while let Some(frame) = self.next_video_frame()? {
                if frame.timestamp > target {
                    break;
                }
                if frame.is_keyframe == Some(true) {
                    key = Some(frame.timestamp);
                }
            }
            match key {
                Some(key) => return Ok(key),
                None if at_start => return Ok(self.video_first),
                None => window = window.saturating_mul(2),
            }
        }
    }
}

impl PacketSource for MatroskaDemuxer {
    fn info(&self) -> &StreamInfo {
        &self.info
    }

    fn seek(&mut self, t_s: f64) -> f64 {
        let ticks = (t_s.max(0.0) * 1e9 / self.scale_ns as f64) as u64;
        let target = self.origin.saturating_add(ticks);
        let key = self.key_before(target).unwrap_or(self.origin);
        // A failed positioning falls back to the start: the run then decodes from the first frame.
        let reopened = open_file(&self.path).and_then(|mut file| {
            if key > self.video_first {
                file.seek(key - 1).map_err(|e| container(&e))?;
            }
            Ok(file)
        });
        if let Ok(file) = reopened {
            self.file = file;
            self.after_seek = key > self.video_first;
            self.pts_us(key) as f64 / 1e6
        } else {
            self.after_seek = false;
            if let Ok(file) = open_file(&self.path) {
                self.file = file;
            }
            0.0
        }
    }

    fn next_packet(&mut self) -> Result<Option<Packet>, VideoError> {
        let Some(frame) = self.next_video_frame()? else {
            return Ok(None);
        };
        let key = frame
            .is_keyframe
            .unwrap_or(frame.timestamp == self.video_first);
        let restored;
        let body: &[u8] = if self.prefix.is_empty() {
            &frame.data
        } else {
            restored = [self.prefix.as_slice(), &frame.data].concat();
            &restored
        };
        let mut data = Vec::with_capacity(body.len() + 64);
        match &self.wire {
            Wire::Nal {
                length_size,
                parameter_sets,
            } => {
                if key {
                    data.extend_from_slice(parameter_sets);
                }
                length_prefixed_to_annexb(body, *length_size, &mut data)?;
            }
            Wire::Raw { header } => {
                if key {
                    data.extend_from_slice(header);
                }
                data.extend_from_slice(body);
            }
        }
        Ok(Some(Packet {
            data,
            pts_us: self.pts_us(frame.timestamp),
            key,
            discontinuity: std::mem::take(&mut self.after_seek),
        }))
    }
}

/// The most frames looked at after the video's first, to find each track's earliest block.
const START_PROBE_FRAMES: usize = 4096;

/// Where presentation starts: the earliest block timestamp of the video track and of the audio
/// tracks among the frames within one second of the earliest so far (the first cluster holds
/// every track's first blocks), and the first video frame in file order.
fn find_start(
    file: &mut MatroskaFile<Reader>,
    video: u64,
    audio: &[u64],
) -> Result<(u64, u64), VideoError> {
    let window = 1_000_000_000 / file.info().timestamp_scale();
    let mut frame = Frame::default();
    let mut video_first = None;
    let mut earliest = u64::MAX;
    let mut after_first = 0_usize;
    loop {
        if !file.next_frame(&mut frame).map_err(|e| container(&e))? {
            break;
        }
        if video_first.is_some() {
            after_first += 1;
            if after_first > START_PROBE_FRAMES || frame.timestamp > earliest.saturating_add(window)
            {
                break;
            }
        }
        if frame.track == video {
            video_first.get_or_insert(frame.timestamp);
            earliest = earliest.min(frame.timestamp);
        } else if audio.contains(&frame.track) {
            earliest = earliest.min(frame.timestamp);
        }
    }
    let first =
        video_first.ok_or_else(|| VideoError::NoVideo("the video track holds no frame".into()))?;
    Ok((earliest, first))
}

/// The bytes header stripping removed from every frame of a track (`ContentCompAlgo` 3, Matroska
/// element specification: the settings hold the stripped bytes), none for a track with no
/// encoding. Anything else a track says it did to its frames is refused by name.
fn frame_prefix(encodings: Option<&[ContentEncoding]>) -> Result<Vec<u8>, VideoError> {
    let Some(list) = encodings.filter(|l| !l.is_empty()) else {
        return Ok(Vec::new());
    };
    let [encoding] = list else {
        return Err(VideoError::Unsupported(format!(
            "{} Matroska content encodings on the video track",
            list.len()
        )));
    };
    let unsupported = |what: &str| VideoError::Unsupported(format!("Matroska content {what}"));
    match encoding.encoding() {
        ContentEncodingValue::Compression(c) => match c.algo() {
            // scope bit 1 is the frames, bit 2 the track's private data
            ContentCompAlgo::Stripping if encoding.scope() & 0b10 != 0 => {
                Err(unsupported("header stripping of the codec private data"))
            }
            ContentCompAlgo::Stripping if encoding.scope() & 0b1 != 0 => {
                Ok(c.settings().unwrap_or_default().to_vec())
            }
            ContentCompAlgo::Stripping => Ok(Vec::new()),
            ContentCompAlgo::Zlib => Err(unsupported("compression zlib")),
            ContentCompAlgo::Bzlib => Err(unsupported("compression bzlib")),
            ContentCompAlgo::Lzo1x => Err(unsupported("compression lzo1x")),
            ContentCompAlgo::Unknown => Err(unsupported("compression of an unknown kind")),
        },
        ContentEncodingValue::Encryption(_) => Err(unsupported("encryption")),
        ContentEncodingValue::Unknown => Err(unsupported("encoding of an unknown kind")),
    }
}

/// The codec of a Matroska `CodecID`, and how its frames become packets.
fn codec_of(id: &str, private: Option<&[u8]>) -> Result<(VideoCodec, Wire), VideoError> {
    match id {
        "V_MPEG4/ISO/AVC" => {
            let record = private
                .ok_or_else(|| VideoError::Container("an H.264 track without its avcC".into()))?;
            Ok((VideoCodec::H264, avcc(record)?))
        }
        "V_MPEGH/ISO/HEVC" => {
            let record = private
                .ok_or_else(|| VideoError::Container("an HEVC track without its hvcC".into()))?;
            Ok((VideoCodec::Hevc, hvcc(record)?))
        }
        "V_VP9" => Ok((VideoCodec::Vp9, Wire::Raw { header: Vec::new() })),
        "V_AV1" => Ok((
            VideoCodec::Av1,
            Wire::Raw {
                // an av1C record: four bytes of configuration, then the config OBUs
                header: private
                    .and_then(|p| p.get(4..))
                    .unwrap_or_default()
                    .to_vec(),
            },
        )),
        other => Err(VideoError::Unsupported(format!("video codec {other}"))),
    }
}

/// A big-endian `u16` length-prefixed record at the front of `bytes`: the record and the rest.
fn sized(bytes: &[u8]) -> Option<(&[u8], &[u8])> {
    let (len, rest) = bytes.split_at_checked(2)?;
    rest.split_at_checked(usize::from(u16::from_be_bytes([len[0], len[1]])))
}

fn short(what: &str) -> VideoError {
    VideoError::Container(format!("the {what} record is cut short"))
}

/// `count` length-prefixed NAL units from the front of `rest`, added to `sets`; what follows them.
fn take_sets<'a>(
    mut rest: &'a [u8],
    count: usize,
    sets: &mut Vec<&'a [u8]>,
    what: &str,
) -> Result<&'a [u8], VideoError> {
    for _ in 0..count {
        let (nal, after) = sized(rest).ok_or_else(|| short(what))?;
        sets.push(nal);
        rest = after;
    }
    Ok(rest)
}

/// `AVCDecoderConfigurationRecord` (ISO/IEC 14496-15 5.3.3.1): the length size and the SPS and
/// PPS NAL units.
fn avcc(record: &[u8]) -> Result<Wire, VideoError> {
    let (head, rest) = record.split_at_checked(6).ok_or_else(|| short("avcC"))?;
    let length_size = (head[4] & 0b11) + 1;
    let mut sets: Vec<&[u8]> = Vec::new();
    let rest = take_sets(rest, usize::from(head[5] & 0x1F), &mut sets, "avcC")?;
    let (pps_count, rest) = rest.split_first().ok_or_else(|| short("avcC"))?;
    take_sets(rest, usize::from(*pps_count), &mut sets, "avcC")?;
    let mut parameter_sets = Vec::new();
    push_parameter_sets(sets, &mut parameter_sets);
    Ok(Wire::Nal {
        length_size,
        parameter_sets,
    })
}

/// `HEVCDecoderConfigurationRecord` (ISO/IEC 14496-15 8.3.3.1.2): the length size and the NAL
/// arrays (VPS, SPS, PPS and the rest).
fn hvcc(record: &[u8]) -> Result<Wire, VideoError> {
    let (head, mut rest) = record.split_at_checked(23).ok_or_else(|| short("hvcC"))?;
    let length_size = (head[21] & 0b11) + 1;
    let mut sets: Vec<&[u8]> = Vec::new();
    for _ in 0..head[22] {
        let (array, after) = rest.split_at_checked(3).ok_or_else(|| short("hvcC"))?;
        rest = after;
        let count = usize::from(u16::from_be_bytes([array[1], array[2]]));
        rest = take_sets(rest, count, &mut sets, "hvcC")?;
    }
    let mut parameter_sets = Vec::new();
    push_parameter_sets(sets, &mut parameter_sets);
    Ok(Wire::Nal {
        length_size,
        parameter_sets,
    })
}

#[cfg(test)]
mod tests;
