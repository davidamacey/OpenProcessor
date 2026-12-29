//! The samples of a fragmented MP4: the `moof` boxes that follow `moov`, read with `mp4-atom`
//! 0.17.1 (<https://docs.rs/mp4-atom/0.17.1/mp4_atom/struct.Moof.html>, `Traf`, `Tfhd`, `Tfdt`,
//! `Trun`) into the same sample list the sample tables of a plain file give.
//!
//! Rules (ISO/IEC 14496-12, 8.8): a sample's size, duration and flags come from its `trun` entry,
//! else from the `tfhd` defaults, else from the `trex` defaults of `moov`; its data starts at the
//! fragment's base plus the run's data offset and follows the sample before it; the base is the
//! `tfhd`'s base data offset when it has one, else the start of the `moof` (the rule of
//! `default-base-is-moof` and of every muxer in use). Decode times run from the `tfdt` of each
//! fragment (or on from the last fragment's end when it has none). A sample is a key frame when
//! its flags do not set `sample_is_non_sync_sample` (bit 16).

#![forbid(unsafe_code)]

use std::fs::File;
use std::io::{Read, Seek, SeekFrom};

use mp4_atom::{Atom, Header, Moof, Moov, ReadAtom, ReadFrom, Traf, Trak};

use crate::demux::{Earliest, Placement, Sample, audio_tracks};
use crate::error::VideoError;
use crate::reading::Reading;

/// `sample_is_non_sync_sample` of the sample flags.
const NON_SYNC: u32 = 0x0001_0000;
/// The most top-level boxes looked at.
const MAX_TOP_LEVEL: usize = 1_000_000;

fn container(e: impl std::fmt::Display) -> VideoError {
    VideoError::Container(e.to_string())
}

/// The defaults a fragment's samples fall back to.
#[derive(Debug, Clone, Copy, Default)]
struct Defaults {
    duration: u32,
    size: u32,
    flags: u32,
}

impl Defaults {
    /// Those `moov` gives the samples of `trak`.
    fn of(moov: &Moov, trak: &Trak) -> Self {
        let every = moov.mvex.iter().flat_map(|mvex| &mvex.trex);
        let trex = every.into_iter().find(|t| t.track_id == trak.tkhd.track_id);
        trex.map_or_else(Self::default, |t| Self {
            duration: t.default_sample_duration,
            size: t.default_sample_size,
            flags: t.default_sample_flags,
        })
    }
}

/// The video track, whose samples are kept.
struct Video {
    id: u32,
    defaults: Defaults,
    next_dts: i64,
    samples: Vec<Sample>,
}

/// An audio track, of which only its start is asked.
struct Sound {
    id: u32,
    defaults: Defaults,
    next_dts: i64,
    place: Placement,
    earliest: Earliest,
    samples: usize,
}

/// What a file may hold.
#[derive(Clone, Copy)]
struct Bounds {
    file_len: u64,
    reading: Reading,
}

impl Bounds {
    /// Whether the file holds `sample`, which follows `before` others. A clip that breaks off lacks its
    /// last ones; a video of the product is whole.
    fn hold(&self, sample: &Sample, before: usize) -> Result<bool, VideoError> {
        if before >= self.reading.samples {
            return Err(VideoError::SampleTable(format!(
                "more than the {} samples read",
                self.reading.samples
            )));
        }
        let held = sample.offset.saturating_add(u64::from(sample.size)) <= self.file_len;
        if !held && !self.reading.clip {
            return Err(VideoError::SampleTable(format!(
                "a sample at {} of {} bytes lies past the end of the {}-byte file",
                sample.offset, sample.size, self.file_len
            )));
        }
        Ok(held)
    }
}

/// What the `moof` boxes make of the video track of `(moov, trak)`: every sample, with its decode time
/// plus composition offset as `pts` (media timescale, not yet less the presentation start). And the
/// movie-timeline start of the earliest audio track, `None` when there is none or none can be read. The
/// samples of a clip that breaks off end with those the file lacks.
///
/// # Errors
///
/// [`VideoError::Container`] for a damaged box, [`VideoError::SampleTable`] for a run that points
/// outside the file or lists too many samples, [`VideoError::NoVideo`] for no fragment sample.
pub(crate) fn read_samples(
    file: &mut File,
    file_len: u64,
    (moov, trak): (&Moov, &Trak),
    reading: Reading,
) -> Result<(Vec<Sample>, Option<i64>), VideoError> {
    let mut video = Video {
        id: trak.tkhd.track_id,
        defaults: Defaults::of(moov, trak),
        next_dts: 0,
        samples: Vec::new(),
    };
    let sound = audio_tracks(moov).filter_map(|trak| {
        Some(Sound {
            id: trak.tkhd.track_id,
            defaults: Defaults::of(moov, trak),
            next_dts: 0,
            place: Placement::of(trak, moov.mvhd.timescale).ok()?,
            earliest: Earliest::default(),
            samples: 0,
        })
    });
    let mut sounds: Vec<Sound> = sound.collect();
    let bounds = Bounds { file_len, reading };
    let walked = walk(file, bounds, &mut video, &mut sounds);
    if let Err(e) = walked {
        if !reading.clip || video.samples.is_empty() {
            return Err(e);
        }
        // the frame that would have followed: no byte of it is in the file
        video.samples.push(Sample {
            offset: file_len,
            size: 1,
            pts: video.next_dts,
            duration: 0,
            key: false,
        });
    }
    if video.samples.is_empty() {
        return Err(VideoError::NoVideo(
            "the fragmented file holds no sample of the video track".into(),
        ));
    }
    let started = sounds.iter().filter(|sound| sound.samples > 0);
    let start_us = started.map(|sound| sound.place.start_us(&sound.earliest));
    Ok((video.samples, start_us.min()))
}

/// Reads every `moof` of the file, or of a clip those before the first sample it lacks.
fn walk(
    file: &mut File,
    bounds: Bounds,
    video: &mut Video,
    sounds: &mut Vec<Sound>,
) -> Result<(), VideoError> {
    let file_len = bounds.file_len;
    file.seek(SeekFrom::Start(0)).map_err(container)?;
    for _ in 0..MAX_TOP_LEVEL {
        let at = file.stream_position().map_err(container)?;
        let Some(header) = <Option<Header> as ReadFrom>::read_from(file).map_err(container)? else {
            break;
        };
        let size = header
            .size
            .map_or_else(|| file_len.saturating_sub(at), |s| s as u64);
        if header.kind == Moof::KIND {
            if size > bounds.reading.index_bytes {
                return Err(container(format!("a moof of {size} bytes is too large")));
            }
            let mut body = file.take(size);
            let moof = Moof::read_atom(&header, &mut body).map_err(container)?;
            if !fragment(&moof.traf, at, bounds, video, sounds)? {
                break;
            }
        } else {
            file.seek(SeekFrom::Current(
                i64::try_from(size).map_err(|_| container("a box of absurd size"))?,
            ))
            .map_err(container)?;
        }
        if file.stream_position().map_err(container)? >= file_len {
            break;
        }
    }
    Ok(())
}

/// Takes the samples of a `moof` at `moof_at`; false when the file lacks one of the video. An audio track
/// that is damaged no longer counts.
fn fragment(
    trafs: &[Traf],
    moof_at: u64,
    bounds: Bounds,
    video: &mut Video,
    sounds: &mut Vec<Sound>,
) -> Result<bool, VideoError> {
    let mut whole = true;
    for traf in trafs.iter().filter(|t| t.tfhd.track_id == video.id) {
        let samples = &mut video.samples;
        video.next_dts = each_sample(traf, moof_at, (video.defaults, video.next_dts), |sample| {
            whole &= bounds.hold(&sample, samples.len())?;
            samples.push(sample);
            Ok(())
        })?;
    }
    sounds.retain_mut(|sound| {
        let of_it = trafs.iter().filter(|t| t.tfhd.track_id == sound.id);
        for traf in of_it {
            let after = each_sample(traf, moof_at, (sound.defaults, sound.next_dts), |sample| {
                bounds.hold(&sample, sound.samples)?;
                sound.earliest.see(sample.pts, sound.place.media_time);
                sound.samples += 1;
                Ok(())
            });
            let Ok(after) = after else { return false };
            sound.next_dts = after;
        }
        true
    });
    Ok(whole)
}

/// Gives the samples of one `traf` to `take`; the decode time after its last sample. `trex` and
/// `next_dts` are the defaults and the decode time of a fragment that states none.
fn each_sample(
    traf: &Traf,
    moof_at: u64,
    (trex, next_dts): (Defaults, i64),
    mut take: impl FnMut(Sample) -> Result<(), VideoError>,
) -> Result<i64, VideoError> {
    let head = &traf.tfhd;
    let defaults = Defaults {
        duration: head.default_sample_duration.unwrap_or(trex.duration),
        size: head.default_sample_size.unwrap_or(trex.size),
        flags: head.default_sample_flags.unwrap_or(trex.flags),
    };
    let base = head.base_data_offset.unwrap_or(moof_at);
    let mut dts = match &traf.tfdt {
        Some(t) => i64::try_from(t.base_media_decode_time)
            .map_err(|_| VideoError::SampleTable("a decode time out of range".into()))?,
        None => next_dts,
    };
    let mut cursor = base;
    for run in &traf.trun {
        if let Some(offset) = run.data_offset {
            cursor = base
                .checked_add_signed(i64::from(offset))
                .ok_or_else(|| VideoError::SampleTable("a run starts before the file".into()))?;
        }
        for entry in &run.samples {
            let size = entry.size.unwrap_or(defaults.size);
            let duration = entry.duration.unwrap_or(defaults.duration);
            let flags = entry.flags.unwrap_or(defaults.flags);
            take(Sample {
                offset: cursor,
                size,
                pts: dts.saturating_add(entry.cts.unwrap_or(0)),
                duration,
                key: flags & NON_SYNC == 0,
            })?;
            cursor = cursor.saturating_add(u64::from(size));
            dts = dts.saturating_add(i64::from(duration));
        }
    }
    Ok(dts)
}

#[cfg(test)]
mod tests;
