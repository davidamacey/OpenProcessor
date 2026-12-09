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

use mp4_atom::{Atom, Header, Moof, ReadAtom, ReadFrom, Trex};

use crate::demux::{MAX_MOOV_BYTES, MAX_SAMPLES, Sample};
use crate::error::VideoError;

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

/// What `moof` boxes make of one track: every sample, with its decode time plus composition
/// offset as `pts` (media timescale, not yet less the presentation start).
///
/// # Errors
///
/// [`VideoError::Container`] for a damaged box, [`VideoError::SampleTable`] for a run that points
/// outside the file or lists too many samples, [`VideoError::NoVideo`] for no fragment sample.
pub fn read_samples(
    file: &mut File,
    file_len: u64,
    track_id: u32,
    trex: Option<&Trex>,
) -> Result<Vec<Sample>, VideoError> {
    let base = trex.map(|t| Defaults {
        duration: t.default_sample_duration,
        size: t.default_sample_size,
        flags: t.default_sample_flags,
    });
    let base = base.unwrap_or_default();
    file.seek(SeekFrom::Start(0)).map_err(container)?;
    let mut samples = Vec::new();
    let mut next_dts = 0_i64;
    for _ in 0..MAX_TOP_LEVEL {
        let at = file.stream_position().map_err(container)?;
        let Some(header) = <Option<Header> as ReadFrom>::read_from(file).map_err(container)? else {
            break;
        };
        let size = header
            .size
            .map_or_else(|| file_len.saturating_sub(at), |s| s as u64);
        if header.kind == Moof::KIND {
            if size > MAX_MOOV_BYTES {
                return Err(container(format!("a moof of {size} bytes is too large")));
            }
            let mut body = file.take(size);
            let moof = Moof::read_atom(&header, &mut body).map_err(container)?;
            for traf in moof.traf.iter().filter(|t| t.tfhd.track_id == track_id) {
                next_dts = add_fragment(&mut samples, traf, at, base, next_dts, file_len)?;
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
    if samples.is_empty() {
        return Err(VideoError::NoVideo(
            "the fragmented file holds no sample of the video track".into(),
        ));
    }
    Ok(samples)
}

/// The samples of one `traf`; the decode time after its last sample.
fn add_fragment(
    out: &mut Vec<Sample>,
    traf: &mp4_atom::Traf,
    moof_at: u64,
    trex: Defaults,
    next_dts: i64,
    file_len: u64,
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
            if cursor.saturating_add(u64::from(size)) > file_len {
                return Err(VideoError::SampleTable(format!(
                    "a sample at {cursor} of {size} bytes lies past the end of the {file_len}-byte file"
                )));
            }
            if out.len() >= MAX_SAMPLES {
                return Err(VideoError::SampleTable(format!(
                    "more than the {MAX_SAMPLES} samples read"
                )));
            }
            out.push(Sample {
                offset: cursor,
                size,
                pts: dts + entry.cts.unwrap_or(0),
                key: flags & NON_SYNC == 0,
            });
            cursor += u64::from(size);
            dts += i64::from(duration);
        }
    }
    Ok(dts)
}

#[cfg(test)]
mod tests;
