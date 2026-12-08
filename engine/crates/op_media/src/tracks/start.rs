//! Where the presentation of an ISO base media or QuickTime file starts on the file's own movie timeline, from the
//! edit lists of its audio and video tracks.
//!
//! An `elst` box (ISO/IEC 14496-12 section 8.6.6, "Edit List Box"; Apple's QuickTime File Format specification,
//! "Edit list atoms") maps a track's media onto the movie timeline. An entry whose `media_time` is -1 is an empty
//! edit: the track shows nothing for `segment_duration` movie-timescale units (`mvhd` `timescale`). A track whose
//! list opens with empty edits therefore starts that late on the movie timeline, and a movie whose audio and video
//! tracks all start late (a video-only MP4 that opens with an empty edit) starts at the earliest of those starts.
//!
//! That earliest start is what FFmpeg calls the file's `start_time` (libavformat `update_stream_timings`: the
//! earliest start of the audio and video streams, <https://ffmpeg.org/doxygen/trunk/structAVFormatContext.html>),
//! and every time the product stores counts from it. A browser that plays the container's own timeline (`WebKit`, on
//! the media timeline of the HTML Standard section 4.8.11.8, whose `duration` is the movie's) reaches the same
//! picture at `start_time` seconds later than a time counted from FFmpeg's start; the player decides that by the
//! element's duration (`frontend/src/lib/library/timelineShift.ts`), this reader gives the number.
//!
//! The boxes are read with `mp4-atom` 0.17.1 as `entry.rs` reads them. A file whose tracks cannot all be
//! read gives nothing: a track passed over might be the one that starts first.

use std::path::Path;

use mp4_atom::{AsyncReadAtom, AsyncReadFrom, Header, Mvhd, Trak};
use tokio::io::AsyncSeekExt;

use super::moov::{BoxError, MAX_CHILDREN, MAX_TRAK_BYTES, SOUND, TRAK, VIDEO, moov_of, skip_body};

const MVHD: mp4_atom::FourCC = mp4_atom::FourCC::new(b"mvhd");

/// The movie-timescale units a track's edit list leaves empty before its first media: the sum of the leading empty
/// edits, 0 for a track with no list.
fn leading_empty_units(trak: &Trak) -> u64 {
    trak.edts
        .as_ref()
        .and_then(|edts| edts.elst.as_ref())
        .map_or(0, |elst| {
            elst.entries
                .iter()
                .take_while(|entry| entry.media_time.is_none())
                .fold(0u64, |sum, entry| {
                    sum.saturating_add(entry.segment_duration)
                })
        })
}

/// The seconds from the start of the movie timeline to the earliest start of an audio or video track of the file
/// at `path`; `None` when the file has no `moov`, no audio or video track, no movie timescale, or a track this did
/// not read.
///
/// # Errors
///
/// [`BoxError`] for a file that cannot be read or a box that ends the file short.
pub async fn read_start_offset_s(path: &Path) -> Result<Option<f64>, BoxError> {
    let Some((mut file, moov)) = moov_of(path).await? else {
        return Ok(None);
    };
    let begin = file.stream_position().await?;
    let end = moov
        .size
        .map_or(u64::MAX, |size| begin.saturating_add(size as u64));
    let mut timescale = None;
    let mut earliest: Option<u64> = None;
    for _ in 0..MAX_CHILDREN {
        if file.stream_position().await? >= end {
            break;
        }
        let Some(header) = <Option<Header> as AsyncReadFrom>::read_from(&mut file).await? else {
            break;
        };
        let Some(size) = header.size else {
            break;
        };
        if header.kind == MVHD {
            timescale = Some(Mvhd::read_atom(&header, &mut file).await?.timescale);
            continue;
        }
        if header.kind != TRAK {
            skip_body(&mut file, &header).await?;
            continue;
        }
        if size > MAX_TRAK_BYTES {
            return Ok(None);
        }
        // the whole body is read before it is decoded, so a track the crate refuses leaves the reader at the next box
        let Ok(trak) = Trak::read_atom(&header, &mut file).await else {
            return Ok(None);
        };
        let handler = trak.mdia.hdlr.handler;
        if handler == VIDEO || handler == SOUND {
            let lead = leading_empty_units(&trak);
            earliest = Some(earliest.map_or(lead, |e| e.min(lead)));
        }
    }
    Ok(match (earliest, timescale) {
        (Some(units), Some(scale)) if scale > 0 => Some(units as f64 / f64::from(scale)),
        _ => None,
    })
}

#[cfg(test)]
mod tests {
    use mp4_atom::{Edts, Elst, ElstEntry, Encode, FourCC, Hdlr, Mdia, Moov, Mvhd};

    use super::*;

    fn edit(media_time: Option<u64>, segment_duration: u64) -> ElstEntry {
        ElstEntry {
            segment_duration,
            media_time,
            ..ElstEntry::default()
        }
    }

    fn track(handler: [u8; 4], edits: Option<Vec<ElstEntry>>) -> Trak {
        Trak {
            edts: edits.map(|entries| Edts {
                elst: Some(Elst { entries }),
            }),
            mdia: Mdia {
                hdlr: Hdlr {
                    handler: FourCC::new(&handler),
                    name: String::new(),
                },
                ..Mdia::default()
            },
            ..Trak::default()
        }
    }

    fn movie(timescale: u32, tracks: Vec<Trak>) -> (tempfile::TempDir, std::path::PathBuf) {
        let mut bytes = Vec::new();
        mp4_atom::Mdat {
            data: vec![7u8; 100],
        }
        .encode(&mut bytes)
        .unwrap();
        Moov {
            mvhd: Mvhd {
                timescale,
                ..Mvhd::default()
            },
            trak: tracks,
            ..Moov::default()
        }
        .encode(&mut bytes)
        .unwrap();
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("movie.mp4");
        std::fs::write(&path, bytes).unwrap();
        (dir, path)
    }

    #[tokio::test]
    async fn a_video_only_movie_opening_with_an_empty_edit_starts_at_its_length() {
        let (_dir, path) = movie(
            1000,
            vec![track(
                *b"vide",
                Some(vec![edit(None, 500), edit(Some(0), 500)]),
            )],
        );
        assert_eq!(read_start_offset_s(&path).await.unwrap(), Some(0.5));
    }

    #[tokio::test]
    async fn the_sound_that_starts_at_zero_keeps_the_start_at_zero() {
        let (_dir, path) = movie(
            1000,
            vec![
                track(*b"vide", Some(vec![edit(None, 2400), edit(Some(0), 1000)])),
                track(*b"soun", None),
            ],
        );
        assert_eq!(read_start_offset_s(&path).await.unwrap(), Some(0.0));
    }

    #[tokio::test]
    async fn several_empty_edits_add_up_and_a_data_track_does_not_count() {
        let (_dir, path) = movie(
            600,
            vec![
                track(
                    *b"vide",
                    Some(vec![edit(None, 150), edit(None, 150), edit(Some(0), 600)]),
                ),
                track(*b"soun", Some(vec![edit(None, 450), edit(Some(0), 600)])),
                track(*b"meta", None),
            ],
        );
        assert_eq!(read_start_offset_s(&path).await.unwrap(), Some(0.5));
    }

    #[tokio::test]
    async fn an_edit_that_trims_the_media_is_not_a_late_start() {
        let (_dir, path) = movie(
            1000,
            vec![track(*b"vide", Some(vec![edit(Some(2002), 1000)]))],
        );
        assert_eq!(read_start_offset_s(&path).await.unwrap(), Some(0.0));
    }

    #[tokio::test]
    async fn a_file_with_no_audio_or_video_track_or_no_timescale_gives_nothing() {
        let (_dir, data) = movie(1000, vec![track(*b"meta", None)]);
        assert_eq!(read_start_offset_s(&data).await.unwrap(), None);
        let (_dir, unscaled) = movie(0, vec![track(*b"vide", None)]);
        assert_eq!(read_start_offset_s(&unscaled).await.unwrap(), None);
    }

    /// Real files written by ffmpeg, the video engine's fixtures: the picture alone after an empty edit of 0.5 s
    /// (ffprobe: format `start_time` 0.5) and the same picture with sound from 0 (`start_time` 0).
    #[tokio::test]
    async fn real_files_agree_with_ffmpegs_start_time() {
        let engine =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../../video_engine/tests/fixtures/video");
        let tracks = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/tracks");
        let start =
            |path: std::path::PathBuf| async move { read_start_offset_s(&path).await.unwrap() };
        assert_eq!(start(engine.join("lead_video_only.mp4")).await, Some(0.5));
        assert_eq!(start(engine.join("lead_video_audio.mp4")).await, Some(0.0));
        assert_eq!(start(tracks.join("avc_portrait.mov")).await, Some(0.0));
    }
}
