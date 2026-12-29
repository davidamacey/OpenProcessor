//! The Matroska demuxer over small files made by FFmpeg (`tests/fixtures/`, 64x48, 10 frames a
//! second for 2 s, a key frame every 5 frames): the streams' facts, the bitstream forms of each
//! codec, seeks, and the files it refuses.
//!
//! The fixtures: `vp9.webm` (libvpx-vp9), `h264.mkv` (libx264), `hevc.mkv` (libx265), `vp8.webm`
//! (libvpx, a codec NVDEC lacks).

mod bounded;

use std::path::{Path, PathBuf};

use gpu_video::demux::{Packet, PacketSource, VideoCodec};
use gpu_video::matroska::MatroskaDemuxer;
use gpu_video::{Refusal, VideoError};

fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(name)
}

fn open(name: &str) -> MatroskaDemuxer {
    MatroskaDemuxer::open(&fixture(name)).expect("opens")
}

fn all(d: &mut MatroskaDemuxer) -> Vec<Packet> {
    std::iter::from_fn(|| d.next_packet().expect("reads")).collect()
}

#[test]
fn a_webm_file_gives_its_facts_and_every_frame_in_order() {
    let mut d = open("vp9.webm");
    let info = d.info().clone();
    assert_eq!(info.codec, VideoCodec::Vp9);
    assert_eq!((info.width, info.height), (64, 48));
    assert!((info.duration_s - 2.0).abs() < 0.2, "{}", info.duration_s);
    let packets = all(&mut d);
    assert_eq!(packets.len(), 20);
    for (i, p) in packets.iter().enumerate() {
        assert_eq!(p.pts_us, i as i64 * 100_000, "frame {i}");
        assert_eq!(p.key, i % 5 == 0, "frame {i}");
        assert!(!p.discontinuity);
        assert!(!p.data.is_empty());
    }
}

#[test]
fn h264_frames_become_annex_b_with_the_parameter_sets_ahead_of_each_key_frame() {
    let mut d = open("h264.mkv");
    assert_eq!(d.info().codec, VideoCodec::H264);
    let packets = all(&mut d);
    assert_eq!(packets.len(), 20);
    let start = [0, 0, 0, 1];
    for p in &packets {
        assert!(
            p.data.starts_with(&start),
            "every packet starts with a start code"
        );
    }
    // a key frame carries SPS (type 7) then PPS (type 8) then the slice
    assert_eq!(packets[0].data[4] & 0x1F, 7);
    let pps = packets[0]
        .data
        .windows(5)
        .position(|w| w[..4] == start && w[4] & 0x1F == 8);
    assert!(pps.is_some(), "a PPS follows the SPS");
    // a delta frame does not
    assert_ne!(packets[1].data[4] & 0x1F, 7);
}

#[test]
fn hevc_frames_get_vps_sps_and_pps_ahead_of_each_key_frame() {
    let mut d = open("hevc.mkv");
    assert_eq!(d.info().codec, VideoCodec::Hevc);
    let packets = all(&mut d);
    assert_eq!(packets.len(), 20);
    let types: Vec<u8> = {
        let data = &packets[0].data;
        let mut out = Vec::new();
        let mut at = 0;
        while let Some(i) = data[at..].windows(4).position(|w| w == [0, 0, 0, 1]) {
            let h = at + i + 4;
            out.push((data[h] >> 1) & 0x3F);
            at = h;
        }
        out
    };
    assert_eq!(&types[..3], [32, 33, 34], "VPS, SPS, PPS");
}

#[test]
fn a_seek_lands_on_the_key_frame_at_or_before_the_time() {
    let mut d = open("vp9.webm");
    // 0.7 s: the key frame at 0.5 s
    assert!((d.seek(0.7) - 0.5).abs() < 1e-6);
    let first = d.next_packet().expect("reads").expect("a packet");
    assert_eq!(first.pts_us, 500_000);
    assert!(first.key);
    assert!(
        first.discontinuity,
        "the parser forgets what came before a seek"
    );
    let rest = all(&mut d);
    assert_eq!(rest.len(), 14, "frames 6 to 19 follow");
    assert!(!rest[0].discontinuity);
    // past the end: the last key frame
    assert!((d.seek(99.0) - 1.5).abs() < 1e-6);
    assert_eq!(all(&mut d).len(), 5);
    // the start: everything again, with no discontinuity
    assert_eq!(d.seek(0.0), 0.0);
    let again = all(&mut d);
    assert_eq!(again.len(), 20);
    assert!(!again[0].discontinuity);
}

#[test]
fn a_seek_on_an_exact_key_frame_stays_on_it() {
    let mut d = open("h264.mkv");
    assert!((d.seek(1.0) - 1.0).abs() < 1e-6);
    assert_eq!(
        d.next_packet().expect("reads").expect("a packet").pts_us,
        1_000_000
    );
}

#[test]
fn vp8_is_a_codec_the_card_lacks_and_the_prepared_copy_cures() {
    let err = MatroskaDemuxer::open(&fixture("vp8.webm"))
        .map(|_| ())
        .expect_err("vp8");
    assert_eq!(err.refusal(), Some(Refusal::Codec), "{err}");
}

#[test]
fn a_file_that_is_not_matroska_is_unreadable() {
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("x.webm");
    std::fs::write(&path, b"this is not a video at all").expect("write");
    let err = MatroskaDemuxer::open(&path)
        .map(|_| ())
        .expect_err("not ebml");
    assert!(matches!(err, VideoError::Container(_)), "{err}");
    let err = MatroskaDemuxer::open(&dir.path().join("absent.webm"))
        .map(|_| ())
        .expect_err("absent");
    assert!(matches!(err, VideoError::Io { .. }), "{err}");
}

#[test]
fn a_truncated_file_is_unreadable_or_ends_early_never_a_panic() {
    let bytes = std::fs::read(fixture("vp9.webm")).expect("fixture");
    let dir = tempfile::tempdir().expect("tempdir");
    for keep in [10, 100, bytes.len() / 2, bytes.len() - 20] {
        let path = dir.path().join("cut.webm");
        std::fs::write(&path, &bytes[..keep]).expect("write");
        if let Ok(mut d) = MatroskaDemuxer::open(&path) {
            let mut n = 0;
            while let Ok(Some(_)) = d.next_packet() {
                n += 1;
            }
            assert!(n < 20, "{keep} bytes gave {n} frames");
        }
    }
}

// -- files built in the test: EBML written by hand (the clock, content encodings and Cues) ------

/// EBML element writing: an ID, an 8-byte size, the payload (<https://www.rfc-editor.org/rfc/rfc8794>).
mod ebml {
    pub fn el(id: &[u8], payload: &[u8]) -> Vec<u8> {
        let mut out = id.to_vec();
        out.push(0x01);
        out.extend_from_slice(&(payload.len() as u64).to_be_bytes()[1..]);
        out.extend_from_slice(payload);
        out
    }

    pub fn uint(id: &[u8], value: u64) -> Vec<u8> {
        let bytes = value.to_be_bytes();
        let skip = bytes.iter().take_while(|b| **b == 0).count().min(7);
        el(id, &bytes[skip..])
    }
}

use ebml::{el, uint};

/// One frame of a built file: the track, its time in milliseconds, whether it is a key frame.
#[derive(Clone)]
struct Fr {
    track: u8,
    ms: u64,
    key: bool,
    data: Vec<u8>,
}

fn video_entry(extra: &[u8]) -> Vec<u8> {
    let mut e = uint(&[0xD7], 1);
    e.extend(uint(&[0x73, 0xC5], 1));
    e.extend(uint(&[0x83], 1));
    e.extend(el(&[0x86], b"V_VP9"));
    e.extend(el(
        &[0xE0],
        &[uint(&[0xB0], 64), uint(&[0xBA], 48)].concat(),
    ));
    e.extend_from_slice(extra);
    el(&[0xAE], &e)
}

fn audio_entry() -> Vec<u8> {
    let mut e = uint(&[0xD7], 2);
    e.extend(uint(&[0x73, 0xC5], 2));
    e.extend(uint(&[0x83], 2));
    e.extend(el(&[0x86], b"A_OPUS"));
    el(&[0xAE], &e)
}

/// A file of `clusters` (each a list of frames, its timestamp the first frame's), with `cues` for the
/// key frames of track 1 when asked, and `garbage_in` the index of a cluster that ends in a block
/// that cannot be read.
fn mkv(tracks: &[u8], clusters: &[Vec<Fr>], cues: bool, garbage_in: Option<usize>) -> Vec<u8> {
    let header = el(
        &[0x1A, 0x45, 0xDF, 0xA3],
        &[
            el(&[0x42, 0x82], b"matroska"),
            uint(&[0x42, 0x87], 4),
            uint(&[0x42, 0x85], 2),
        ]
        .concat(),
    );
    let info = el(
        &[0x15, 0x49, 0xA9, 0x66],
        &[
            uint(&[0x2A, 0xD7, 0xB1], 1_000_000),
            el(&[0x4D, 0x80], b"test"),
            el(&[0x57, 0x41], b"test"),
        ]
        .concat(),
    );
    let tracks = el(&[0x16, 0x54, 0xAE, 0x6B], tracks);
    let mut body = [info, tracks].concat();
    let mut cue_points = Vec::new();
    for (n, frames) in clusters.iter().enumerate() {
        let base = frames.iter().map(|f| f.ms).min().expect("a frame");
        let mut c = uint(&[0xE7], base);
        for f in frames {
            let mut block = vec![0x80 | f.track];
            block.extend((i16::try_from(f.ms - base).expect("fits")).to_be_bytes());
            block.push(if f.key { 0x80 } else { 0 });
            block.extend_from_slice(&f.data);
            c.extend(el(&[0xA3], &block));
            if cues && f.track == 1 && f.key {
                let positions = [uint(&[0xF7], 1), uint(&[0xF1], body.len() as u64)].concat();
                cue_points.extend(el(
                    &[0xBB],
                    &[uint(&[0xB3], f.ms), el(&[0xB7], &positions)].concat(),
                ));
            }
        }
        if garbage_in == Some(n) {
            // a block that claims a gigabyte the file does not have: a scan that reads it fails
            c.extend([
                0xA3, 0x01, 0, 0, 0, 0x3B, 0x9A, 0xCA, 0x00, 0x81, 0, 0, 0x80,
            ]);
        }
        body.extend(el(&[0x1F, 0x43, 0xB6, 0x75], &c));
    }
    if cues {
        body.extend(el(&[0x1C, 0x53, 0xBB, 0x6B], &cue_points));
    }
    [header, el(&[0x18, 0x53, 0x80, 0x67], &body)].concat()
}

fn built(dir: &tempfile::TempDir, bytes: &[u8]) -> MatroskaDemuxer {
    let path = dir.path().join("built.mkv");
    std::fs::write(&path, bytes).expect("writes");
    MatroskaDemuxer::open(&path).expect("opens")
}

fn frame(track: u8, ms: u64, key: bool, tag: u8) -> Fr {
    Fr {
        track,
        ms,
        key,
        data: vec![tag, tag, tag],
    }
}

#[test]
fn a_video_only_file_starts_at_its_first_frame_and_says_where_that_is() {
    let dir = tempfile::TempDir::new().expect("dir");
    let file = mkv(
        &video_entry(&[]),
        &[vec![frame(1, 500, true, 1), frame(1, 540, false, 2)]],
        false,
        None,
    );
    let mut d = built(&dir, &file);
    assert!(
        (d.info().start_s - 0.5).abs() < 1e-9,
        "{}",
        d.info().start_s
    );
    let pts: Vec<i64> = all(&mut d).iter().map(|p| p.pts_us).collect();
    assert_eq!(pts, [0, 40_000]);
}

#[test]
fn audio_that_starts_before_the_video_moves_the_start_and_the_videos_times() {
    // the first cluster: audio at 0 ms, video from 20 ms (AAC and Opus priming); libavformat's
    // start_time is the earliest start of the audio and video streams
    let dir = tempfile::TempDir::new().expect("dir");
    let file = mkv(
        &[video_entry(&[]), audio_entry()].concat(),
        &[vec![
            frame(2, 0, true, 9),
            frame(1, 20, true, 1),
            frame(1, 60, false, 2),
        ]],
        false,
        None,
    );
    let mut d = built(&dir, &file);
    assert!(d.info().start_s.abs() < 1e-9);
    let pts: Vec<i64> = all(&mut d).iter().map(|p| p.pts_us).collect();
    assert_eq!(pts, [20_000, 60_000]);
}

#[test]
fn a_frame_after_the_first_that_shows_earlier_sets_the_start() {
    // decode order I P B with the B frame leading the I frame (an open GOP): a block's timestamp
    // is a presentation time, so the earliest one in the first cluster is the start
    let dir = tempfile::TempDir::new().expect("dir");
    let file = mkv(
        &video_entry(&[]),
        &[vec![
            frame(1, 80, true, 1),
            frame(1, 40, false, 2),
            frame(1, 120, false, 3),
        ]],
        false,
        None,
    );
    let mut d = built(&dir, &file);
    assert!((d.info().start_s - 0.04).abs() < 1e-9);
    let pts: Vec<i64> = all(&mut d).iter().map(|p| p.pts_us).collect();
    assert_eq!(pts, [40_000, 0, 80_000]);
}

/// `ContentEncodings` with one compression of `algo` (3 is header stripping) whose settings are `settings`.
fn encodings(algo: u64, settings: &[u8]) -> Vec<u8> {
    let compression = [uint(&[0x42, 0x54], algo), el(&[0x42, 0x55], settings)].concat();
    let encoding = [
        uint(&[0x50, 0x31], 0),
        uint(&[0x50, 0x32], 1),
        uint(&[0x50, 0x33], 0),
        el(&[0x50, 0x34], &compression),
    ]
    .concat();
    el(&[0x6D, 0x80], &el(&[0x62, 0x40], &encoding))
}

#[test]
fn header_stripping_gives_every_frame_its_removed_bytes_back() {
    let dir = tempfile::TempDir::new().expect("dir");
    let file = mkv(
        &video_entry(&encodings(3, &[0xAA, 0xBB])),
        &[vec![frame(1, 0, true, 1), frame(1, 40, false, 2)]],
        false,
        None,
    );
    let mut d = built(&dir, &file);
    let packets = all(&mut d);
    assert_eq!(packets[0].data, [0xAA, 0xBB, 1, 1, 1]);
    assert_eq!(packets[1].data, [0xAA, 0xBB, 2, 2, 2]);
}

#[test]
fn any_other_content_encoding_is_refused_by_name() {
    for (algo, name) in [(0, "zlib"), (1, "bzlib"), (2, "lzo1x")] {
        let dir = tempfile::TempDir::new().expect("dir");
        let file = mkv(
            &video_entry(&encodings(algo, &[])),
            &[vec![frame(1, 0, true, 1)]],
            false,
            None,
        );
        let path = dir.path().join("enc.mkv");
        std::fs::write(&path, &file).expect("writes");
        let err = MatroskaDemuxer::open(&path)
            .err()
            .expect("the encoding is refused");
        assert!(matches!(err, VideoError::Unsupported(_)), "{err}");
        assert!(err.to_string().contains(name), "{err}");
    }
}
#[test]
fn a_seek_uses_the_cues_and_does_not_read_the_clusters_before_the_key_frame() {
    // ten clusters of ten frames, a key frame at the head of each; cluster 2 ends in a block that
    // cannot be read, so a scan from the start of the file cannot get past it
    let clusters: Vec<Vec<Fr>> = (0..10)
        .map(|c| {
            (0..10)
                .map(|i| frame(1, (c * 10 + i) * 100, i == 0, i as u8))
                .collect()
        })
        .collect();
    let dir = tempfile::TempDir::new().expect("dir");
    let file = mkv(&video_entry(&[]), &clusters, true, Some(2));
    let mut d = built(&dir, &file);
    let landed = d.seek(9.4);
    assert!((landed - 9.0).abs() < 1e-9, "{landed}");
    let first = d.next_packet().expect("reads").expect("a packet");
    assert_eq!(first.pts_us, 9_000_000);
    assert!(first.key && first.discontinuity);
}

// -- files made to keep a reader busy, or to end it ---------------------------------------------

/// A readable file whose segment starts with the elements `head`.
fn headed(head: &[u8]) -> Vec<u8> {
    let frames = [vec![frame(1, 0, true, 1), frame(1, 40, false, 2)]];
    let whole = mkv(&video_entry(&[]), &frames, false, None);
    let segment = whole.windows(4).position(|w| w == [0x18, 0x53, 0x80, 0x67]);
    let (before, body) = (
        segment.expect("a segment"),
        segment.expect("a segment") + 12,
    );
    let inside = [head, &whole[body..]].concat();
    [&whole[..before], &el(&[0x18, 0x53, 0x80, 0x67], &inside)].concat()
}

/// An entry of a `SeekHead` that names another at `position` of the segment.
fn seek_to_a_head(position: u64) -> Vec<u8> {
    let id = el(&[0x53, 0xAB], &[0x11, 0x4D, 0x9B, 0x74]);
    el(&[0x4D, 0xBB], &[id, uint(&[0x53, 0xAC], position)].concat())
}

const SEEK_HEAD: [u8; 4] = [0x11, 0x4D, 0x9B, 0x74];

/// The presentation times of every frame of `bytes`, or why it is refused.
fn read_within(what: &str, bytes: Vec<u8>) -> Result<Vec<i64>, VideoError> {
    bounded::within(what, move || {
        let dir = tempfile::tempdir().expect("a folder");
        let path = dir.path().join("made.mkv");
        std::fs::write(&path, bytes).expect("written");
        let mut d = MatroskaDemuxer::open(&path)?;
        let read = all(&mut d).iter().map(|p| p.pts_us).collect();
        Ok(read)
    })
}

#[test]
fn a_seek_head_that_names_itself_is_unreadable_and_not_followed_for_ever() {
    let file = headed(&el(&SEEK_HEAD, &seek_to_a_head(0)));
    let refused = read_within("a SeekHead of itself", file).expect_err("refused");
    assert!(matches!(refused, VideoError::Container(_)), "{refused}");
}

#[test]
fn a_seek_head_that_names_two_others_is_unreadable_and_no_panic() {
    let entries = [seek_to_a_head(0), seek_to_a_head(0)].concat();
    let file = headed(&el(&SEEK_HEAD, &entries));
    let refused = read_within("a SeekHead of two", file).expect_err("refused");
    assert!(matches!(refused, VideoError::Container(_)), "{refused}");
}

#[test]
fn a_segment_that_starts_with_its_checksum_is_read() {
    let file = headed(&el(&[0xBF], &[1, 2, 3, 4]));
    let read = read_within("a leading CRC-32", file);
    assert_eq!(read.expect("the format allows it"), [0, 40_000]);
}

#[test]
fn a_seek_over_a_cluster_of_no_size_ends() {
    let clusters: Vec<Vec<Fr>> = (0..3)
        .map(|c| {
            vec![
                frame(1, c * 1000, true, 1),
                frame(1, c * 1000 + 40, false, 2),
            ]
        })
        .collect();
    let mut file = mkv(&video_entry(&[]), &clusters, false, None);
    let cluster = file.windows(4).position(|w| w == [0x1F, 0x43, 0xB6, 0x75]);
    let size = cluster.expect("a cluster") + 4;
    file[size + 1..size + 8].fill(0);
    let read = bounded::within("a seek over an empty cluster", move || {
        let dir = tempfile::tempdir().expect("a folder");
        let mut d = built(&dir, &file);
        d.seek(1.5);
        all(&mut d).len()
    });
    assert!(read > 0, "a seek that fails goes on from the start");
}
