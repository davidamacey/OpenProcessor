//! The Matroska demuxer over small files made by FFmpeg (`tests/fixtures/`, 64x48, 10 frames a
//! second for 2 s, a key frame every 5 frames): the streams' facts, the bitstream forms of each
//! codec, seeks, and the files it refuses.
//!
//! The fixtures: `vp9.webm` (libvpx-vp9), `h264.mkv` (libx264), `hevc.mkv` (libx265), `vp8.webm`
//! (libvpx, a codec NVDEC lacks).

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
