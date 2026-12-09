//! Fragmented MP4 files made by FFmpeg (`tests/fixtures/frag*.mp4`, 64x48, 10 frames a second for
//! 2 s, a key frame every 5 frames, H.264): `frag.mp4` and `frag_bframes.mp4` use
//! `default-base-is-moof` (the second reorders frames), `frag_base.mp4` writes a base data offset
//! in every `tfhd`.

use std::path::{Path, PathBuf};

use gpu_video::demux::{Mp4Demuxer, Packet, PacketSource, VideoCodec};

fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(name)
}

fn all(d: &mut Mp4Demuxer) -> Vec<Packet> {
    std::iter::from_fn(|| d.next_packet().expect("reads")).collect()
}

#[test]
fn each_way_of_writing_a_fragment_gives_every_frame_with_its_time_and_key_flag() {
    for name in ["frag.mp4", "frag_base.mp4", "frag_bframes.mp4"] {
        let mut d = Mp4Demuxer::open(&fixture(name)).unwrap_or_else(|e| panic!("{name}: {e}"));
        let info = d.info().clone();
        assert_eq!(info.codec, VideoCodec::H264, "{name}");
        assert_eq!((info.width, info.height), (64, 48), "{name}");
        assert_eq!(info.samples, 20, "{name}");
        let packets = all(&mut d);
        assert_eq!(packets.len(), 20, "{name}");
        // decode order: a key frame every 5, presentation time of the displayed order
        let keys: Vec<usize> = (0..20).filter(|i| packets[*i].key).collect();
        assert_eq!(keys, [0, 5, 10, 15], "{name}");
        let mut shown: Vec<i64> = packets.iter().map(|p| p.pts_us).collect();
        shown.sort_unstable();
        let want: Vec<i64> = (0..20).map(|i| i * 100_000).collect();
        assert_eq!(shown, want, "{name}");
        // parameter sets ahead of each key frame, as for a plain file
        assert_eq!(packets[0].data[4] & 0x1F, 7, "{name}");
    }
}

#[test]
fn a_seek_in_a_fragmented_file_lands_on_the_key_frame_before_the_time() {
    let mut d = Mp4Demuxer::open(&fixture("frag_base.mp4")).expect("opens");
    assert!((d.seek(0.7) - 0.5).abs() < 1e-6);
    let first = d.next_packet().expect("reads").expect("a packet");
    assert_eq!(first.pts_us, 500_000);
    assert!(first.key && first.discontinuity);
    assert_eq!(all(&mut d).len(), 14);
}

#[test]
fn a_fragmented_file_cut_in_the_middle_of_a_fragment_is_unreadable_not_a_panic() {
    let bytes = std::fs::read(fixture("frag.mp4")).expect("fixture");
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("cut.mp4");
    for keep in [bytes.len() / 2, bytes.len() - 30] {
        std::fs::write(&path, &bytes[..keep]).expect("write");
        if let Ok(mut d) = Mp4Demuxer::open(&path) {
            while let Ok(Some(_)) = d.next_packet() {}
        }
    }
}
