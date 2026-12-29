//! What a container says of a whole clip, on the small real files of `tests/fixtures/`: their headers
//! turned in place, and cut off part way.

mod bounded;

use std::path::{Path, PathBuf};

use gpu_video::VideoError;
use gpu_video::demux::{PacketSource, open, open_clip};
use gpu_video::facts::{ClipFacts, Orientation};

const ONE: i32 = 1 << 16;

fn bytes_of(name: &str) -> Vec<u8> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(name);
    std::fs::read(path).expect("fixture")
}

struct Clip {
    _dir: tempfile::TempDir,
    path: PathBuf,
}

fn clip(bytes: &[u8]) -> Clip {
    let dir = tempfile::tempdir().expect("a folder");
    let path = dir.path().join("clip");
    std::fs::write(&path, bytes).expect("written");
    Clip { _dir: dir, path }
}

fn facts(bytes: &[u8]) -> ClipFacts {
    let clip = clip(bytes);
    let mut source = open_clip(&clip.path).expect("opens");
    source.clip_facts().expect("its facts")
}

/// The file with the matrix of each `kind` header (`tkhd` or `mvhd`, version 0) set.
fn with_matrix(name: &str, kind: &str, [a, b, c, d]: [i32; 4]) -> Vec<u8> {
    // from the box's name: version and flags, then the fields before the matrix
    let at = if kind == "tkhd" { 4 + 40 } else { 4 + 36 };
    let mut bytes = bytes_of(name);
    let places: Vec<usize> = bytes
        .windows(4)
        .enumerate()
        .filter_map(|(i, w)| (w == kind.as_bytes()).then_some(i))
        .collect();
    assert!(!places.is_empty(), "{name} has no such header");
    for place in places {
        assert_eq!(bytes[place + 4], 0, "version 0");
        let matrix = [a, b, 0, c, d, 0, 0, 0, 1 << 30];
        for (i, value) in matrix.into_iter().enumerate() {
            let to = place + at + 4 * i;
            bytes[to..to + 4].copy_from_slice(&value.to_be_bytes());
        }
    }
    bytes
}

fn turned(rotation_deg: i32, mirrored: bool) -> Orientation {
    Orientation {
        rotation_deg,
        mirrored,
    }
}

#[test]
fn an_mp4_tells_how_it_is_turned() {
    // the matrices FFmpeg writes for `-display_rotation` and `-display_hflip`
    let cases = [
        ([ONE, 0, 0, ONE], Some(turned(0, false))),
        ([0, ONE, -ONE, 0], Some(turned(90, false))),
        ([-ONE, 0, 0, -ONE], Some(turned(180, false))),
        ([0, -ONE, ONE, 0], Some(turned(270, false))),
        ([-ONE, 0, 0, ONE], Some(turned(0, true))),
        ([0, ONE, ONE, 0], Some(turned(90, true))),
        ([56_756, 32_768, -32_768, 56_756], None),
    ];
    for name in ["seq_a.mp4", "frag.mp4"] {
        let untouched = facts(&bytes_of(name));
        for (matrix, expected) in cases {
            let found = facts(&with_matrix(name, "tkhd", matrix));
            assert_eq!(found.orientation, expected, "{name} {matrix:?}");
            assert_eq!(found.frames, untouched.frames, "{name} {matrix:?}");
        }
    }
    let movie = facts(&with_matrix("seq_a.mp4", "mvhd", [0, ONE, -ONE, 0]));
    assert_eq!(
        movie.orientation,
        Some(turned(90, false)),
        "the movie's own"
    );
}

/// An EBML element with an 8-byte size.
fn element(id: &[u8], payload: &[u8]) -> Vec<u8> {
    let mut out = id.to_vec();
    out.push(0x01);
    out.extend_from_slice(&(payload.len() as u64).to_be_bytes()[1..]);
    out.extend_from_slice(payload);
    out
}

/// A Matroska file of one VP9 track with `video` beside its size, and a frame every 40 ms that is as
/// long as `frame_ms` says.
fn matroska(video: &[u8], frame_ms: Option<u64>) -> Vec<u8> {
    let mut entry = [
        element(&[0xD7], &[1]),
        element(&[0x73, 0xC5], &[1]),
        element(&[0x83], &[1]),
        element(&[0x86], b"V_VP9"),
        element(
            &[0xE0],
            &[
                &element(&[0xB0], &[64])[..],
                &element(&[0xBA], &[48]),
                video,
            ]
            .concat(),
        ),
    ]
    .concat();
    if let Some(ms) = frame_ms {
        let ns = (ms * 1_000_000).to_be_bytes();
        entry.extend(element(&[0x23, 0xE3, 0x83], &ns));
    }
    let info = [
        element(&[0x2A, 0xD7, 0xB1], &1_000_000_u32.to_be_bytes()),
        element(&[0x4D, 0x80], b"test"),
        element(&[0x57, 0x41], b"test"),
    ]
    .concat();
    let mut cluster = element(&[0xE7], &[0]);
    for n in 0..3_u8 {
        let key = if n == 0 { 0x80 } else { 0 };
        cluster.extend(element(&[0xA3], &[0x81, 0, n * 40, key, n, n, n]));
    }
    let segment = [
        element(&[0x15, 0x49, 0xA9, 0x66], &info),
        element(&[0x16, 0x54, 0xAE, 0x6B], &element(&[0xAE], &entry)),
        element(&[0x1F, 0x43, 0xB6, 0x75], &cluster),
    ]
    .concat();
    let head = [
        element(&[0x42, 0x82], b"matroska"),
        element(&[0x42, 0x87], &[4]),
        element(&[0x42, 0x85], &[2]),
    ]
    .concat();
    [
        element(&[0x1A, 0x45, 0xDF, 0xA3], &head),
        element(&[0x18, 0x53, 0x80, 0x67], &segment),
    ]
    .concat()
}

fn projection(yaw: f64, roll: f32) -> Vec<u8> {
    let pose = [
        element(&[0x76, 0x71], &[0]),
        element(&[0x76, 0x73], &yaw.to_be_bytes()),
        element(&[0x76, 0x75], &roll.to_be_bytes()),
    ]
    .concat();
    element(&[0x76, 0x70], &pose)
}

#[test]
fn a_matroska_file_tells_how_it_is_turned() {
    let cases = [
        (0.0, 0.0, Some(turned(0, false))),
        (0.0, -90.0, Some(turned(90, false))),
        (0.0, 180.0, Some(turned(180, false))),
        (0.0, 90.0, Some(turned(270, false))),
        (180.0, 0.0, Some(turned(0, true))),
        (0.0, 12.5, None),
    ];
    for (yaw, roll, expected) in cases {
        let found = facts(&matroska(&projection(yaw, roll), None));
        assert_eq!(found.orientation, expected, "yaw {yaw} roll {roll}");
    }
    assert_eq!(
        facts(&matroska(&[], None)).orientation,
        Some(turned(0, false))
    );
    for name in ["vp9.webm", "h264.mkv"] {
        assert_eq!(facts(&bytes_of(name)).orientation, Some(turned(0, false)));
    }
}

/// The start of every frame as `ffprobe -show_entries packet=pts_time` lists it, and where the last
/// one ends (`pts_time + duration_time`).
#[test]
fn the_times_are_those_the_packets_carry() {
    let names = ["vfr_bframes.mp4", "bf2_30fps.mp4", "frag.mp4", "vp9.webm"];
    for name in names {
        let clip = clip(&bytes_of(name));
        let mut source = open_clip(&clip.path).expect("opens");
        let facts = source.clip_facts().expect("its facts");
        let mut packets = Vec::new();
        while let Some(packet) = source.next_packet().expect("a packet") {
            packets.push(packet.pts_us);
        }
        packets.retain(|&at| at >= 0);
        assert!(packets.len() > 3, "{name}");
        assert_eq!(facts.frames, packets, "{name}");
        assert_eq!(facts.missing_us, None, "{name}");
        let last = packets.iter().max().copied().expect("a frame");
        assert!(facts.end_us > last, "{name}: {} {last}", facts.end_us);
    }
}

#[test]
fn the_end_is_the_end_of_the_last_frame() {
    assert_eq!(facts(&bytes_of("bf2_30fps.mp4")).end_us, BF2_END_US);
    assert_eq!(facts(&matroska(&[], Some(40))).end_us, 120_000);
    assert_eq!(facts(&matroska(&[], None)).end_us, 80_001);
}

/// `ffprobe -show_entries stream=duration bf2_30fps.mp4`.
const BF2_END_US: i64 = 500_000;

#[test]
fn a_file_cut_off_part_way_names_the_first_frame_it_lacks() {
    // frames 1.6 s apart: the demuxer looks for the start of a file in its first second
    let mut recorded = matroska(&[], Some(1600));
    let scale = recorded.windows(3).position(|w| w == [0x2A, 0xD7, 0xB1]);
    let value = scale.expect("a timestamp scale") + 3 + 8;
    recorded[value..value + 4].copy_from_slice(&40_000_000_u32.to_be_bytes());
    let last_frame = recorded.len() - 3;
    // the first is cut inside its last two frames, which are not in the order they are shown in
    for (name, bytes, held) in [
        ("bf2_30fps.mp4", bytes_of("bf2_30fps.mp4"), 2700),
        ("a recording", recorded, last_frame),
    ] {
        let whole = facts(&bytes);
        let cut = facts(&bytes[..held]);
        let missing = cut.missing_us.expect("a cut");
        assert!(cut.frames.len() > 1, "{name}: {}", cut.frames.len());
        assert!(cut.frames.len() < whole.frames.len(), "{name}");
        assert!(cut.frames.iter().all(|&at| at < missing), "{name}");
        assert!(whole.frames.contains(&missing), "{name}: {missing}");
        let before = whole.frames.iter().filter(|&&at| at < missing).count();
        assert_eq!(cut.frames.len(), before, "{name}: none is left out");
    }
}

/// The place of the content of each box `kind` at the top of the file.
fn boxes(bytes: &[u8], kind: &[u8]) -> Vec<(usize, usize)> {
    let mut found = Vec::new();
    let mut at = 0;
    while let Some(head) = bytes.get(at..at + 8) {
        let size = u32::from_be_bytes([head[0], head[1], head[2], head[3]]) as usize;
        if &head[4..8] == kind {
            found.push((at, at + size));
        }
        at += size;
    }
    found
}

#[test]
fn a_recording_that_breaks_off_gives_the_frames_before_the_break() {
    // 20 frames of 100 ms in fragments of five
    // the times of a head that is lost are not known: with B frames the earliest it could have is taken,
    // which is before the two last frames held
    for (name, of_ten) in [
        ("frag.mp4", 10),
        ("frag_bframes.mp4", 8),
        ("frag_base.mp4", 10),
    ] {
        let bytes = bytes_of(name);
        let whole = facts(&bytes).frames;
        let (heads, data) = (boxes(&bytes, b"moof"), boxes(&bytes, b"mdat"));
        assert!(heads.len() > 2 && data.len() == heads.len(), "{name}");
        let (in_data, in_head) = (data[2].1 - 40, heads[2].0 + 30);
        for (what, held, least) in [("its data", in_data, 11), ("its head", in_head, of_ten)] {
            let clip = clip(&bytes[..held]);
            let strict = open(&clip.path).err().map(|e| e.refusal());
            assert!(
                strict.is_some(),
                "{name}: a video of the product stays whole"
            );
            let mut source = open_clip(&clip.path).expect("opens");
            let cut = source.clip_facts().expect("its facts");
            assert!(
                cut.frames.len() >= least,
                "{name}, {what}: {:?}",
                cut.frames
            );
            let missing = cut.missing_us.expect("a cut");
            assert!(whole.contains(&missing), "{name}, {what}: {missing}");
            let before = whole.iter().filter(|&&at| at < missing).count();
            assert_eq!(cut.frames.len(), before, "{name}, {what}: none is left out");
            for _ in 0..cut.frames.len() {
                assert!(source.next_packet().expect("held").is_some(), "{name}");
            }
        }
    }
}

#[test]
fn a_recording_that_breaks_off_before_its_first_frame_has_none() {
    let bytes = bytes_of("frag.mp4");
    let clip = clip(&bytes[..boxes(&bytes, b"mdat")[0].0 + 9]);
    let facts = open_clip(&clip.path).and_then(|mut source| source.clip_facts());
    assert!(facts.is_err() || facts.is_ok_and(|facts| facts.frames.is_empty()));
}

/// The facts of `bytes` read as a clip, or why it is refused.
fn told_within(what: &str, bytes: Vec<u8>) -> Result<ClipFacts, VideoError> {
    bounded::within(what, move || {
        let clip = clip(&bytes);
        open_clip(&clip.path)?.clip_facts()
    })
}

#[test]
fn a_webm_whose_index_was_cut_off_gives_the_frames_it_holds() {
    // its SeekHead still names the Cues, which come last
    let bytes = bytes_of("vp9.webm");
    let whole = facts(&bytes);
    let cues = bytes
        .windows(4)
        .rposition(|w| w == [0x1C, 0x53, 0xBB, 0x6B]);
    let cues = cues.expect("the file has Cues");
    let cut = told_within("a cut WebM", bytes[..cues - 100].to_vec()).expect("read");
    let missing = cut.missing_us.expect("a cut");
    assert!(cut.frames.len() > 10, "{:?}", cut.frames);
    assert_eq!(cut.frames, whole.frames[..cut.frames.len()]);
    assert!(missing > cut.frames[cut.frames.len() - 1]);
}

#[test]
fn a_webm_cut_in_its_first_second_gives_the_frames_it_holds() {
    let bytes = matroska(&[], Some(40));
    let cut = told_within("a short WebM", bytes[..bytes.len() - 1].to_vec());
    assert_eq!(cut.expect("read").frames, [0, 40_000]);
}

#[test]
fn a_webm_header_of_countless_small_elements_is_refused_in_time() {
    // two bytes each: they cost the reader far more than they cost the file
    let head = [
        element(&[0x42, 0x82], b"matroska"),
        element(&[0x42, 0x87], &[4]),
        element(&[0x42, 0x85], &[2]),
        [0xA3_u8, 0x80].repeat(6_000_000),
    ]
    .concat();
    let whole = matroska(&[], Some(40));
    let segment = whole
        .windows(4)
        .position(|w| w == [0x18, 0x53, 0x80, 0x67])
        .expect("a segment");
    let many = [
        &element(&[0x1A, 0x45, 0xDF, 0xA3], &head),
        &whole[segment..],
    ]
    .concat();
    let refused = told_within("small elements", many).expect_err("refused");
    assert!(refused.to_string().contains("small parts"), "{refused}");
}

#[test]
fn a_webm_of_countless_empty_frames_is_refused_in_time() {
    // blocks of a track nobody asked for, 256 frames of no bytes in each
    let laced = element(&[0xA3], &[0x82, 0, 0, 0x04, 0xFF]).repeat(300_000);
    let laced = [element(&[0xE7], &[0]), laced].concat();
    let whole = matroska(&[], Some(40));
    let empty = [whole, element(&[0x1F, 0x43, 0xB6, 0x75], &laced)].concat();
    let refused = told_within("empty frames", empty).expect_err("refused");
    assert!(refused.to_string().contains("small parts"), "{refused}");
}

#[test]
fn a_source_that_lists_no_frames_says_so() {
    struct Nothing;
    impl PacketSource for Nothing {
        fn info(&self) -> &gpu_video::demux::StreamInfo {
            unreachable!("not asked")
        }
        fn seek(&mut self, _t_s: f64) -> f64 {
            0.0
        }
        fn next_packet(&mut self) -> Result<Option<gpu_video::demux::Packet>, VideoError> {
            Ok(None)
        }
    }
    assert!(matches!(
        Nothing.clip_facts(),
        Err(VideoError::Unsupported(_))
    ));
}
