//! The demuxer over MP4 files built in the test with `mp4-atom`'s encoder: sample tables, seeks,
//! the bitstream forms, and the files it refuses.

use std::path::PathBuf;

use gpu_video::demux::{Mp4Demuxer, PacketSource, VideoCodec};
use gpu_video::{Refusal, VideoError};
use mp4_atom::{
    Av01, Av1c, Avc1, Avcc, Co64, Codec, Ctts, CttsEntry, Dinf, Edts, Elst, ElstEntry, Encode,
    FourCC, Ftyp, Hdlr, Mdhd, Mdia, Minf, Moov, Mvex, Mvhd, Stbl, Stco, Stsc, StscEntry, Stsd,
    Stss, Stsz, StszSamples, Stts, SttsEntry, Tkhd, Trak, Visual, Vmhd,
};
use tempfile::TempDir;

/// One sample of a built file.
#[derive(Clone, Copy)]
struct S {
    delta: u32,
    cts_offset: i64,
    key: bool,
}

struct Build {
    /// Replaces `stsz` with the identical-size form claiming this many samples.
    stsz_count: Option<u32>,
    codec: VideoCodec,
    timescale: u32,
    samples: Vec<S>,
    /// Samples per chunk (the last run repeats).
    per_chunk: u32,
    edit_media_time: Option<u64>,
    handler: &'static [u8; 4],
    fragmented: bool,
    wide_offsets: bool,
}

impl Build {
    fn new(samples: Vec<S>) -> Self {
        Self {
            stsz_count: None,
            codec: VideoCodec::H264,
            timescale: 1000,
            samples,
            per_chunk: 2,
            edit_media_time: None,
            handler: b"vide",
            fragmented: false,
            wide_offsets: false,
        }
    }
}

const SPS: [u8; 4] = [0x67, 0x64, 0x00, 0x1f];
const PPS: [u8; 2] = [0x68, 0xee];

/// A sample's bytes: one length-prefixed NAL unit whose second byte is the sample's index.
fn payload(index: usize, key: bool) -> Vec<u8> {
    let nal = [if key { 0x65 } else { 0x41 }, index as u8, 0xAB];
    let mut out = vec![0, 0, 0, nal.len() as u8];
    out.extend_from_slice(&nal);
    out
}

fn sample_entry(codec: VideoCodec) -> Codec {
    let visual = Visual {
        width: 64,
        height: 48,
        ..Visual::default()
    };
    match codec {
        VideoCodec::H264 => Codec::Avc1(Avc1 {
            visual,
            avcc: Avcc::new(&SPS, &PPS).expect("the fixture is valid"),
            ..Avc1::default()
        }),
        VideoCodec::Av1 => Codec::Av01(Av01 {
            visual,
            av1c: Av1c {
                config_obus: vec![0x0A, 0x01, 0x77],
                ..Av1c::default()
            },
            ..Av01::default()
        }),
        _ => unreachable!("not built in these tests"),
    }
}

fn runs<T: PartialEq + Copy>(values: impl Iterator<Item = T>) -> Vec<(u32, T)> {
    let mut out: Vec<(u32, T)> = Vec::new();
    for v in values {
        match out.last_mut() {
            Some((n, last)) if *last == v => *n += 1,
            _ => out.push((1, v)),
        }
    }
    out
}

fn moov(b: &Build, chunk_offsets: Vec<u64>, sizes: Vec<u32>) -> Moov {
    let n = b.samples.len() as u32;
    let stbl = Stbl {
        stsd: Stsd {
            codecs: vec![sample_entry(b.codec)],
        },
        stts: Stts {
            entries: runs(b.samples.iter().map(|s| s.delta))
                .into_iter()
                .map(|(sample_count, sample_delta)| SttsEntry {
                    sample_count,
                    sample_delta,
                })
                .collect(),
        },
        ctts: b.samples.iter().any(|s| s.cts_offset != 0).then(|| Ctts {
            entries: runs(b.samples.iter().map(|s| s.cts_offset))
                .into_iter()
                .map(|(sample_count, sample_offset)| CttsEntry {
                    sample_count,
                    sample_offset,
                })
                .collect(),
        }),
        stss: b.samples.iter().any(|s| !s.key).then(|| Stss {
            entries: b
                .samples
                .iter()
                .enumerate()
                .filter(|(_, s)| s.key)
                .map(|(i, _)| i as u32 + 1)
                .collect(),
        }),
        stsc: Stsc {
            entries: vec![StscEntry {
                first_chunk: 1,
                samples_per_chunk: b.per_chunk,
                sample_description_index: 1,
            }],
        },
        stsz: Stsz {
            samples: match b.stsz_count {
                Some(count) => StszSamples::Identical { count, size: 8 },
                None => StszSamples::Different { sizes },
            },
        },
        stco: (!b.wide_offsets).then(|| Stco {
            entries: chunk_offsets.iter().map(|o| *o as u32).collect(),
        }),
        co64: b.wide_offsets.then(|| Co64 {
            entries: chunk_offsets.clone(),
        }),
        ..Stbl::default()
    };
    let edts = b.edit_media_time.map(|t| Edts {
        elst: Some(Elst {
            entries: vec![ElstEntry {
                segment_duration: 1000,
                media_time: Some(t),
                ..ElstEntry::default()
            }],
        }),
    });
    Moov {
        mvhd: Mvhd {
            timescale: 1000,
            duration: u64::from(n) * 40,
            ..Mvhd::default()
        },
        mvex: b.fragmented.then(Mvex::default),
        trak: vec![Trak {
            tkhd: Tkhd {
                track_id: 1,
                enabled: true,
                in_movie: true,
                ..Tkhd::default()
            },
            edts,
            mdia: Mdia {
                mdhd: Mdhd {
                    timescale: b.timescale,
                    ..Mdhd::default()
                },
                hdlr: Hdlr {
                    handler: FourCC::new(b.handler),
                    name: "v".into(),
                },
                minf: Minf {
                    vmhd: Some(Vmhd::default()),
                    dinf: Dinf::default(),
                    stbl,
                    ..Minf::default()
                },
            },
            ..Trak::default()
        }],
        ..Moov::default()
    }
}

/// ftyp, moov, mdat; chunk offsets point into the mdat.
fn file_bytes(b: &Build) -> Vec<u8> {
    let payloads: Vec<Vec<u8>> = b
        .samples
        .iter()
        .enumerate()
        .map(|(i, s)| {
            if b.codec == VideoCodec::Av1 {
                vec![0x32, i as u8, 0xCD]
            } else {
                payload(i, s.key)
            }
        })
        .collect();
    let sizes: Vec<u32> = payloads.iter().map(|p| p.len() as u32).collect();
    let mut ftyp = Vec::new();
    Ftyp {
        major_brand: FourCC::new(b"isom"),
        minor_version: 0,
        compatible_brands: vec![FourCC::new(b"isom")],
    }
    .encode(&mut ftyp)
    .expect("the fixture is valid");
    // The moov's size does not depend on the offsets' values (fixed-width fields).
    let mut probe = Vec::new();
    let chunks = payloads.chunks(b.per_chunk as usize).count();
    moov(b, vec![0; chunks], sizes.clone())
        .encode(&mut probe)
        .expect("the fixture is valid");
    let mdat_data_start = (ftyp.len() + probe.len() + 8) as u64;
    let mut offsets = Vec::new();
    let mut at = mdat_data_start;
    for chunk in payloads.chunks(b.per_chunk as usize) {
        offsets.push(at);
        at += chunk.iter().map(|p| p.len() as u64).sum::<u64>();
    }
    let mut out = ftyp;
    moov(b, offsets, sizes)
        .encode(&mut out)
        .expect("the fixture is valid");
    let data: Vec<u8> = payloads.concat();
    out.extend_from_slice(&(data.len() as u32 + 8).to_be_bytes());
    out.extend_from_slice(b"mdat");
    out.extend_from_slice(&data);
    out
}

fn write(dir: &TempDir, name: &str, bytes: &[u8]) -> PathBuf {
    let path = dir.path().join(name);
    std::fs::write(&path, bytes).expect("the fixture is valid");
    path
}

fn open(b: &Build) -> (TempDir, Mp4Demuxer) {
    let dir = TempDir::new().expect("the fixture is valid");
    let path = write(&dir, "v.mp4", &file_bytes(b));
    let demux = Mp4Demuxer::open(&path).expect("the fixture is valid");
    (dir, demux)
}

fn key_every(n: usize, count: usize) -> Vec<S> {
    (0..count)
        .map(|i| S {
            delta: 40,
            cts_offset: 0,
            key: i % n == 0,
        })
        .collect()
}

fn drain(d: &mut Mp4Demuxer) -> Vec<gpu_video::demux::Packet> {
    std::iter::from_fn(|| d.next_packet().expect("the fixture is valid")).collect()
}

#[test]
fn packets_come_in_decode_order_as_annex_b_with_parameter_sets_ahead_of_key_frames() {
    let (_dir, mut d) = open(&Build::new(key_every(4, 6)));
    assert_eq!(d.info().codec, VideoCodec::H264);
    assert_eq!(
        (d.info().width, d.info().height, d.info().samples),
        (64, 48, 6)
    );
    let packets = drain(&mut d);
    assert_eq!(packets.len(), 6);
    let sets = [0, 0, 0, 1, 0x67, 0x64, 0x00, 0x1f, 0, 0, 0, 1, 0x68, 0xee];
    // sample 0 is a key frame: the parameter sets, then the NAL behind a start code
    assert_eq!(&packets[0].data[..sets.len()], &sets);
    assert_eq!(&packets[0].data[sets.len()..], &[0, 0, 0, 1, 0x65, 0, 0xAB]);
    // sample 1 is not: the NAL alone
    assert_eq!(packets[1].data, [0, 0, 0, 1, 0x41, 1, 0xAB]);
    assert!(packets[4].key && packets[4].data.starts_with(&sets));
    let pts: Vec<i64> = packets.iter().map(|p| p.pts_us).collect();
    assert_eq!(pts, [0, 40_000, 80_000, 120_000, 160_000, 200_000]);
    assert!(packets.iter().all(|p| !p.discontinuity));
}

#[test]
fn a_seek_goes_to_the_key_frame_at_or_before_the_time_and_marks_a_discontinuity() {
    let (_dir, mut d) = open(&Build::new(key_every(4, 10)));
    // sample 6 is at 0.24 s; the key frames are samples 0, 4 (0.16 s) and 8 (0.32 s)
    let at = d.seek(0.24);
    assert!((at - 0.16).abs() < 1e-9, "{at}");
    let first = d
        .next_packet()
        .expect("the fixture is valid")
        .expect("the fixture is valid");
    assert!(first.key && first.discontinuity);
    assert_eq!(first.pts_us, 160_000);
    assert_eq!(&first.data[first.data.len() - 3..], &[0x65, 4, 0xAB]);
    assert!(
        !d.next_packet()
            .expect("the fixture is valid")
            .expect("the fixture is valid")
            .discontinuity
    );
}

#[test]
fn a_seek_exactly_on_a_key_frame_stays_on_it_and_one_before_the_start_goes_to_the_first() {
    let (_dir, mut d) = open(&Build::new(key_every(4, 10)));
    assert!((d.seek(0.32) - 0.32).abs() < 1e-9);
    assert_eq!(
        d.next_packet()
            .expect("the fixture is valid")
            .expect("the fixture is valid")
            .pts_us,
        320_000
    );
    assert!(d.seek(-5.0).abs() < 1e-9);
    let first = d
        .next_packet()
        .expect("the fixture is valid")
        .expect("the fixture is valid");
    assert_eq!(first.pts_us, 0);
    assert!(
        !first.discontinuity,
        "the first frame is the stream's start, not a jump"
    );
}

#[test]
fn a_seek_past_the_end_goes_to_the_last_key_frame() {
    let (_dir, mut d) = open(&Build::new(key_every(4, 10)));
    assert!((d.seek(99.0) - 0.32).abs() < 1e-9);
    assert_eq!(drain(&mut d).len(), 2);
}

#[test]
fn composition_offsets_give_presentation_times_from_the_earliest_frame() {
    // decode order I P B B: presentation order I B B P, the first frame shown at offset 80
    let samples = [(80, true), (200, false), (80, false), (80, false)]
        .into_iter()
        .map(|(cts_offset, key)| S {
            delta: 40,
            cts_offset,
            key,
        })
        .collect();
    let (_dir, mut d) = open(&Build::new(samples));
    let pts: Vec<i64> = drain(&mut d).iter().map(|p| p.pts_us).collect();
    // dts 0, 40, 80, 120 plus offsets 80, 200, 80, 80, less the start 80
    assert_eq!(pts, [0, 160_000, 80_000, 120_000]);
}

#[test]
fn an_edit_lists_media_time_is_the_presentation_start() {
    let mut b = Build::new(key_every(1, 3));
    b.edit_media_time = Some(40);
    let (_dir, mut d) = open(&b);
    let pts: Vec<i64> = drain(&mut d).iter().map(|p| p.pts_us).collect();
    assert_eq!(pts, [-40_000, 0, 40_000]);
}

#[test]
fn the_timescale_is_applied_and_64_bit_chunk_offsets_are_read() {
    let mut b = Build::new(key_every(1, 3));
    b.timescale = 90_000;
    b.wide_offsets = true;
    for s in &mut b.samples {
        s.delta = 3600;
    }
    let (_dir, mut d) = open(&b);
    let pts: Vec<i64> = drain(&mut d).iter().map(|p| p.pts_us).collect();
    assert_eq!(pts, [0, 40_000, 80_000]);
}

#[test]
fn av1_samples_are_raw_with_the_sequence_header_ahead_of_key_frames() {
    let mut b = Build::new(key_every(2, 3));
    b.codec = VideoCodec::Av1;
    let (_dir, mut d) = open(&b);
    assert_eq!(d.info().codec, VideoCodec::Av1);
    let packets = drain(&mut d);
    assert_eq!(packets[0].data, [0x0A, 0x01, 0x77, 0x32, 0, 0xCD]);
    assert_eq!(packets[1].data, [0x32, 1, 0xCD]);
}

fn refusal_of(bytes: &[u8]) -> (Refusal, String) {
    let dir = TempDir::new().expect("the fixture is valid");
    let path = write(&dir, "v.mp4", bytes);
    let err = Mp4Demuxer::open(&path).expect_err("the file is refused");
    (
        err.refusal().expect("the fixture is valid"),
        err.to_string(),
    )
}

#[test]
fn a_file_with_no_moov_is_unreadable() {
    let full = file_bytes(&Build::new(key_every(1, 3)));
    let moov_at = full
        .windows(4)
        .position(|w| w == b"moov")
        .expect("the fixture is valid")
        - 4;
    let mdat_at = full
        .windows(4)
        .position(|w| w == b"mdat")
        .expect("the fixture is valid")
        - 4;
    let mut no_moov = full[..moov_at].to_vec();
    no_moov.extend_from_slice(&full[mdat_at..]);
    let (refusal, text) = refusal_of(&no_moov);
    assert_eq!(refusal, Refusal::Unreadable, "{text}");
}

#[test]
fn a_truncated_moov_is_unreadable() {
    let full = file_bytes(&Build::new(key_every(1, 3)));
    let moov_at = full
        .windows(4)
        .position(|w| w == b"moov")
        .expect("the fixture is valid")
        - 4;
    let (refusal, text) = refusal_of(&full[..moov_at + 40]);
    assert_eq!(refusal, Refusal::Unreadable, "{text}");
}

#[test]
fn bytes_that_are_not_a_video_are_unreadable() {
    let (refusal, _) = refusal_of(b"this is a text file, not a movie");
    assert_eq!(refusal, Refusal::Unreadable);
    let (refusal, _) = refusal_of(&[]);
    assert_eq!(refusal, Refusal::Unreadable);
}

#[test]
fn a_file_with_no_video_track_shows_no_stream() {
    let mut b = Build::new(key_every(1, 3));
    b.handler = b"soun";
    let (refusal, text) = refusal_of(&file_bytes(&b));
    assert_eq!(refusal, Refusal::NoStream, "{text}");
}

#[test]
fn ogg_is_a_codec_refusal_the_prepared_copy_cures() {
    let (refusal, _) = refusal_of(b"OggS\0\x02\0\0\0\0\0\0\0\0");
    assert_eq!(refusal, Refusal::Codec);
}

#[test]
fn the_mp4_demuxer_leaves_matroska_to_its_own() {
    let (refusal, text) = refusal_of(&[0x1A, 0x45, 0xDF, 0xA3, 0x9F, 0x42, 0x86, 0x81, 1]);
    assert_eq!(refusal, Refusal::Codec, "{text}");
}

#[test]
fn a_fragmented_file_with_no_fragment_shows_no_stream() {
    let mut b = Build::new(key_every(1, 3));
    b.fragmented = true;
    let (refusal, text) = refusal_of(&file_bytes(&b));
    assert_eq!(refusal, Refusal::NoStream, "{text}");
}

#[test]
fn tables_that_disagree_are_unreadable_at_open() {
    let mut full = file_bytes(&Build::new(key_every(1, 4)));
    // stts says 4 samples; make it say 5 (the count sits right after the 4-byte entry count)
    let at = full
        .windows(4)
        .position(|w| w == b"stts")
        .expect("the fixture is valid");
    let count_at = at + 4 + 4 + 4;
    assert_eq!(&full[count_at..count_at + 4], &[0, 0, 0, 4]);
    full[count_at + 3] = 5;
    let (refusal, text) = refusal_of(&full);
    assert_eq!(refusal, Refusal::Unreadable, "{text}");
}

#[test]
fn a_sample_past_the_end_of_the_file_fails_when_reached_not_at_open() {
    let mut full = file_bytes(&Build::new(key_every(1, 4)));
    full.truncate(full.len() - 5);
    let dir = TempDir::new().expect("the fixture is valid");
    let path = write(&dir, "v.mp4", &full);
    let mut d = Mp4Demuxer::open(&path).expect("the fixture is valid");
    for _ in 0..3 {
        assert!(d.next_packet().expect("the fixture is valid").is_some());
    }
    let err = d.next_packet().expect_err("the file is refused");
    assert!(matches!(err, VideoError::SampleTable(_)), "{err}");
    assert_eq!(err.refusal(), Some(Refusal::Unreadable));
}

#[test]
fn a_corrupt_nal_length_is_a_corrupt_bitstream() {
    let mut full = file_bytes(&Build::new(key_every(1, 2)));
    let mdat = full
        .windows(4)
        .position(|w| w == b"mdat")
        .expect("the fixture is valid")
        + 4;
    full[mdat + 3] = 200; // the first sample's NAL length now runs past its sample
    let dir = TempDir::new().expect("the fixture is valid");
    let path = write(&dir, "v.mp4", &full);
    let mut d = Mp4Demuxer::open(&path).expect("the fixture is valid");
    let err = d.next_packet().expect_err("the file is refused");
    assert_eq!(err.refusal(), Some(Refusal::Corrupt), "{err}");
}

#[test]
fn an_stsz_that_claims_billions_of_samples_is_refused_before_anything_is_allocated() {
    // 0xFFFF_FFF0 samples of 8 bytes would be a 32 GiB vector: the abort of the engine process
    // that the photos share. The count is checked against MAX_SAMPLES before the table is built.
    let mut b = Build::new(key_every(1, 4));
    b.stsz_count = Some(0xFFFF_FFF0);
    let (refusal, text) = refusal_of(&file_bytes(&b));
    assert_eq!(refusal, Refusal::Unreadable, "{text}");
    assert!(text.contains("samples"), "{text}");
}
