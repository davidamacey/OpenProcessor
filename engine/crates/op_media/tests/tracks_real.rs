//! The `tracks` reader against the real ExifTool (12.15 or newer) and the generated fixture files
//! of `tests/fixtures/tracks` (`make_fixtures.py` says how each is made).
//!
//! The embedded points are held to ExifTool's own `-ee3 -p` print of the same file, the reference
//! of the plan's bar ("embedded track points equal the ExifTool `-p ... -ee3` reference: count,
//! first and last fix").

#![expect(
    clippy::trivially_copy_pass_by_ref,
    reason = "the box and GPMF helpers take the b\"....\" key literals as written at each call"
)]

use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Duration;

use op_config::Env;
use op_media::exiftool::{ExifToolPool, TracksSettings};
use op_media::tracks::{Container, FileTracks, TracksError, Transfer, read_tracks};

const BOUND: Duration = Duration::from_secs(60);

fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/tracks")
        .join(name)
}

async fn read(name: &str) -> FileTracks {
    read_path(&fixture(name)).await
}

async fn read_path(path: &Path) -> FileTracks {
    let settings = TracksSettings::from_env(&Env::from_process()).expect("settings");
    let pool = ExifToolPool::start(settings.pool)
        .await
        .expect("a real exiftool starts");
    let tracks = read_tracks(&pool, path, BOUND)
        .await
        .unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    pool.close().await;
    tracks
}

/// `(latitude, longitude)` of every embedded document, as ExifTool prints them with
/// `-ee3 -n -p`: one line per document, which for a sample of several fixes is its last fix.
fn reference_lines(name: &str) -> Vec<String> {
    let out = Command::new("exiftool")
        .args(["-ee3", "-n", "-p", "$GPSLatitude $GPSLongitude"])
        .arg(fixture(name))
        .output()
        .expect("exiftool runs");
    String::from_utf8(out.stdout)
        .expect("text")
        .lines()
        .map(str::to_owned)
        .collect()
}

/// The real ExifTool, asked for the first pass's tags only: the length the reader gives is what the picture and
/// the sound play (1 s), not the movie header's 6 s that a subtitle cue running past them stretches. A test
/// over a made-up tag map cannot see a tag the pass never asked ExifTool for.
#[tokio::test]
async fn a_subtitle_track_longer_than_the_picture_does_not_stretch_the_length() {
    let tracks = read("long_subtitle.mp4").await;
    let duration = tracks.streams.duration_s.expect("a length");
    assert!((duration - 1.0).abs() < 0.1, "the length was {duration}");
}

#[tokio::test]
async fn an_hlg_hevc_clip_gives_the_exact_codec_string_depth_and_transfer() {
    let tracks = read("hevc_hlg.mp4").await;
    let s = &tracks.streams;
    assert_eq!(s.container, Some(Container::Mp4));
    assert_eq!(
        (s.width, s.height, s.rotation_deg),
        (Some(64), Some(48), Some(0))
    );
    assert_eq!(s.frame_rate, Some(24.0));
    assert!((s.duration_s.unwrap() - 1.0).abs() < 0.1);
    let video = s.video.as_ref().unwrap();
    // hvcC bytes `01 02 20 00 00 00 90 00 00 00 00 00 1e f0 00 fc fd fa fa`: profile space 0,
    // profile 2 (Main 10), compatibility flags 0x20000000 whose bit-reversed value is 0x4, tier 0
    // and level 0x1e = 30 (L30), constraint bytes 90 00 00 00 00 00 without the trailing zeros
    // (ISO/IEC 14496-15 Annex E; GPAC's `rfc_6381_get_codec_hevc` and FFmpeg 8's
    // `set_hevc_codec_str` give the same). FFmpeg 6.1.1's HLS muxer prints a fixed
    // `hvc1.2.4.L30.B01` for every Main 10 file: it does not read the constraint bytes.
    assert_eq!(video.fourcc, "hvc1");
    assert_eq!(video.codec_string.as_deref(), Some("hvc1.2.4.L30.90"));
    assert_eq!(video.bit_depth, Some(10));
    assert_eq!(video.transfer, Some(Transfer::Hlg));
    let audio = s.audio.as_ref().unwrap();
    assert_eq!(
        (audio.fourcc.as_str(), audio.codec_string.as_deref()),
        ("mp4a", Some("mp4a.40.2"))
    );
    assert!(!tracks.has_track && tracks.segments.is_empty());
}

#[tokio::test]
async fn hev1_is_kept_as_read_and_a_clip_without_audio_or_colr_has_neither() {
    let s = read("hev1_sdr.mp4").await.streams;
    let video = s.video.unwrap();
    assert_eq!(video.fourcc, "hev1");
    // `01 01 60 ...`: profile 1 (Main), compatibility 0x60000000 reversed is 0x6, level 30
    assert_eq!(video.codec_string.as_deref(), Some("hev1.1.6.L30.90"));
    assert_eq!((video.bit_depth, video.transfer), (Some(8), None));
    assert!(s.audio.is_none());
}

#[tokio::test]
async fn a_portrait_quicktime_clip_has_its_rotation_frame_rate_and_avc_string() {
    let s = read("avc_portrait.mov").await.streams;
    assert_eq!(s.container, Some(Container::Mov));
    assert_eq!(s.rotation_deg, Some(90));
    assert_eq!(
        (s.width, s.height, s.frame_rate),
        (Some(64), Some(48), Some(30.0))
    );
    let video = s.video.unwrap();
    // avcC bytes `01 64 00 0a`: High profile 0x64, no constraint flags, level 0x0a. ffmpeg's HLS
    // muxer prints `avc1.64000a` for the same file.
    assert_eq!(video.codec_string.as_deref(), Some("avc1.64000A"));
    assert_eq!(video.bit_depth, Some(8));
    assert_eq!(s.audio.unwrap().codec_string.as_deref(), Some("mp4a.40.2"));
}

#[tokio::test]
async fn one_fix_per_sample_equals_the_exiftool_reference() {
    let tracks = read("gpmf_1hz.mp4").await;
    assert!(tracks.has_track);
    assert_eq!(tracks.segments.len(), 1);
    let points = &tracks.segments[0];
    let reference = reference_lines("gpmf_1hz.mp4");
    assert_eq!(points.len(), reference.len());
    for (point, line) in points.iter().zip(&reference) {
        assert_eq!(format!("{} {}", point.lat, point.lon), *line);
    }
    assert_eq!(points[0].t_media_s, Some(0.0));
    assert_eq!(points[5].t_media_s, Some(5.0));
    assert_eq!(points[5].t_utc - points[0].t_utc, 5.0);
    assert!(tracks.streams.video.is_none());
}

#[tokio::test]
async fn eighteen_fixes_per_sample_keep_their_own_media_time() {
    let tracks = read("gpmf_18hz.mp4").await;
    let points = &tracks.segments[0];
    // Fix i of 18 in sample s is at s + i/18 s; one point per second keeps fix 0 of each of the 5
    // samples and the very last fix (sample 4, fix 17).
    assert_eq!(points.len(), 6);
    let first = &points[0];
    assert_eq!(first.lat, 48.0);
    assert_eq!(first.t_media_s, Some(0.0));
    assert_eq!(
        first.speed_mps,
        Some(1.5),
        "a GoPro speed is metres per second in the answer whichever unit ExifTool printed: m/s \
         before 13.04 (the host has 12.76), km/h from it (the stack has 13.25)"
    );
    assert_eq!(first.alt_m, Some(500.0));
    let last = points.last().unwrap();
    assert_eq!(last.lat, 48.00089);
    // the last fix is not at its sample's start: SampleTime 4 + 17/18 of the 1 s sample
    assert_eq!(last.t_media_s, Some(4.944));
    for point in points {
        let offset = point.t_utc - first.t_utc;
        assert!((point.t_media_s.unwrap() - (offset + first.t_media_s.unwrap())).abs() <= 0.1);
    }
    let reference = reference_lines("gpmf_18hz.mp4");
    assert_eq!(reference.len(), 5, "ExifTool prints one line per sample");
    assert_eq!(
        reference[0].split(' ').next(),
        Some("48.00017"),
        "ExifTool prints the last fix of a sample"
    );
}

/// A KLV item of GPMF: key, type, structure size, repeat, payload padded to 4 bytes
/// (<https://github.com/gopro/gpmf-parser>).
fn klv(key: &[u8; 4], kind: u8, size: u8, repeat: u16, payload: &[u8]) -> Vec<u8> {
    let mut out = key.to_vec();
    out.extend([kind, size]);
    out.extend(repeat.to_be_bytes());
    out.extend(payload);
    out.resize(out.len().next_multiple_of(4), 0);
    out
}

fn container(key: &[u8; 4], inner: &[u8]) -> Vec<u8> {
    klv(
        key,
        0,
        1,
        u16::try_from(inner.len()).expect("a container fits 64 KiB"),
        inner,
    )
}

/// One `gpmd` sample of `fixes` fixes, one second apart, whose GPSU says year `2000 + year`.
fn gpmd_sample(year: usize, fixes: usize) -> Vec<u8> {
    gpmd_sample_with_fix(year, fixes, None)
}

/// A `gpmd` sample that also says `GPSF`, the GPS fix: 0 no lock, 2 or 3 a 2D or 3D lock.
fn gpmd_sample_with_fix(year: usize, fixes: usize, gpsf: Option<u32>) -> Vec<u8> {
    let mut gps5 = Vec::new();
    for t in 0..i32::try_from(fixes).expect("fits") {
        for value in [
            480_000_000 + t * 10,
            110_000_000 + t * 10,
            500_000,
            1_500,
            1_600,
        ] {
            gps5.extend(value.to_be_bytes());
        }
    }
    let scale: Vec<u8> = [10_000_000_i32, 10_000_000, 1_000, 1_000, 100]
        .iter()
        .flat_map(|v| v.to_be_bytes())
        .collect();
    let mut stream = klv(b"SCAL", b'l', 4, 5, &scale);
    stream.extend(klv(
        b"GPSU",
        b'U',
        16,
        1,
        format!("{year:02}1010120000.000").as_bytes(),
    ));
    if let Some(gpsf) = gpsf {
        stream.extend(klv(b"GPSF", b'L', 4, 1, &gpsf.to_be_bytes()));
    }
    stream.extend(klv(
        b"GPS5",
        b'l',
        20,
        u16::try_from(fixes).expect("fits"),
        &gps5,
    ));
    let mut device = klv(b"DVID", b'L', 4, 1, &1_u32.to_be_bytes());
    device.extend(container(b"STRM", &stream));
    container(b"DEVC", &device)
}

fn mp4_box(kind: &[u8; 4], payload: &[u8]) -> Vec<u8> {
    let mut out = u32::try_from(8 + payload.len())
        .expect("fits")
        .to_be_bytes()
        .to_vec();
    out.extend(kind);
    out.extend(payload);
    out
}

fn full_box(kind: &[u8; 4], payload: &[u8]) -> Vec<u8> {
    let mut body = vec![0, 0, 0, 0];
    body.extend(payload);
    mp4_box(kind, &body)
}

fn words(values: &[u32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_be_bytes()).collect()
}

/// A metadata-only MP4 with one `gpmd` track holding `samples`, each `ticks` long (timescale 1000).
fn gpmd_mp4(samples: &[Vec<u8>], ticks: u32) -> Vec<u8> {
    let count = u32::try_from(samples.len()).expect("fits");
    let total = ticks * count;
    let ftyp = mp4_box(b"ftyp", b"mp41\0\0\0\0mp41");
    let mdat = mp4_box(b"mdat", &samples.concat());
    let matrix = words(&[0x10000, 0, 0, 0, 0x10000, 0, 0, 0, 0x4000_0000]);
    let mvhd = full_box(
        b"mvhd",
        &[
            words(&[0, 0, 1000, total, 0x0001_0000]),
            vec![1, 0],
            vec![0; 10],
            matrix.clone(),
            vec![0; 24],
            words(&[2]),
        ]
        .concat(),
    );
    let tkhd = {
        let mut b = words(&[3]);
        b.extend(words(&[0, 0, 1, 0, total]));
        b.extend([0; 16]);
        b.extend(&matrix);
        b.extend([0; 8]);
        let mut full = mp4_box(b"tkhd", &b);
        full.splice(8..12, [0, 0, 0, 3]);
        full
    };
    let mdhd = full_box(
        b"mdhd",
        &[words(&[0, 0, 1000, total]), vec![0x55, 0xc4, 0, 0]].concat(),
    );
    let hdlr = full_box(
        b"hdlr",
        &[
            words(&[0]),
            b"meta".to_vec(),
            vec![0; 12],
            b"GoPro MET\0".to_vec(),
        ]
        .concat(),
    );
    let dinf = mp4_box(
        b"dinf",
        &full_box(b"dref", &[words(&[1]), full_box(b"url ", &[])].concat()),
    );
    let entry = mp4_box(b"gpmd", &[vec![0; 6], vec![0, 1]].concat());
    let stsd = full_box(b"stsd", &[words(&[1]), entry].concat());
    let stts = full_box(b"stts", &words(&[1, count, ticks]));
    let stsc = full_box(b"stsc", &words(&[1, 1, count, 1]));
    let sizes: Vec<u32> = samples
        .iter()
        .map(|s| u32::try_from(s.len()).expect("fits"))
        .collect();
    let stsz = full_box(b"stsz", &[words(&[0, count]), words(&sizes)].concat());
    let stco = full_box(
        b"stco",
        &words(&[1, u32::try_from(ftyp.len() + 8).expect("fits")]),
    );
    let stbl = mp4_box(b"stbl", &[stsd, stts, stsc, stsz, stco].concat());
    let minf = mp4_box(b"minf", &[full_box(b"nmhd", &[]), dinf, stbl].concat());
    let mdia = mp4_box(b"mdia", &[mdhd, hdlr, minf].concat());
    let moov = mp4_box(
        b"moov",
        &[mvhd, mp4_box(b"trak", &[tkhd, mdia].concat())].concat(),
    );
    [ftyp, mdat, moov].concat()
}

/// Seconds since the epoch of `GPSU` 10-10-10 12:00:00 UTC in the year 2000 + `year` (10 to 14).
const GPSU_EPOCH: [(usize, f64); 5] = [
    (10, 1_286_712_000.0),
    (11, 1_318_248_000.0),
    (12, 1_349_870_400.0),
    (13, 1_381_406_400.0),
    (14, 1_412_942_400.0),
];

#[tokio::test]
async fn a_sample_with_no_gps_lock_gives_no_fix_and_a_clip_without_a_lock_has_no_track() {
    // GPSF 0 = no lock (https://github.com/gopro/gpmf-parser). Year 12 has no GPSF of its own and
    // follows year 11's 0 (sticky); year 10 comes before any GPSF and stays.
    let modes = [None, Some(3), Some(0), None, Some(2)];
    let years = [10, 11, 12, 13, 14];
    let dir = tempfile::tempdir().unwrap();
    let write = |name: &str, samples: Vec<Vec<u8>>| {
        let path = dir.path().join(name);
        std::fs::write(&path, gpmd_mp4(&samples, 1_000)).unwrap();
        path
    };
    let mixed = write(
        "mixed.mp4",
        years
            .iter()
            .zip(modes)
            .map(|(y, m)| gpmd_sample_with_fix(*y, 1, m))
            .collect(),
    );
    let no_lock = write(
        "no_lock.mp4",
        years
            .iter()
            .map(|y| gpmd_sample_with_fix(*y, 1, Some(0)))
            .collect(),
    );
    let settings = TracksSettings::from_env(&Env::from_process()).expect("settings");
    let pool = ExifToolPool::start(settings.pool)
        .await
        .expect("a real exiftool starts");
    let kept = read_tracks(&pool, &mixed, BOUND).await.expect("mixed");
    let none = read_tracks(&pool, &no_lock, BOUND).await.expect("no lock");
    pool.close().await;

    let kept_at: Vec<f64> = kept.segments.concat().iter().map(|p| p.t_utc).collect();
    let expected: Vec<f64> = [10, 11, 14]
        .iter()
        .map(|y| GPSU_EPOCH.iter().find(|(k, _)| k == y).unwrap().1)
        .collect();
    assert_eq!(kept_at, expected);
    assert!(!none.has_track && none.segments.is_empty());
}

/// 64 samples of 3,000 fixes one second apart is 192,000 points after thinning: 54 segments, more
/// than the 50 a track may have. ExifTool needs about a minute for the file, so this runs in the
/// sweep, not in the quick suite:
/// `cargo test -p op_media --test tracks_real -- --ignored`.
#[tokio::test]
#[ignore = "owed to the sweep: ExifTool takes about a minute to read 192,000 fixes"]
async fn a_track_of_more_than_fifty_segments_is_refused() {
    let samples: Vec<Vec<u8>> = (0..64).map(|i| gpmd_sample(10 + i, 3_000)).collect();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("long.mp4");
    std::fs::write(&path, gpmd_mp4(&samples, 3_000_000)).unwrap();
    let settings = TracksSettings::from_env(&Env::from_process()).expect("settings");
    let pool = ExifToolPool::start(settings.pool)
        .await
        .expect("a real exiftool starts");
    let error = read_tracks(&pool, &path, Duration::from_secs(600))
        .await
        .unwrap_err();
    pool.close().await;
    assert_eq!(error, TracksError::TooManySegments { segments: 54 });

    let note = error.to_string();
    assert!(note.contains("54 segments"), "{note}");
}

/// The video engine's fixtures, made by ffmpeg with `-itsoffset 0.5`: the picture alone after an empty edit of 0.5 s
/// (ffprobe: format `start_time` 0.5; the tracks' length of 1 s covers the empty part) and the same picture with sound
/// from 0 (`start_time` 0). A file whose movie never opens with an empty edit starts at 0.
#[tokio::test]
async fn the_start_of_the_presentation_on_the_movie_timeline_is_read_from_the_edit_lists() {
    let engine =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../video_engine/tests/fixtures/video");
    let video_only = read_path(&engine.join("lead_video_only.mp4")).await;
    assert_eq!(video_only.streams.start_offset_s, Some(0.5));
    assert_eq!(video_only.streams.duration_s, Some(1.0));
    let with_sound = read_path(&engine.join("lead_video_audio.mp4")).await;
    assert_eq!(with_sound.streams.start_offset_s, Some(0.0));
    assert_eq!(
        read("avc_portrait.mov").await.streams.start_offset_s,
        Some(0.0)
    );
}
