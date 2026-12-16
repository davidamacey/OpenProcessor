//! The host need of a photo (`docs/design/large_photo_decode_plan.md` section 6) is at least what
//! its decode peaks at and at most 1.5 times that, for every decode path that can be fed a photo
//! made at test time: JPEG (baseline, progressive, CMYK, reduced), PNG (8 and 16 bit), TIFF, BMP,
//! WebP, GIF, Photoshop and SVG.
//!
//! The plan names a counting global allocator for this. It cannot see libjpeg-turbo's or libheif's
//! own `malloc`, so each decode runs in a fresh child process (this test binary, one test) and the
//! peak is the growth of the kernel's resident-set high-water mark (`VmHWM`, reset through
//! `/proc/self/clear_refs`) over the decode, the file read included. A fresh process keeps the
//! allocator's retained free memory from hiding the peak.
//!
//! Camera RAW is measured on DNG files written at test time (`raw_support`): an RGGB mosaic at full size and
//! at half size (LibRaw's half-size mode), and a four-colour linear raw (the worst path of the floor).
//!
//! HEIF, JPEG XL and JPEG 2000 have no encoder in the tree, so the committed rows do not measure them.
//! They are measured from real files: `HOST_NEED_SAMPLES` names a JSON list (an array of
//! `{"name", "file", "cap_mp"}`; a relative `file` is read from the list's folder) and every listed
//! file runs in its own child under its cap with the same bar. A listed file that is missing is a
//! failure, never a skip. Unset, that mode does nothing (`docs/design/v080_rust/08_raw_and_formats_plan.md` section 6).

#[path = "large_jpeg_support/mod.rs"]
#[expect(dead_code, reason = "the square helpers are the reduced-decode tests'")]
mod large_jpeg_support;

#[path = "raw_support/mod.rs"]
mod raw_support;

use std::fmt::Write as _;
use std::io::Cursor;
use std::process::Command;

use frame_engine::host::{admit, decode_checked};
use image::{ImageFormat, RgbImage};
use large_jpeg_support as support;

const FILE_ENV: &str = "HOST_NEED_FILE";
const CAP_ENV: &str = "HOST_NEED_CAP_MP";
const SAMPLES_ENV: &str = "HOST_NEED_SAMPLES";

fn status_kib(key: &str) -> u64 {
    std::fs::read_to_string("/proc/self/status")
        .expect("procfs")
        .lines()
        .find_map(|l| {
            l.strip_prefix(key)?
                .trim_start_matches(':')
                .split_whitespace()
                .next()?
                .parse()
                .ok()
        })
        .expect("a status line")
}

/// The child: decode one file and print what the kernel saw.
// child of a test: it prints the measurement its parent test reads and judges
#[test]
fn measure_child() {
    let (Ok(path), Ok(cap)) = (std::env::var(FILE_ENV), std::env::var(CAP_ENV)) else {
        return;
    };
    std::fs::write("/proc/self/clear_refs", "5").expect("reset the high-water mark");
    let baseline = status_kib("VmRSS") * 1024;
    let data = std::fs::read(path).expect("the file");
    let admitted = admit(&data, cap.parse().expect("a cap")).expect("admitted");
    let frame = decode_checked(&data, admitted.size, admitted.scale).expect("decoded");
    let peak = status_kib("VmHWM") * 1024 - baseline;
    println!("MEASURED peak={peak} need={}", admitted.need);
    drop(frame);
}

/// `(peak, need)` of decoding `file` under a cap of `cap_mp`, measured in a child process.
fn measure(file: &[u8], cap_mp: f64) -> (u64, u64) {
    let dir = tempfile::tempdir().expect("a temp dir");
    let path = dir.path().join("photo");
    std::fs::write(&path, file).expect("write");
    measure_path(&path, cap_mp)
}

/// The same for a file already on disk.
fn measure_path(path: &std::path::Path, cap_mp: f64) -> (u64, u64) {
    let out = Command::new(std::env::current_exe().expect("this binary"))
        .args([
            "--exact",
            "measure_child",
            "--nocapture",
            "--test-threads",
            "1",
        ])
        .env(FILE_ENV, path)
        .env(CAP_ENV, cap_mp.to_string())
        .output()
        .expect("the child runs");
    let text = String::from_utf8_lossy(&out.stdout);
    assert!(
        out.status.success(),
        "child failed: {text}{}",
        String::from_utf8_lossy(&out.stderr)
    );
    // libtest starts its own line ("test measure_child ... ") before the child's print
    let line = text
        .lines()
        .find_map(|l| l.split_once("MEASURED "))
        .unwrap_or_else(|| panic!("no measurement in: {text}"))
        .1;
    let field = |name: &str| -> u64 {
        line.split_whitespace()
            .find_map(|p| p.strip_prefix(name)?.strip_prefix('=')?.parse().ok())
            .expect(name)
    };
    (field("peak"), field("need"))
}

fn encode(rgb: &[u8], w: u32, h: u32, format: ImageFormat) -> Vec<u8> {
    let mut out = Vec::new();
    RgbImage::from_raw(w, h, rgb.to_vec())
        .expect("a picture")
        .write_to(&mut Cursor::new(&mut out), format)
        .expect("encoded");
    out
}

fn png(rgb: &[u8], (w, h): (u32, u32), colour: png::ColorType, depth: png::BitDepth) -> Vec<u8> {
    let mut out = Vec::new();
    let mut encoder = png::Encoder::new(&mut out, w, h);
    encoder.set_color(colour);
    encoder.set_depth(depth);
    let mut writer = encoder.write_header().expect("header");
    let wide = depth == png::BitDepth::Sixteen;
    let data: Vec<u8> = match (colour, wide) {
        (png::ColorType::Rgb, false) => rgb.to_vec(),
        (png::ColorType::Rgba, true) => rgb
            .as_chunks::<3>()
            .0
            .iter()
            .flat_map(|p| [p[0], p[0], p[1], p[1], p[2], p[2], 255, 255])
            .collect(),
        other => panic!("no encoder for {other:?}"),
    };
    writer.write_image_data(&data).expect("data");
    writer.finish().expect("finish");
    out
}

fn psd(rgb: &[u8], (w, h): (u32, u32)) -> Vec<u8> {
    let mut v = b"8BPS".to_vec();
    v.extend_from_slice(&[0, 1, 0, 0, 0, 0, 0, 0, 0, 3]);
    v.extend_from_slice(&h.to_be_bytes());
    v.extend_from_slice(&w.to_be_bytes());
    v.extend_from_slice(&[0, 8, 0, 3]);
    v.extend_from_slice(&[0; 12]);
    v.extend_from_slice(&[0, 0]);
    for channel in 0..3 {
        v.extend(rgb.iter().skip(channel).step_by(3));
    }
    v
}

fn svg() -> Vec<u8> {
    br##"<svg xmlns="http://www.w3.org/2000/svg" width="1600" height="1600"><rect width="1600" height="1600" fill="#3a6"/><circle cx="800" cy="800" r="500" fill="#fc0"/></svg>"##.to_vec()
}

/// Name, file and the cap in megapixels it is decoded under.
fn cases() -> Vec<(&'static str, Vec<u8>, f64)> {
    let (jw, jh) = (4000usize, 3000usize);
    let big = support::picture(jw, jh);
    let (w, h) = (2500u32, 2000u32);
    let mid = support::picture(w as usize, h as usize);
    let (gw, gh) = (1500u32, 1000u32);
    let small = support::picture(gw as usize, gh as usize);
    vec![
        ("jpeg baseline", support::encode(&big, jw, jh, false), 100.0),
        (
            "jpeg progressive",
            support::encode(&big, jw, jh, true),
            100.0,
        ),
        (
            "jpeg baseline 1/2",
            support::encode(&big, jw, jh, false),
            3.0,
        ),
        (
            "jpeg progressive 1/2",
            support::encode(&big, jw, jh, true),
            3.0,
        ),
        (
            "jpeg cmyk",
            support::encode_cmyk(&big, jw, jh, false),
            100.0,
        ),
        (
            "png 8-bit rgb",
            png(&mid, (w, h), png::ColorType::Rgb, png::BitDepth::Eight),
            100.0,
        ),
        (
            "png 16-bit rgba",
            png(&mid, (w, h), png::ColorType::Rgba, png::BitDepth::Sixteen),
            100.0,
        ),
        (
            "png 8-bit rgb 1/2",
            png(&mid, (w, h), png::ColorType::Rgb, png::BitDepth::Eight),
            1.25,
        ),
        ("tiff", encode(&mid, w, h, ImageFormat::Tiff), 100.0),
        ("bmp", encode(&mid, w, h, ImageFormat::Bmp), 100.0),
        ("webp", encode(&mid, w, h, ImageFormat::WebP), 100.0),
        ("gif", encode(&small, gw, gh, ImageFormat::Gif), 100.0),
        ("psd", psd(&mid, (w, h)), 100.0),
        ("svg", svg(), 100.0),
        ("raw mosaic", raw_support::dng(4000, 3000, 1), 100.0),
        ("raw mosaic 1/2", raw_support::dng(4000, 3000, 1), 3.0),
        (
            "raw 4-colour linear",
            raw_support::dng(2000, 1500, 4),
            100.0,
        ),
    ]
}

#[derive(serde::Deserialize)]
struct Sample {
    name: String,
    file: std::path::PathBuf,
    cap_mp: f64,
}

/// The listed real samples; empty when `HOST_NEED_SAMPLES` is unset.
fn listed_samples() -> Vec<(Sample, std::path::PathBuf)> {
    let Ok(list) = std::env::var(SAMPLES_ENV) else {
        return Vec::new();
    };
    let list = std::path::PathBuf::from(list);
    let text = std::fs::read_to_string(&list)
        .unwrap_or_else(|e| panic!("{SAMPLES_ENV} {}: {e}", list.display()));
    let samples: Vec<Sample> = serde_json::from_str(&text)
        .unwrap_or_else(|e| panic!("{SAMPLES_ENV} {}: {e}", list.display()));
    let dir = list.parent().expect("a folder").to_path_buf();
    samples
        .into_iter()
        .map(|s| {
            let path = dir.join(&s.file);
            (s, path)
        })
        .collect()
}

#[test]
fn every_listed_sample_is_at_least_the_measured_peak_and_at_most_one_and_a_half_times_it() {
    let samples = listed_samples();
    let mut table = String::new();
    let mut failures = Vec::new();
    for (sample, path) in &samples {
        if !path.is_file() {
            failures.push(format!("{}: {} is missing", sample.name, path.display()));
            continue;
        }
        let (peak, need) = measure_path(path, sample.cap_mp);
        let ratio = need as f64 / peak as f64;
        writeln!(
            table,
            "{:24} peak {peak:>11} need {need:>11} ratio {ratio:.2}",
            sample.name
        )
        .unwrap();
        if need < peak || ratio > 1.5 {
            failures.push(format!(
                "{}: need {need}, peak {peak}, ratio {ratio:.2}",
                sample.name
            ));
        }
    }
    println!("{table}");
    assert!(failures.is_empty(), "{}\n{table}", failures.join("\n"));
}

#[test]
fn every_estimate_is_at_least_the_measured_peak_and_at_most_one_and_a_half_times_it() {
    let mut table = String::new();
    let mut failures = Vec::new();
    for (name, file, cap) in cases() {
        let (peak, need) = measure(&file, cap);
        let ratio = need as f64 / peak as f64;
        writeln!(
            table,
            "{name:24} file {:>9} peak {peak:>11} need {need:>11} ratio {ratio:.2}",
            file.len()
        )
        .unwrap();
        if need < peak || ratio > 1.5 {
            failures.push(format!(
                "{name}: need {need}, peak {peak}, ratio {ratio:.2}"
            ));
        }
    }
    println!("{table}");
    assert!(failures.is_empty(), "{}\n{table}", failures.join("\n"));
}
