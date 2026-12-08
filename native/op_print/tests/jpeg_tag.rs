//! `tag-jpeg` on the three COCO crops: the scan bytes are untouched, the sRGB profile and the 300 ppi density
//! are added, and every refusal answers its code and writes nothing.

use std::fs;
use std::os::unix::fs::symlink;
use std::path::{Path, PathBuf};

use bytes::Bytes;
use img_parts::ImageICC;
use img_parts::jpeg::{Jpeg, markers};
use op_print::jpeg_tag::{PPI, PROFILE_FILE, TagList, tag_bytes, tag_files};
use op_print::report::ErrorCode;

const CROPS: [&str; 3] = ["crop_landscape.jpg", "crop_portrait.jpg", "crop_square.jpg"];

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

fn crop(name: &str) -> Vec<u8> {
    fs::read(root().join("tests/fixtures").join(name)).expect("a fixture crop")
}

fn profile() -> Bytes {
    Bytes::from(fs::read(root().join("assets/profiles").join(PROFILE_FILE)).expect("the profile"))
}

/// The bytes from the SOS marker on, found by walking the segments of the file by their lengths (not by
/// img-parts), so the check does not trust the code it checks.
fn scan_of(file: &[u8]) -> &[u8] {
    assert_eq!(&file[..2], &[0xFF, 0xD8], "SOI");
    let mut at = 2;
    loop {
        assert_eq!(file[at], 0xFF, "a marker at {at}");
        if file[at + 1] == markers::SOS {
            return &file[at..];
        }
        at += 2 + usize::from(u16::from_be_bytes([file[at + 2], file[at + 3]]));
    }
}

fn jfif_of(file: &[u8]) -> (u8, u16, u16) {
    let jpeg = Jpeg::from_bytes(Bytes::copy_from_slice(file)).expect("a JPEG");
    let segment = jpeg
        .segments()
        .iter()
        .find(|s| s.marker() == markers::APP0 && s.contents().starts_with(b"JFIF\0"))
        .expect("a JFIF segment");
    let c = segment.contents();
    (
        c[7],
        u16::from_be_bytes([c[8], c[9]]),
        u16::from_be_bytes([c[10], c[11]]),
    )
}

#[test]
fn the_scan_is_byte_equal_and_the_profile_and_density_are_added() {
    for name in CROPS {
        let input = crop(name);
        let tagged = tag_bytes(Bytes::from(input.clone()), &profile()).expect("a tagged file");
        assert_eq!(scan_of(&tagged), scan_of(&input), "{name}: the scan");
        let read = Jpeg::from_bytes(Bytes::from(tagged.clone())).expect("a JPEG");
        assert_eq!(read.icc_profile(), Some(profile()), "{name}: the profile");
        assert_eq!(
            jfif_of(&tagged),
            (1, PPI, PPI),
            "{name}: dots per inch, 300"
        );
    }
}

#[test]
fn a_file_without_a_jfif_segment_gets_one_before_the_rest() {
    let mut jpeg = Jpeg::from_bytes(Bytes::from(crop(CROPS[0]))).expect("a JPEG");
    jpeg.remove_segments_by_marker(markers::APP0);
    let bare = jpeg.encoder().bytes();
    assert!(
        Jpeg::from_bytes(bare.clone())
            .expect("a JPEG")
            .segment_by_marker(markers::APP0)
            .is_none()
    );
    let tagged = tag_bytes(bare.clone(), &profile()).expect("a tagged file");
    assert_eq!(jfif_of(&tagged), (1, PPI, PPI));
    assert_eq!(&tagged[2..4], &[0xFF, markers::APP0], "JFIF follows SOI");
    assert_eq!(scan_of(&tagged), scan_of(&bare));
}

#[test]
fn another_profile_is_replaced_not_added_to() {
    let mut jpeg = Jpeg::from_bytes(Bytes::from(crop(CROPS[1]))).expect("a JPEG");
    jpeg.set_icc_profile(Some(Bytes::from_static(b"not the profile we want")));
    let tagged = tag_bytes(jpeg.encoder().bytes(), &profile()).expect("a tagged file");
    let read = Jpeg::from_bytes(Bytes::from(tagged)).expect("a JPEG");
    assert_eq!(read.icc_profile(), Some(profile()));
}

#[test]
fn a_thumbnail_and_the_version_of_an_existing_jfif_segment_are_kept() {
    let mut jpeg = Jpeg::from_bytes(Bytes::from(crop(CROPS[2]))).expect("a JPEG");
    jpeg.remove_segments_by_marker(markers::APP0);
    let mut contents = b"JFIF\0\x01\x02\x00\x00\x48\x00\x48".to_vec();
    contents.extend_from_slice(&[1, 1, 7, 8, 9]);
    jpeg.segments_mut().insert(
        0,
        img_parts::jpeg::JpegSegment::new_with_contents(markers::APP0, Bytes::from(contents)),
    );
    let tagged = tag_bytes(jpeg.encoder().bytes(), &profile()).expect("a tagged file");
    let read = Jpeg::from_bytes(Bytes::from(tagged)).expect("a JPEG");
    let segment = read
        .segment_by_marker(markers::APP0)
        .expect("a JFIF segment");
    assert_eq!(
        segment.contents().as_ref(),
        b"JFIF\0\x01\x02\x01\x01\x2c\x01\x2c\x01\x01\x07\x08\x09"
    );
}

#[test]
fn a_file_that_is_not_a_jpeg_is_image_invalid() {
    let err = tag_bytes(Bytes::from_static(b"GIF89a not a jpeg"), &profile()).expect_err("refused");
    assert_eq!(err.code(), ErrorCode::ImageInvalid);
    let err = tag_bytes(Bytes::from(crop(CROPS[0])[..200].to_vec()), &profile())
        .expect_err("a truncated file is refused");
    assert_eq!(err.code(), ErrorCode::ImageInvalid);
}

struct Folders {
    _dir: tempfile::TempDir,
    input: PathBuf,
    output: PathBuf,
}

fn folders() -> Folders {
    let dir = tempfile::tempdir().expect("a temp dir");
    let input = dir.path().join("in");
    let output = dir.path().join("out");
    fs::create_dir_all(&input).expect("input");
    fs::create_dir_all(&output).expect("output");
    for name in CROPS {
        fs::write(input.join(name), crop(name)).expect("a crop");
    }
    Folders {
        _dir: dir,
        input,
        output,
    }
}

fn list(files: &[&str]) -> TagList {
    let json = serde_json::json!({"version": 1, "files": files}).to_string();
    TagList::from_json(json.as_bytes()).expect("a valid list")
}

fn profiles() -> PathBuf {
    root().join("assets/profiles")
}

fn written(dir: &Path) -> Vec<String> {
    let mut names: Vec<String> = fs::read_dir(dir)
        .expect("a folder")
        .map(|e| {
            e.expect("an entry")
                .file_name()
                .to_string_lossy()
                .into_owned()
        })
        .collect();
    names.sort();
    names
}

#[test]
fn every_listed_file_is_written_under_its_name_and_reported() {
    let f = folders();
    let report = tag_files(&list(&CROPS), &f.input, &profiles(), &f.output).expect("tagged");
    assert_eq!(written(&f.output), CROPS);
    for (entry, name) in report.files.iter().zip(CROPS) {
        let input = fs::read(f.input.join(name)).expect("input");
        let output = fs::read(f.output.join(name)).expect("output");
        assert_eq!(entry.file, name);
        assert_eq!(entry.bytes_in, input.len() as u64);
        assert_eq!(entry.bytes_out, output.len() as u64);
        assert_eq!(scan_of(&output), scan_of(&input));
    }
    assert!(
        report
            .to_json()
            .expect("json")
            .starts_with(r#"{"files":[{"file":"crop_landscape.jpg""#)
    );
}

fn refused(files: &[&str], prepare: impl FnOnce(&Folders)) -> (ErrorCode, Vec<String>) {
    let f = folders();
    prepare(&f);
    let err = tag_files(&list(files), &f.input, &profiles(), &f.output).expect_err("refused");
    (err.code(), written(&f.output))
}

#[test]
fn a_missing_file_is_image_missing_and_nothing_is_written() {
    let (code, out) = refused(&["crop_square.jpg", "nope.jpg"], |_| {});
    assert_eq!(code, ErrorCode::ImageMissing);
    assert!(
        out.is_empty(),
        "nothing is written before every file is known"
    );
}

#[test]
fn a_file_that_is_not_a_jpeg_names_itself() {
    let f = folders();
    fs::write(f.input.join("note.txt"), b"hello").expect("a text file");
    let err =
        tag_files(&list(&["note.txt"]), &f.input, &profiles(), &f.output).expect_err("refused");
    assert_eq!(err.code(), ErrorCode::ImageInvalid);
    assert_eq!(err.file_name(), Some("note.txt"));
}

#[test]
fn a_link_out_of_the_input_folder_is_bad_path() {
    let (code, out) = refused(&["escape.jpg"], |f| {
        let outside = f.input.parent().expect("parent").join("outside.jpg");
        fs::write(&outside, crop(CROPS[0])).expect("a file outside");
        symlink(&outside, f.input.join("escape.jpg")).expect("a link");
    });
    assert_eq!(code, ErrorCode::BadPath);
    assert!(out.is_empty());
}

#[test]
fn the_list_refuses_traversal_absolute_nested_and_repeated_names() {
    for bad in [
        vec!["../x.jpg"],
        vec!["/etc/passwd"],
        vec!["sub/x.jpg"],
        vec![""],
        vec!["a.jpg", "a.jpg"],
    ] {
        let json = serde_json::json!({"version": 1, "files": bad}).to_string();
        let err = TagList::from_json(json.as_bytes()).expect_err("refused");
        assert_eq!(err.code(), ErrorCode::BadPath, "{bad:?}");
    }
}

#[test]
fn the_list_refuses_another_shape_another_version_and_too_many_files() {
    let err = TagList::from_json(br#"{"version": 1, "files": [], "extra": 1}"#).expect_err("shape");
    assert_eq!(err.code(), ErrorCode::BadDocument);
    let err = TagList::from_json(br#"{"version": 2, "files": []}"#).expect_err("version");
    assert_eq!(err.code(), ErrorCode::UnsupportedVersion);
    let names: Vec<String> = (0..4_001).map(|n| format!("{n}.jpg")).collect();
    let json = serde_json::json!({"version": 1, "files": names}).to_string();
    let err = TagList::from_json(json.as_bytes()).expect_err("count");
    assert_eq!(err.code(), ErrorCode::LimitImages);
}

#[test]
fn the_output_folder_may_not_be_the_input_folder() {
    let f = folders();
    let err = tag_files(&list(&CROPS), &f.input, &profiles(), &f.input).expect_err("refused");
    assert_eq!(err.code(), ErrorCode::BadPath);
}

#[test]
fn a_missing_or_wrong_profile_is_profile_missing() {
    let f = folders();
    let none = f.input.parent().expect("parent").join("no-profiles");
    fs::create_dir_all(&none).expect("folder");
    let err = tag_files(&list(&CROPS), &f.input, &none, &f.output).expect_err("missing");
    assert_eq!(err.code(), ErrorCode::ProfileMissing);
    fs::write(none.join(PROFILE_FILE), b"not a profile").expect("a bad profile");
    let err = tag_files(&list(&CROPS), &f.input, &none, &f.output).expect_err("wrong");
    assert_eq!(err.code(), ErrorCode::ProfileMissing);
    assert!(written(&f.output).is_empty());
}
