//! The sidecar writer against the real ExifTool (12.15 or newer, with `setpriv`), so the tests are
//! `#[ignore]`d in the offline suite and run by the sweep:
//!
//! ```text
//! cargo test -p op_media --test sidecar_real -- --ignored --test-threads=1
//! ```
//!
//! The file is read back with `exiftool` itself (the capture reader never reads the exporter's
//! sidecar), through the same pool.

use std::path::Path;

use op_config::Env;
use op_media::exiftool::{ExifToolPool, ExifToolSettings};
use op_media::sidecar::{SidecarError, TagValues, make_xmp};
use serde_json::{Value, json};

async fn real_pool() -> ExifToolPool {
    let settings = ExifToolSettings::from_env(&Env::from_process()).expect("settings");
    ExifToolPool::start(settings)
        .await
        .expect("a real exiftool starts")
}

fn tags(pairs: &[(&str, &[&str])]) -> TagValues {
    pairs
        .iter()
        .map(|(tag, values)| {
            (
                (*tag).to_owned(),
                values.iter().map(|v| (*v).to_owned()).collect(),
            )
        })
        .collect()
}

/// The `XMP-*` and `Composite` rows ExifTool reads back from `bytes` kept as a `.xmp` file.
async fn read_back(
    pool: &ExifToolPool,
    dir: &Path,
    bytes: &[u8],
) -> serde_json::Map<String, Value> {
    let file = dir.join("read-back.xmp");
    std::fs::write(&file, bytes).expect("a scratch file");
    let all = pool
        .read(
            &file,
            &[
                "XMP-dc:all",
                "XMP-exif:all",
                "XMP-photoshop:all",
                "XMP-lr:all",
            ],
        )
        .await
        .expect("exiftool reads the sidecar");
    all.into_iter()
        .filter(|(key, _)| key.starts_with("XMP-") && key != "XMP-x:XMPToolkit")
        .collect()
}

#[tokio::test]
#[ignore = "owed to the sweep: needs the real exiftool and setpriv (the op-server image)"]
async fn a_written_sidecar_holds_the_given_tags_and_no_others() {
    let pool = real_pool().await;
    let scratch = tempfile::tempdir().unwrap();
    let values = tags(&[
        ("XMP-dc:Title", &["Sunset at the pier"]),
        ("XMP-dc:Description", &["Line one\nline two é 日本"]),
        ("XMP-dc:Subject", &["pier", "#sunset", "-dash"]),
        ("XMP-lr:HierarchicalSubject", &["Places|Coast|Pier"]),
        ("XMP-exif:DateTimeOriginal", &["2020:01:02 03:04:05+02:00"]),
        ("XMP-photoshop:DateCreated", &["2020:01:02 03:04:05+02:00"]),
        ("XMP-exif:GPSLatitude", &["48.123456789"]),
        ("XMP-exif:GPSLongitude", &["-122.987654321"]),
        ("XMP-exif:GPSAltitude", &["12.5"]),
        ("XMP-exif:GPSAltitudeRef", &["1"]),
    ]);
    let bytes = make_xmp(&pool, scratch.path(), &values).await.unwrap();
    assert!(bytes.starts_with(b"<?xpacket"));

    let read = read_back(&pool, scratch.path(), &bytes).await;
    let expected = json!({
        "XMP-dc:Title": "Sunset at the pier",
        "XMP-dc:Description": "Line one\nline two é 日本",
        "XMP-dc:Subject": ["pier", "#sunset", "-dash"],
        "XMP-lr:HierarchicalSubject": "Places|Coast|Pier",
        "XMP-exif:DateTimeOriginal": "2020:01:02 03:04:05+02:00",
        "XMP-photoshop:DateCreated": "2020:01:02 03:04:05+02:00",
        "XMP-exif:GPSLatitude": 48.123_456_789,
        "XMP-exif:GPSLongitude": -122.987_654_321,
        "XMP-exif:GPSAltitude": 12.5,
        "XMP-exif:GPSAltitudeRef": 1,
    });
    assert_eq!(Value::Object(read), expected);
}

#[tokio::test]
#[ignore = "owed to the sweep: needs the real exiftool and setpriv (the op-server image)"]
async fn a_bad_tag_or_value_writes_nothing_and_a_second_file_can_follow() {
    let pool = real_pool().await;
    let scratch = tempfile::tempdir().unwrap();
    let bad = tags(&[("EXIF:Orientation", &["1"])]);
    assert!(matches!(
        make_xmp(&pool, scratch.path(), &bad).await,
        Err(SidecarError::TagNotAllowed(_))
    ));
    assert!(!scratch.path().join("sidecar.xmp").exists());
    let ok = tags(&[("XMP-dc:Title", &["after the refusal"])]);
    assert!(make_xmp(&pool, scratch.path(), &ok).await.is_ok());
    // ExifTool never overwrites: the scratch folder is one file's own.
    assert_eq!(
        make_xmp(&pool, scratch.path(), &ok).await,
        Err(SidecarError::ExifTool(
            op_media::exiftool::ExifToolError::NotCreated
        ))
    );
}

#[tokio::test]
#[ignore = "owed to the sweep: needs the real exiftool and setpriv (the op-server image)"]
async fn a_region_list_is_one_structure_whose_names_keep_every_syntax_character() {
    let pool = real_pool().await;
    let scratch = tempfile::tempdir().unwrap();
    // The structure syntax of https://exiftool.org/struct.html#Write: a pipe before each of
    // `| , [ ] { }` (what `structure_value` in `src/domain/sidecar_tags.py` writes).
    let value = "{AppliedToDimensions={W=4000,H=3000,Unit=pixel},RegionList=[\
        {Area={X=0.25,Y=0.3,W=0.1,H=0.2,Unit=normalized},Name=Ann|, B|] C|} D|| E|{ |[F,Type=Face},\
        {Area={X=0.75,Y=0.3,W=0.1,H=0.2,Unit=normalized},Name=Bob,Type=Face}]}";
    let values = tags(&[("XMP-mwg-rs:RegionInfo", &[value])]);
    let bytes = make_xmp(&pool, scratch.path(), &values).await.unwrap();
    let file = scratch.path().join("regions.xmp");
    std::fs::write(&file, &bytes).unwrap();
    let read = pool
        .read_structured(&file, &["XMP-mwg-rs:RegionInfo"])
        .await
        .unwrap();
    let list = &read["XMP-mwg-rs:RegionInfo"]["RegionList"];
    assert_eq!(list[0]["Name"], json!("Ann, B] C} D| E{ [F"));
    assert_eq!(list[1]["Name"], json!("Bob"));
    assert_eq!(list[1]["Area"]["X"], json!(0.75));
    // and the capture reader gets both names back, each with its own area, and the stored size
    let capture = op_media::capture::read_capture_file(&pool, &file)
        .await
        .unwrap()
        .unwrap();
    let got: Vec<(&str, f64)> = capture
        .face_regions
        .iter()
        .map(|r| (r.name.as_str(), r.x))
        .collect();
    assert_eq!(got, [("Ann, B] C} D| E{ [F", 0.25), ("Bob", 0.75)]);
    assert_eq!(capture.face_regions[0].applied, Some((4000, 3000)));
}
