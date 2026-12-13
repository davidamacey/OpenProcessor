//! `export_copy` against the real ExifTool (12.15 or newer, with `setpriv`), so the tests are
//! `#[ignore]`d in the offline suite and run by the sweep:
//!
//! ```text
//! cargo test -p op_media --test export_real -- --ignored --test-threads=1
//! ```
//!
//! A copy is made with the tags and the position of a request, then read back with ExifTool itself
//! (family 1 groups, `-G1`) and compared with what was sent. The source is compared byte for byte
//! before and after.

use std::path::{Path, PathBuf};

use base64::Engine;
use op_config::Env;
use op_media::exiftool::{ExifToolPool, ExifToolSettings};
use op_media::sidecar::TagValues;
use op_media::sidecar::export::{ExportRequest, Position, export_copy};
use op_media::sidecar::location::{LocationChoice, LocationError};
use serde_json::Value;

/// A 16 by 16 plain JPEG with no metadata: what a burned picture is (no EXIF at all).
const BASE: &str = "/9j/4AAQSkZJRgABAQAAAQABAAD/2wBDAAgGBgcGBQgHBwcJCQgKDBQNDAsLDBkSEw8UHRofHh0aHBwgJC4nICIsIxwcKDcpLDAxNDQ0Hyc5PTgyPC4zNDL/2wBDAQkJCQwLDBgNDRgyIRwhMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjL/wAARCAAQABADASIAAhEBAxEB/8QAHwAAAQUBAQEBAQEAAAAAAAAAAAECAwQFBgcICQoL/8QAtRAAAgEDAwIEAwUFBAQAAAF9AQIDAAQRBRIhMUEGE1FhByJxFDKBkaEII0KxwRVS0fAkM2JyggkKFhcYGRolJicoKSo0NTY3ODk6Q0RFRkdISUpTVFVWV1hZWmNkZWZnaGlqc3R1dnd4eXqDhIWGh4iJipKTlJWWl5iZmqKjpKWmp6ipqrKztLW2t7i5usLDxMXGx8jJytLT1NXW19jZ2uHi4+Tl5ufo6erx8vP09fb3+Pn6/8QAHwEAAwEBAQEBAQEBAQAAAAAAAAECAwQFBgcICQoL/8QAtREAAgECBAQDBAcFBAQAAQJ3AAECAxEEBSExBhJBUQdhcRMiMoEIFEKRobHBCSMzUvAVYnLRChYkNOEl8RcYGRomJygpKjU2Nzg5OkNERUZHSElKU1RVVldYWVpjZGVmZ2hpanN0dXZ3eHl6goOEhYaHiImKkpOUlZaXmJmaoqOkpaanqKmqsrO0tba3uLm6wsPExcbHyMnK0tPU1dbX2Nna4uPk5ebn6Onq8vP09fb3+Pn6/9oADAMBAAIRAxEAPwCOiiivmj7A/9k=";

/// A file of the repository's own fixtures for each format the export writes tags into.
const FORMATS: [(&str, &str); 4] = [
    (
        "jpg",
        "../frame_engine/tests/golden/host/jpeg_exif_orientation_6.jpg",
    ),
    (
        "png",
        "../frame_engine/tests/golden/host/png_exif_orientation_6.png",
    ),
    (
        "tif",
        "../frame_engine/tests/golden/host/tiff_exif_orientation_6.tif",
    ),
    ("heic", "../frame_engine/tests/golden/heic/p3_profile.heic"),
];

async fn real_pool() -> ExifToolPool {
    let settings = ExifToolSettings::from_env(&Env::from_process()).expect("settings");
    ExifToolPool::start(settings)
        .await
        .expect("a real exiftool starts")
}

fn one(tag: &str, value: &str) -> (String, Vec<String>) {
    (tag.to_owned(), vec![value.to_owned()])
}

/// The tags the builder sends for a photo that has everything to say.
fn full_tags() -> TagValues {
    TagValues::from([
        (
            "MWG:Keywords".to_owned(),
            vec!["Travel".to_owned(), "Portugal".to_owned()],
        ),
        one("XMP-lr:HierarchicalSubject", "Travel|Portugal"),
        one("XMP-dc:Title", "Sunset at the pier"),
        one("MWG:Description", "First line\nSecond line"),
        one("XMP-iptcExt:PersonInImage", "Ann Smith"),
        one("XMP-xmp:Rating", "-1"),
        one("ExifIFD:DateTimeOriginal", "2024:05:01 10:00:00"),
        one("ExifIFD:OffsetTimeOriginal", "+02:00"),
        one("XMP-photoshop:DateCreated", "2024:05:01 10:00:00+02:00"),
        one("XMP-dc:Creator", "Bob Smith"),
        one("XMP-dc:Rights", "(c) 2024 Bob Smith"),
        one("XMP-photoshop:Credit", "Bob Smith Photography"),
        one("XMP-xmpRights:UsageTerms", "Not for sale"),
    ])
}

fn keep(tags: TagValues, position: Option<Position>) -> ExportRequest {
    ExportRequest {
        tags,
        position,
        ..ExportRequest::place_only(LocationChoice::Keep)
    }
}

async fn everything(pool: &ExifToolPool, file: &Path) -> serde_json::Map<String, Value> {
    pool.read_everything(file).await.expect("the copy reads")
}

fn burned_source(dir: &Path) -> PathBuf {
    let path = dir.join("full.jpg");
    std::fs::write(
        &path,
        base64::engine::general_purpose::STANDARD
            .decode(BASE)
            .expect("base64"),
    )
    .expect("the burned picture is written");
    path
}

fn fixture(name: &str) -> PathBuf {
    let (_, relative) = FORMATS.iter().find(|(n, _)| *n == name).expect("a format");
    Path::new(env!("CARGO_MANIFEST_DIR")).join(relative)
}

/// A position is stored as degrees, minutes and seconds in rationals, so it reads back to a millionth.
fn assert_near(read: &Value, wanted: f64, what: &str) {
    let got = read.as_f64().expect("a number");
    assert!((got - wanted).abs() < 1e-5, "{what}: {got} is not {wanted}");
}

fn assert_tags_read_back(after: &serde_json::Map<String, Value>, name: &str) {
    assert_eq!(after["XMP-dc:Title"], "Sunset at the pier", "{name}");
    assert_eq!(after["XMP-xmp:Rating"], -1, "{name}: a reject is -1");
    assert_eq!(after["XMP-iptcExt:PersonInImage"], "Ann Smith", "{name}");
    assert_eq!(after["XMP-lr:HierarchicalSubject"], "Travel|Portugal");
    assert_eq!(
        after["XMP-dc:Subject"],
        serde_json::json!(["Travel", "Portugal"]),
        "{name}: keywords"
    );
    assert_eq!(after["XMP-dc:Description"], "First line\nSecond line");
    assert_eq!(after["ExifIFD:DateTimeOriginal"], "2024:05:01 10:00:00");
    assert_eq!(after["ExifIFD:OffsetTimeOriginal"], "+02:00");
    assert_eq!(
        after["XMP-photoshop:DateCreated"],
        "2024:05:01 10:00:00+02:00"
    );
    assert_eq!(after["XMP-dc:Creator"], "Bob Smith");
    assert_eq!(after["XMP-dc:Rights"], "(c) 2024 Bob Smith");
    assert_eq!(after["XMP-photoshop:Credit"], "Bob Smith Photography");
    assert_eq!(after["XMP-xmpRights:UsageTerms"], "Not for sale");
}

#[tokio::test]
#[ignore = "owed to the sweep: needs the real exiftool and setpriv"]
async fn a_keep_copy_of_each_format_reads_back_every_tag_and_the_source_is_unchanged() {
    let pool = real_pool().await;
    let position = Position {
        latitude: -33.865_143,
        longitude: 151.209_9,
        altitude_m: Some(12.5),
    };
    for (name, _) in FORMATS {
        let dir = tempfile::tempdir().unwrap();
        let source = fixture(name);
        let before = std::fs::read(&source).unwrap();
        let out = dir.path().join(format!("keep.{name}"));
        export_copy(&pool, &source, &out, &keep(full_tags(), Some(position)))
            .await
            .unwrap_or_else(|e| panic!("{name}: {e}"));
        let after = everything(&pool, &out).await;
        assert_tags_read_back(&after, name);
        assert_eq!(after["GPS:GPSLatitudeRef"], "S", "{name}");
        assert_near(&after["Composite:GPSLatitude"], -33.865_143, name);
        assert_near(&after["Composite:GPSLongitude"], 151.209_9, name);
        assert_eq!(after["GPS:GPSAltitude"], 12.5, "{name}");
        assert_eq!(
            std::fs::read(&source).unwrap(),
            before,
            "{name}: the original's bytes are unchanged"
        );
    }
}

#[tokio::test]
#[ignore = "owed to the sweep: needs the real exiftool and setpriv"]
async fn the_keywords_reach_iptc_only_where_the_file_already_holds_it() {
    let pool = real_pool().await;
    let dir = tempfile::tempdir().unwrap();
    let plain = burned_source(dir.path());
    let with_iptc = dir.path().join("iptc.jpg");
    pool.write_copy(&plain, &with_iptc, &["-IPTC:City=Lisbon".to_owned()])
        .await
        .unwrap();
    let tags = TagValues::from([(
        "MWG:Keywords".to_owned(),
        vec!["Travel".to_owned(), "Portugal".to_owned()],
    )]);
    let (out_plain, out_iptc) = (dir.path().join("a.jpg"), dir.path().join("b.jpg"));
    export_copy(&pool, &plain, &out_plain, &keep(tags.clone(), None))
        .await
        .unwrap();
    export_copy(&pool, &with_iptc, &out_iptc, &keep(tags, None))
        .await
        .unwrap();
    let (a, b) = (
        everything(&pool, &out_plain).await,
        everything(&pool, &out_iptc).await,
    );
    assert!(
        !a.contains_key("IPTC:Keywords"),
        "no IPTC in a file with none: {a:?}"
    );
    assert!(a.contains_key("XMP-dc:Subject"));
    assert_eq!(
        b["IPTC:Keywords"],
        serde_json::json!(["Travel", "Portugal"])
    );
}

#[tokio::test]
#[ignore = "owed to the sweep: needs the real exiftool and setpriv"]
async fn a_burned_source_gets_the_stored_position_exact_under_keep_and_rounded_under_coarse() {
    let pool = real_pool().await;
    let dir = tempfile::tempdir().unwrap();
    let burned = burned_source(dir.path());
    assert!(
        !everything(&pool, &burned)
            .await
            .keys()
            .any(|k| k.starts_with("GPS:") || k.starts_with("EXIF")),
        "a burned picture holds no EXIF"
    );
    let stored = Position {
        latitude: 48.123_456,
        longitude: -122.987_654,
        altitude_m: Some(30.0),
    };
    let kept = dir.path().join("kept.jpg");
    export_copy(&pool, &burned, &kept, &keep(TagValues::new(), Some(stored)))
        .await
        .unwrap();
    let kept = everything(&pool, &kept).await;
    assert_near(&kept["Composite:GPSLatitude"], 48.123_456, "kept");
    assert_near(&kept["Composite:GPSLongitude"], -122.987_654, "kept");
    let coarse = dir.path().join("coarse.jpg");
    export_copy(
        &pool,
        &burned,
        &coarse,
        &ExportRequest {
            position: Some(stored),
            tags: full_tags(),
            ..ExportRequest::place_only(LocationChoice::Coarse)
        },
    )
    .await
    .unwrap();
    let coarse = everything(&pool, &coarse).await;
    assert_eq!(coarse["GPS:GPSLatitude"], 48.12);
    assert_eq!(coarse["GPS:GPSLongitude"], 122.99);
    assert!(
        !coarse.contains_key("GPS:GPSAltitude"),
        "no altitude when coarse"
    );
    assert_eq!(coarse["XMP-dc:Title"], "Sunset at the pier");
}

#[tokio::test]
#[ignore = "owed to the sweep: needs the real exiftool and setpriv"]
async fn a_drop_copy_takes_tags_and_holds_no_place_and_a_position_or_place_tag_is_refused() {
    let pool = real_pool().await;
    let dir = tempfile::tempdir().unwrap();
    let source = dir.path().join("placed.jpg");
    pool.write_copy(
        &burned_source(dir.path()),
        &source,
        &[
            "-GPS:GPSLatitude=48.1".to_owned(),
            "-GPS:GPSLatitudeRef=N".to_owned(),
            "-GPS:GPSLongitude=122.9".to_owned(),
            "-GPS:GPSLongitudeRef=W".to_owned(),
            "-IPTC:City=Seattle".to_owned(),
        ],
    )
    .await
    .unwrap();
    let out = dir.path().join("drop.jpg");
    export_copy(
        &pool,
        &source,
        &out,
        &ExportRequest {
            tags: full_tags(),
            ..ExportRequest::place_only(LocationChoice::Drop)
        },
    )
    .await
    .unwrap();
    let after = everything(&pool, &out).await;
    assert_tags_read_back(&after, "drop");
    assert!(
        !after
            .keys()
            .any(|k| k.starts_with("GPS:") || k.starts_with("IPTC:City")),
        "{after:?}"
    );
    let refused = ExportRequest {
        position: Some(Position {
            latitude: 48.1,
            longitude: -122.9,
            altitude_m: None,
        }),
        ..ExportRequest::place_only(LocationChoice::Drop)
    };
    let again = dir.path().join("again.jpg");
    assert!(matches!(
        export_copy(&pool, &source, &again, &refused).await,
        Err(LocationError::Refused(_))
    ));
    assert!(!again.exists(), "nothing is written for a refused request");
}

#[tokio::test]
#[ignore = "owed to the sweep: needs the real exiftool and setpriv"]
async fn a_strip_copy_with_a_tag_is_refused_and_none_is_written() {
    let pool = real_pool().await;
    let dir = tempfile::tempdir().unwrap();
    let source = burned_source(dir.path());
    let out = dir.path().join("strip.jpg");
    let request = ExportRequest {
        tags: full_tags(),
        ..ExportRequest::place_only(LocationChoice::Strip)
    };
    assert!(matches!(
        export_copy(&pool, &source, &out, &request).await,
        Err(LocationError::Refused(_))
    ));
    assert!(!out.exists());
}

#[tokio::test]
#[ignore = "owed to the sweep: needs the real exiftool and setpriv"]
async fn a_region_list_is_written_as_one_structure_and_the_pool_still_reads_flattened_tags() {
    let pool = real_pool().await;
    let dir = tempfile::tempdir().unwrap();
    let source = burned_source(dir.path());
    let out = dir.path().join("regions.jpg");
    let regions = "{AppliedToDimensions={W=16,H=16,Unit=pixel},RegionList=[{Name=Ann Smith,Type=Face,Area={X=0.5,Y=0.5,W=0.2,H=0.2,Unit=normalized}}]}";
    export_copy(
        &pool,
        &source,
        &out,
        &keep(
            TagValues::from([one("XMP-mwg-rs:RegionInfo", regions)]),
            None,
        ),
    )
    .await
    .unwrap();
    let after = everything(&pool, &out).await;
    assert_eq!(after["XMP-mwg-rs:RegionName"], "Ann Smith");
    assert_eq!(after["XMP-mwg-rs:RegionType"], "Face");
}

#[tokio::test]
#[ignore = "owed to the sweep: needs the real exiftool and setpriv"]
async fn a_write_through_the_mwg_tags_does_not_change_what_the_next_read_back_sees() {
    let pool = real_pool().await;
    let dir = tempfile::tempdir().unwrap();
    let source = fixture("jpg");
    let tagged = dir.path().join("tagged.jpg");
    let words = TagValues::from([one("MWG:Keywords", "Travel")]);
    export_copy(&pool, &source, &tagged, &keep(words, None))
        .await
        .unwrap();
    // The same pool, the process the first write used would answer this read-back with `MWG:` tags of its
    // own if it were reused: the strip would then be refused for tags the file does not hold.
    let out = dir.path().join("strip.jpg");
    export_copy(
        &pool,
        &source,
        &out,
        &ExportRequest::place_only(LocationChoice::Strip),
    )
    .await
    .expect("a strip copy after an MWG write is not refused");
    let after = everything(&pool, &out).await;
    assert!(!after.keys().any(|k| k.starts_with("MWG:")), "{after:?}");
}
