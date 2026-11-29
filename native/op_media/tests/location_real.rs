//! The location rewrite against the real ExifTool (12.15 or newer, with `setpriv`), so the tests
//! are `#[ignore]`d in the offline suite and run by the sweep:
//!
//! ```text
//! cargo test -p op_media --test location_real -- --ignored --test-threads=1
//! ```
//!
//! A JPEG that carries every group the zip export removes is made with `write_copy`, rewritten
//! with `rewrite_copy`, and read back with ExifTool itself (family 1 groups, `-G1`).

use std::path::Path;

use base64::Engine;
use op_config::Env;
use op_media::exiftool::{ExifToolPool, ExifToolSettings};
use op_media::sidecar::location::{LocationChoice, rewrite_copy};

/// A 16 by 16 plain JPEG with no metadata.
const BASE: &str = "/9j/4AAQSkZJRgABAQAAAQABAAD/2wBDAAgGBgcGBQgHBwcJCQgKDBQNDAsLDBkSEw8UHRofHh0aHBwgJC4nICIsIxwcKDcpLDAxNDQ0Hyc5PTgyPC4zNDL/2wBDAQkJCQwLDBgNDRgyIRwhMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjL/wAARCAAQABADASIAAhEBAxEB/8QAHwAAAQUBAQEBAQEAAAAAAAAAAAECAwQFBgcICQoL/8QAtRAAAgEDAwIEAwUFBAQAAAF9AQIDAAQRBRIhMUEGE1FhByJxFDKBkaEII0KxwRVS0fAkM2JyggkKFhcYGRolJicoKSo0NTY3ODk6Q0RFRkdISUpTVFVWV1hZWmNkZWZnaGlqc3R1dnd4eXqDhIWGh4iJipKTlJWWl5iZmqKjpKWmp6ipqrKztLW2t7i5usLDxMXGx8jJytLT1NXW19jZ2uHi4+Tl5ufo6erx8vP09fb3+Pn6/8QAHwEAAwEBAQEBAQEBAQAAAAAAAAECAwQFBgcICQoL/8QAtREAAgECBAQDBAcFBAQAAQJ3AAECAxEEBSExBhJBUQdhcRMiMoEIFEKRobHBCSMzUvAVYnLRChYkNOEl8RcYGRomJygpKjU2Nzg5OkNERUZHSElKU1RVVldYWVpjZGVmZ2hpanN0dXZ3eHl6goOEhYaHiImKkpOUlZaXmJmaoqOkpaanqKmqsrO0tba3uLm6wsPExcbHyMnK0tPU1dbX2Nna4uPk5ebn6Onq8vP09fb3+Pn6/9oADAMBAAIRAxEAPwCOiiivmj7A/9k=";

const FULL: [&str; 17] = [
    "-GPS:GPSLatitude=48.123456",
    "-GPS:GPSLatitudeRef=N",
    "-GPS:GPSLongitude=122.987654",
    "-GPS:GPSLongitudeRef=W",
    "-GPS:GPSAltitude=12.5",
    "-XMP-exif:GPSLatitude=48,7.40736N",
    "-XMP-exif:GPSLongitude=122,59.25924W",
    "-XMP-iptcCore:Location=Pier",
    "-XMP-iptcExt:LocationShown={Sublocation=Pier,City=Seattle}",
    "-XMP-iptcExt:LocationCreated={Sublocation=Pier2}",
    "-XMP-photoshop:City=Seattle",
    "-XMP-photoshop:State=WA",
    "-XMP-photoshop:Country=USA",
    "-IPTC:City=Seattle",
    "-IPTC:Sub-location=Pier",
    "-IPTC:Province-State=WA",
    "-IPTC:Country-PrimaryLocationName=USA",
];

async fn real_pool() -> ExifToolPool {
    let settings = ExifToolSettings::from_env(&Env::from_process()).expect("settings");
    ExifToolPool::start(settings)
        .await
        .expect("a real exiftool starts")
}

async fn full_file(pool: &ExifToolPool, dir: &Path) -> std::path::PathBuf {
    let base = dir.join("base.jpg");
    let bytes = base64::engine::general_purpose::STANDARD
        .decode(BASE)
        .expect("base64");
    std::fs::write(&base, bytes).expect("base");
    let full = dir.join("full.jpg");
    let assignments: Vec<String> = FULL.iter().map(|a| (*a).to_owned()).collect();
    pool.write_copy(&base, &full, &assignments)
        .await
        .expect("a file that carries every group");
    full
}

async fn tags_of(pool: &ExifToolPool, file: &Path) -> serde_json::Map<String, serde_json::Value> {
    pool.read(
        file,
        &[
            "GPS:all",
            "XMP-exif:GPS*",
            "XMP-iptcCore:all",
            "XMP-iptcExt:all",
            "XMP-photoshop:all",
            "IPTC:all",
        ],
    )
    .await
    .expect("exiftool reads the copy")
}

#[tokio::test]
#[ignore = "owed to the sweep: needs the real exiftool and setpriv"]
async fn a_drop_copy_holds_no_tag_of_any_group_that_locates_a_photo() {
    let pool = real_pool().await;
    let dir = tempfile::tempdir().unwrap();
    let full = full_file(&pool, dir.path()).await;
    assert!(
        tags_of(&pool, &full).await.len() > 10,
        "the source carries them"
    );
    let out = dir.path().join("drop.jpg");
    rewrite_copy(&pool, &full, &out, LocationChoice::Drop)
        .await
        .unwrap();
    let left: Vec<String> = tags_of(&pool, &out)
        .await
        .into_iter()
        .map(|(k, _)| k)
        .filter(|k| k != "SourceFile")
        .collect();
    assert!(left.is_empty(), "left after a drop: {left:?}");
    assert!(
        tags_of(&pool, &full).await.len() > 10,
        "the source is not changed"
    );
}

#[tokio::test]
#[ignore = "owed to the sweep: needs the real exiftool and setpriv"]
async fn a_coarse_copy_keeps_the_city_and_rounds_the_position() {
    let pool = real_pool().await;
    let dir = tempfile::tempdir().unwrap();
    let full = full_file(&pool, dir.path()).await;
    let out = dir.path().join("coarse.jpg");
    rewrite_copy(&pool, &full, &out, LocationChoice::Coarse)
        .await
        .unwrap();
    let tags = tags_of(&pool, &out).await;
    assert_eq!(tags["IPTC:City"], "Seattle");
    assert_eq!(tags["XMP-photoshop:City"], "Seattle");
    assert!(!tags.contains_key("IPTC:Sub-location"));
    assert!(!tags.contains_key("XMP-iptcCore:Location"));
    assert!(!tags.contains_key("XMP-iptcExt:LocationShownSublocation"));
    assert!(!tags.contains_key("XMP-exif:GPSLatitude"));
    assert!(!tags.contains_key("GPS:GPSAltitude"));
    assert_eq!(tags["GPS:GPSLatitude"], 48.12);
    assert_eq!(tags["GPS:GPSLongitude"], 122.99);
}

/// A tag of the `Location` group that no hand-written list of ours names: the content location of IPTC.
#[tokio::test]
#[ignore = "owed to the sweep: needs the real exiftool and setpriv"]
async fn a_drop_copy_loses_a_location_tag_no_list_of_ours_names() {
    let pool = real_pool().await;
    let dir = tempfile::tempdir().unwrap();
    let full = full_file(&pool, dir.path()).await;
    let more = dir.path().join("more.jpg");
    pool.write_copy(
        &full,
        &more,
        &[
            "-IPTC:ContentLocationName=Lake".to_owned(),
            "-IPTC:ContentLocationCode=USA".to_owned(),
        ],
    )
    .await
    .unwrap();
    let out = dir.path().join("drop.jpg");
    rewrite_copy(&pool, &more, &out, LocationChoice::Drop)
        .await
        .unwrap();
    let left = pool.read(&out, &["Location:all"]).await.unwrap();
    assert!(
        left.keys().all(|k| k == "SourceFile"),
        "left after a drop: {left:?}"
    );
}
