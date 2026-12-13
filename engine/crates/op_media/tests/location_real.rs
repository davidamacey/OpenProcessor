//! The location rewrite against the real ExifTool (12.15 or newer, with `setpriv`), so the tests
//! are `#[ignore]`d in the offline suite and run by the sweep:
//!
//! ```text
//! cargo test -p op_media --test location_real -- --ignored --test-threads=1
//! ```
//!
//! A JPEG that carries every group the zip export removes is made with `write_copy`, rewritten
//! with `export_copy`, and read back with ExifTool itself (family 1 groups, `-G1`).

use std::path::Path;

use base64::Engine;
use op_config::Env;
use op_media::exiftool::{ExifToolPool, ExifToolSettings};
use op_media::sidecar::allow_list::{Served, leftovers};
use op_media::sidecar::export::{ExportRequest, export_copy};
use op_media::sidecar::location::{LocationChoice, LocationError};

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
    export_copy(
        &pool,
        &full,
        &out,
        &ExportRequest::place_only(LocationChoice::Drop),
    )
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
    export_copy(
        &pool,
        &full,
        &out,
        &ExportRequest::place_only(LocationChoice::Coarse),
    )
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
    export_copy(
        &pool,
        &more,
        &out,
        &ExportRequest::place_only(LocationChoice::Drop),
    )
    .await
    .unwrap();
    let left = pool.read(&out, &["Location:all"]).await.unwrap();
    assert!(
        left.keys().all(|k| k == "SourceFile"),
        "left after a drop: {left:?}"
    );
}

// --- the allow-list copies: `strip`, and `coarse` and `drop` for a share ---------------------------

/// A file of the repository's own fixtures for each format a share may hold.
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

const PROFILE: &str = "../../../tests/fixtures/icc/DisplayP3-v4.icc";

/// What a photo of a library may hold that a visitor must not get: names, keywords, a serial number,
/// a description, face regions, an embedded preview, and what a visitor may get: time, camera, lens.
fn rich_assignments(dir: &Path) -> Vec<String> {
    let thumb = dir.join("thumb.jpg");
    std::fs::write(
        &thumb,
        base64::engine::general_purpose::STANDARD
            .decode(BASE)
            .expect("base64"),
    )
    .expect("the thumbnail is written");
    let mut out: Vec<String> = FULL.iter().map(|a| (*a).to_owned()).collect();
    out.extend(
        [
            "-IFD0:Orientation=6",
            "-IFD0:Make=Canon",
            "-IFD0:Model=R5",
            "-IFD0:Artist=Bob Smith",
            "-IFD0:XPAuthor=Bob Smith",
            "-IFD0:Copyright=Bob 2024",
            "-IFD0:ImageDescription=The wedding",
            "-ExifIFD:DateTimeOriginal=2024:05:01 10:00:00",
            "-ExifIFD:CreateDate=2024:05:01 10:00:00",
            "-ExifIFD:ExposureTime=0.01",
            "-ExifIFD:FNumber=2.8",
            "-ExifIFD:ISO=200",
            "-ExifIFD:LensModel=RF50mm",
            "-ExifIFD:SerialNumber=1234567",
            "-ExifIFD:LensSerialNumber=7654321",
            "-ExifIFD:OwnerName=Bob Smith",
            "-ExifIFD:UserComment=a private note",
            "-IPTC:Keywords=secret",
            "-IPTC:Caption-Abstract=hello",
            "-XMP-dc:Description=hello",
            "-XMP-dc:Subject=wedding",
            "-XMP-dc:Creator=Bob Smith",
            "-XMP-mwg-rs:RegionInfo={AppliedToDimensions={W=16,H=16,Unit=pixel},RegionList=[{Name=Bob,Type=Face,Area={X=0.5,Y=0.5,W=0.2,H=0.2,Unit=normalized}}]}",
        ]
        .map(str::to_owned),
    );
    out.push(format!("-ThumbnailImage<={}", thumb.display()));
    out
}

async fn rich_file(
    pool: &ExifToolPool,
    dir: &Path,
    name: &str,
    fixture: &str,
) -> std::path::PathBuf {
    let source = Path::new(env!("CARGO_MANIFEST_DIR")).join(fixture);
    let rich = dir.join(format!("rich.{name}"));
    let mut assignments = rich_assignments(dir);
    if name != "heic" {
        let profile = Path::new(env!("CARGO_MANIFEST_DIR")).join(PROFILE);
        assignments.push(format!("-icc_profile<={}", profile.display()));
    }
    pool.write_copy(&source, &rich, &assignments)
        .await
        .expect("a file that carries details");
    rich
}

async fn everything(
    pool: &ExifToolPool,
    file: &Path,
) -> serde_json::Map<String, serde_json::Value> {
    pool.read_everything(file).await.expect("the copy reads")
}

#[tokio::test]
#[ignore = "owed to the sweep: needs the real exiftool and setpriv"]
async fn a_strip_copy_of_each_format_holds_nothing_but_the_profile_and_the_orientation() {
    let pool = real_pool().await;
    for (name, fixture) in FORMATS {
        let dir = tempfile::tempdir().unwrap();
        let rich = rich_file(&pool, dir.path(), name, fixture).await;
        let before = everything(&pool, &rich).await;
        assert!(
            before.contains_key("IFD0:Make"),
            "{name}: the source carries details"
        );
        let out = dir.path().join(format!("strip.{name}"));
        export_copy(
            &pool,
            &rich,
            &out,
            &ExportRequest::place_only(LocationChoice::Strip),
        )
        .await
        .unwrap_or_else(|e| panic!("{name}: {e}"));
        let after = everything(&pool, &out).await;
        assert_eq!(
            leftovers(&after, Served::Nothing),
            Vec::<String>::new(),
            "{name}"
        );
        assert_eq!(
            after["IFD0:Orientation"], 6,
            "{name}: the orientation is kept"
        );
        assert!(
            tags_of_every_gps_group(&pool, &out).await.is_empty(),
            "{name}: no GPS tag of any group is left"
        );
        assert_eq!(
            after["Composite:ImageSize"], before["Composite:ImageSize"],
            "{name}: the copy is still a picture of the same size"
        );
        assert!(
            after.keys().any(|k| k.starts_with("ICC_Profile:")),
            "{name}: the colour profile is kept"
        );
        for gone in [
            "IFD0:Make",
            "ExifIFD:SerialNumber",
            "XMP-dc:Description",
            "IPTC:Keywords",
        ] {
            assert!(!after.contains_key(gone), "{name}: {gone}");
        }
        assert!(
            everything(&pool, &rich).await.contains_key("IFD0:Make"),
            "{name}: the source is not changed"
        );
    }
}

#[tokio::test]
#[ignore = "owed to the sweep: needs the real exiftool and setpriv"]
async fn a_share_copy_keeps_only_what_the_choice_serves() {
    let pool = real_pool().await;
    let dir = tempfile::tempdir().unwrap();
    let rich = rich_file(&pool, dir.path(), "jpg", FORMATS[0].1).await;
    for (choice, served) in [
        (LocationChoice::Drop, Served::Taken),
        (LocationChoice::Coarse, Served::TakenWithTown),
    ] {
        let out = dir.path().join(format!("share_{served:?}.jpg"));
        export_copy(&pool, &rich, &out, &ExportRequest::allow_list(choice))
            .await
            .unwrap_or_else(|e| panic!("{choice:?}: {e}"));
        let after = everything(&pool, &out).await;
        assert!(leftovers(&after, served).is_empty(), "{choice:?}");
        for kept in [
            "IFD0:Make",
            "IFD0:Model",
            "ExifIFD:DateTimeOriginal",
            "ExifIFD:LensModel",
            "ExifIFD:ExposureTime",
            "IFD0:Orientation",
        ] {
            assert!(after.contains_key(kept), "{choice:?}: {kept} is served");
        }
        assert!(
            after.keys().any(|k| k.starts_with("ICC_Profile:")),
            "{choice:?}"
        );
        for never in [
            "IFD0:YCbCrPositioning",
            "ExifIFD:ExifVersion",
            "ExifIFD:ComponentsConfiguration",
            "ExifIFD:ColorSpace",
            "ExifIFD:FlashpixVersion",
            "ExifIFD:SerialNumber",
            "ExifIFD:LensSerialNumber",
            "ExifIFD:OwnerName",
            "ExifIFD:UserComment",
            "IFD0:Artist",
            "IFD0:Copyright",
            "IFD0:ImageDescription",
            "IPTC:Keywords",
            "XMP-dc:Description",
            "XMP-dc:Subject",
            "XMP-mwg-rs:RegionName",
            "IFD1:ThumbnailImage",
            "IFD1:ThumbnailOffset",
        ] {
            assert!(!after.contains_key(never), "{choice:?}: {never}");
        }
        assert!(
            !after.keys().any(|k| k.starts_with("XMP-mwg-rs")),
            "{choice:?}: no face region"
        );
    }
    let drop = everything(&pool, &dir.path().join("share_Taken.jpg")).await;
    assert!(
        !drop
            .keys()
            .any(|k| k.starts_with("GPS:") || k.starts_with("IPTC:")),
        "a drop serves no place: {drop:?}"
    );
    let coarse = everything(&pool, &dir.path().join("share_TakenWithTown.jpg")).await;
    assert_eq!(coarse["GPS:GPSLatitude"], 48.12);
    assert_eq!(coarse["GPS:GPSLongitude"], 122.99);
    assert_eq!(coarse["IPTC:City"], "Seattle");
    assert!(!coarse.contains_key("IPTC:Sub-location"));
    assert!(!coarse.contains_key("GPS:GPSAltitude"));
}

#[tokio::test]
#[ignore = "owed to the sweep: needs the real exiftool and setpriv"]
async fn a_strip_that_cannot_remove_a_detail_is_refused_with_the_tag_named() {
    let pool = real_pool().await;
    let dir = tempfile::tempdir().unwrap();
    // ExifTool cannot delete the first directory of a TIFF as a group, and only the descriptive tags
    // this module names are deleted one by one: a tag it does not know of stays, and the read-back
    // refuses the copy instead of sending it as it was.
    let source = Path::new(env!("CARGO_MANIFEST_DIR")).join(FORMATS[2].1);
    let marked = dir.path().join("marked.tif");
    pool.write_copy(
        &source,
        &marked,
        &["-IFD0:TargetPrinter=front-door".to_owned()],
    )
    .await
    .unwrap();
    let out = dir.path().join("strip.tif");
    match export_copy(
        &pool,
        &marked,
        &out,
        &ExportRequest::place_only(LocationChoice::Strip),
    )
    .await
    {
        Err(LocationError::DetailsRemain(tags)) => {
            assert_eq!(tags, ["IFD0:TargetPrinter"]);
        }
        other => panic!("the copy must be refused with its tag named: {other:?}"),
    }
}

/// The JPEG of [`BASE`] with an Adobe APP14 segment (version 100, no flags, colour transform YCbCr) right
/// after the start-of-image marker: the segment ExifTool keeps when it deletes every tag.
fn base_with_adobe_segment() -> Vec<u8> {
    let base = base64::engine::general_purpose::STANDARD
        .decode(BASE)
        .expect("base64");
    let segment = b"\xFF\xEE\x00\x0EAdobe\x00\x64\x00\x00\x00\x00\x01";
    [&base[..2], segment.as_slice(), &base[2..]].concat()
}

#[tokio::test]
#[ignore = "owed to the sweep: needs the real exiftool and setpriv"]
async fn a_strip_copy_of_a_jpeg_with_an_adobe_segment_is_made_and_still_opens() {
    let pool = real_pool().await;
    let dir = tempfile::tempdir().unwrap();
    let plain = dir.path().join("adobe.jpg");
    std::fs::write(&plain, base_with_adobe_segment()).expect("the jpeg is written");
    let full = dir.path().join("adobe-full.jpg");
    let gps: Vec<String> = FULL.iter().map(|a| (*a).to_owned()).collect();
    pool.write_copy(&plain, &full, &gps)
        .await
        .expect("a file that carries a position");
    let before = everything(&pool, &full).await;
    assert!(
        before.contains_key("Adobe:ColorTransform"),
        "the source holds the segment"
    );
    assert!(
        before.contains_key("GPS:GPSLatitude"),
        "the source holds a position"
    );
    let out = dir.path().join("adobe-strip.jpg");
    export_copy(
        &pool,
        &full,
        &out,
        &ExportRequest::allow_list(LocationChoice::Strip),
    )
    .await
    .expect("a strip copy of a file with an Adobe segment is not refused");
    let after = everything(&pool, &out).await;
    assert_eq!(leftovers(&after, Served::Nothing), Vec::<String>::new());
    assert!(tags_of_every_gps_group(&pool, &out).await.is_empty());
    assert_eq!(after["Composite:ImageSize"], before["Composite:ImageSize"]);
}

/// Every tag of ExifTool's `GPS` groups of every family that a read of the file at `file` lists.
async fn tags_of_every_gps_group(pool: &ExifToolPool, file: &Path) -> Vec<String> {
    everything(pool, file)
        .await
        .keys()
        .filter(|k| k.to_ascii_lowercase().contains("gps"))
        .cloned()
        .collect()
}
