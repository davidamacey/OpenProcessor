//! The motion clip a library keeps carries no place, against the real ExifTool (12.15 or newer), so
//! the test is `#[ignore]`d in the offline suite and run by the sweep:
//!
//! ```text
//! cargo test -p op_media --test motion_clip_real -- --ignored --test-threads=1
//! ```
//!
//! A phone writes the position into the clip's own atoms: `UserData:GPSCoordinates` (the `\u{a9}xyz`
//! atom, Android) and `Keys:GPSCoordinates` (iPhone). The clip below is a recorded fixture with both
//! written by ExifTool, so the file the test starts from really holds a place.

use std::path::Path;

use op_config::Env;
use op_media::exiftool::{ExifToolPool, ExifToolSettings};
use op_media::motion_photo::without_location;

const FIXTURE: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/fixtures/tracks/avc_portrait.mov"
);

/// Latitude and longitude as the QuickTime atoms take them.
const POSITION: &str = "48.123456 -122.987654";

async fn real_pool() -> ExifToolPool {
    let settings = ExifToolSettings::from_env(&Env::from_process()).expect("settings");
    ExifToolPool::start(settings)
        .await
        .expect("a real exiftool starts")
}

async fn places_in(pool: &ExifToolPool, file: &Path) -> Vec<String> {
    let tags = pool.read(file, &["Location:all"]).await.expect("read");
    tags.keys()
        .filter(|k| *k != "SourceFile")
        .cloned()
        .collect()
}

#[tokio::test]
#[ignore = "needs a real ExifTool; run by the sweep"]
async fn a_clip_that_carries_the_camera_position_is_kept_without_it() {
    let pool = real_pool().await;
    let dir = tempfile::tempdir().expect("dir");
    let located = dir.path().join("located.mov");
    let assignments =
        ["UserData", "Keys"].map(|group| format!("-{group}:GPSCoordinates={POSITION}"));
    pool.write_copy(Path::new(FIXTURE), &located, &assignments)
        .await
        .expect("a clip that carries a position");
    assert!(
        !places_in(&pool, &located).await.is_empty(),
        "the test clip holds no place, so it proves nothing"
    );

    let scratch = dir.path().join("scratch");
    std::fs::create_dir(&scratch).expect("scratch");
    let clip = std::fs::read(&located).expect("clip");
    let kept = without_location(&pool, &scratch, &clip)
        .await
        .expect("the pool answers")
        .expect("ExifTool can remove the place from this clip");
    let kept_file = dir.path().join("kept.mov");
    std::fs::write(&kept_file, &kept).expect("kept");
    assert_eq!(places_in(&pool, &kept_file).await, Vec::<String>::new());
    assert!(kept.starts_with(&clip[..8]), "still the same kind of file");
}

#[tokio::test]
#[ignore = "needs a real ExifTool; run by the sweep"]
async fn a_clip_that_carries_no_place_is_kept_as_it_is() {
    // ExifTool answers a drop on a file with nothing to drop with "copied", not "created": the
    // clips of the Android motion photos of set V hold no place, and 17 of 18 were refused as
    // `location_remains` for it.
    let pool = real_pool().await;
    let dir = tempfile::tempdir().expect("dir");
    assert!(
        places_in(&pool, Path::new(FIXTURE)).await.is_empty(),
        "the fixture holds a place, so it proves nothing"
    );
    let clip = std::fs::read(FIXTURE).expect("clip");
    let kept = without_location(&pool, dir.path(), &clip)
        .await
        .expect("the pool answers")
        .expect("a clip with no place is kept");
    assert!(kept.starts_with(&clip[..8]), "still the same kind of file");
    let kept_file = dir.path().join("kept.mov");
    std::fs::write(&kept_file, &kept).expect("kept");
    assert_eq!(places_in(&pool, &kept_file).await, Vec::<String>::new());
}
