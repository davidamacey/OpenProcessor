//! `POST /internal/photo-path/v1/tracks`: the streams and the embedded track of real fixture
//! videos (`engine/crates/op_media/tests/fixtures/tracks`) read by the real ExifTool, the one-key rule,
//! the item errors, and that the call never touches the capture pool.

use std::fs;
use std::path::{Path, PathBuf};

use http::StatusCode;
use op_api::photo_path;
use op_api::state::AppState;
use serde_json::Value;

use crate::photo_fingerprint::{Store, call, results};
use crate::support::{bounded, start_both, start_front_with};

const CALL: &str = "/internal/photo-path/v1/tracks";

fn fixture(name: &str) -> Vec<u8> {
    let path: PathBuf = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../op_media/tests/fixtures/tracks")
        .join(name);
    fs::read(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

fn kind(entry: &Value) -> &str {
    entry["error"]["kind"]
        .as_str()
        .unwrap_or_else(|| panic!("{entry}"))
}

#[tokio::test]
async fn an_embedded_track_and_the_streams_come_back_for_a_source_video() {
    bounded("tracks_documents", async {
        let store = Store::new(&[]);
        let gps = store.source("trip/gopro.mp4", &fixture("gpmf_1hz.mp4"));
        let (_public, internal) = start_both(store.settings.clone()).await;
        let got = results(&call(&internal, CALL, std::slice::from_ref(&gps)).await);
        assert_eq!(got[0]["key"], gps.as_str());
        let tracks = &got[0]["tracks"];
        assert_eq!(tracks["has_track"], true, "{tracks}");
        let points = tracks["segments"][0]["points"].as_array().unwrap();
        assert_eq!(tracks["segments"].as_array().unwrap().len(), 1);
        assert_eq!(points.len(), 6);
        assert_eq!(points[0]["t_utc"], "2023-10-10T12:00:00.000Z");
        assert_eq!(points[0]["t_media_s"], 0.0);
        assert_eq!(points[5]["t_media_s"], 5.0);
        assert_eq!(points[0]["lat"], 48.0);
        assert!(tracks["streams"]["video"].is_null());

        let clip = store.landing("hlg.mp4", &fixture("hevc_hlg.mp4"));
        let got = results(&call(&internal, CALL, &[clip]).await);
        let tracks = &got[0]["tracks"];
        assert_eq!(tracks["has_track"], false);
        assert_eq!(tracks["segments"].as_array().unwrap().len(), 0);
        let streams = &tracks["streams"];
        assert_eq!(streams["container"], "mp4");
        assert_eq!(streams["video"]["codec_string"], "hvc1.2.4.L30.90");
        assert_eq!(streams["video"]["transfer"], "hlg");
        assert_eq!(streams["audio"]["codec_string"], "mp4a.40.2");
        assert_eq!(streams["rotation_deg"], 0);
        assert_eq!(streams["width"], 64);
    })
    .await;
}

/// The clip of a motion photo is kept as `projects/<project>/derived/thumbs/<image id>/motion.mp4`,
/// and its stream facts are read from that key: with a bad key there, no motion photo ever played.
#[tokio::test]
async fn the_streams_of_a_kept_motion_clip_come_back_for_its_derived_key() {
    bounded("tracks_derived_clip", async {
        let store = Store::new(&[]);
        let clip = store.derived(&"a".repeat(32), "motion.mp4", &fixture("hevc_hlg.mp4"));
        let (_public, internal) = start_both(store.settings.clone()).await;
        let got = results(&call(&internal, CALL, std::slice::from_ref(&clip)).await);
        assert_eq!(got[0]["key"], clip.as_str(), "{}", got[0]);
        let streams = &got[0]["tracks"]["streams"];
        assert_eq!(
            streams["video"]["codec_string"], "hvc1.2.4.L30.90",
            "{}",
            got[0]
        );
        let gone = format!("projects/12/derived/thumbs/{}/motion.mp4", "b".repeat(32));
        let missing = results(&call(&internal, CALL, &[gone]).await);
        assert_eq!(kind(&missing[0]), "not_found");
    })
    .await;
}

#[tokio::test]
async fn one_key_per_call_a_bad_key_and_a_missing_file_are_the_errors_of_the_item() {
    bounded("tracks_errors", async {
        let store = Store::new(&[]);
        let (_public, internal) = start_both(store.settings.clone()).await;
        let two = ["landing/12/a.mp4".to_owned(), "landing/12/b.mp4".to_owned()];
        assert_eq!(
            call(&internal, CALL, &two).await.status,
            StatusCode::UNPROCESSABLE_ENTITY
        );
        let bad = results(&call(&internal, CALL, &["landing/12/../x".to_owned()]).await);
        assert_eq!(kind(&bad[0]), "bad_key");
        assert_eq!(bad[0]["key"], "landing/12/../x");
        let missing = results(&call(&internal, CALL, &["landing/12/none.mp4".to_owned()]).await);
        assert_eq!(kind(&missing[0]), "not_found");
    })
    .await;
}

#[tokio::test]
async fn a_file_that_is_not_a_video_has_no_streams_and_no_track() {
    bounded("tracks_unreadable", async {
        let store = Store::new(&[]);
        let junk = store.landing("junk.mp4", b"not a video at all");
        let (_public, internal) = start_both(store.settings.clone()).await;
        let got = results(&call(&internal, CALL, &[junk]).await);
        // ExifTool reports an unknown file type as a warning and still answers the file's own
        // tags: no streams, no track, no error.
        assert_eq!(got[0]["tracks"]["has_track"], false, "{}", got[0]);
        assert!(got[0]["tracks"]["streams"]["video"].is_null());
    })
    .await;
}

#[tokio::test]
async fn the_call_reads_through_its_own_pool_and_never_the_capture_pool() {
    bounded("tracks_own_pool", async {
        let store = Store::new(&[]);
        let state = AppState::new(&store.settings).await.unwrap();
        state.exiftool.close().await;
        let front =
            start_front_with(store.settings.clone(), Some(photo_path::router(&state))).await;
        let key = store.source("gopro.mp4", &fixture("gpmf_1hz.mp4"));
        let got = results(&call(&front, CALL, &[key]).await);
        assert_eq!(got[0]["tracks"]["has_track"], true, "{}", got[0]);
        assert_ne!(
            state.tracks_pool.pool_size(),
            0,
            "the tracks pool is its own, one process by default"
        );
        assert_eq!(state.tracks_pool.pool_size(), 1);
    })
    .await;
}
