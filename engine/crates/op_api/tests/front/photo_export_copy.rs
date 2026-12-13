//! `POST /internal/photo-path/v1/export_copy`: copies made by the real ExifTool of a photo of a source
//! folder and of a burned picture of the project's own outbound copies, tags and position read back with
//! `exiftool` itself, and the rules of the call (a place or a tag where the choice writes none, a name
//! outside the allow-list, a destination outside the exports folder).

use std::fs;
use std::path::Path;

use axum::body::Body;
use http::StatusCode;
use op_api::photo_path;
use op_api::state::AppState;
use op_storage::keys::StorageKey;
use serde_json::{Value, json};

use crate::photo_fingerprint::{Store, results};
use crate::support::{Answer, Front, bounded, request, send, start_front_with};

const CALL: &str = "/internal/photo-path/v1/export_copy";
const EXPORTS: &str = "projects/12/derived/exports";
const BURNED: &str = "projects/12/derived/exports/outbound/abc123/def456/full.jpg";
const FIXTURE: &str = "../frame_engine/tests/golden/host/jpeg_exif_orientation_6.jpg";

async fn post(front: &Front, body: Value) -> Answer {
    send(
        request(front, "POST", CALL)
            .header("content-type", "application/json")
            .body(Body::from(body.to_string()))
            .unwrap(),
    )
    .await
}

async fn front_of(store: &Store) -> (AppState, Front) {
    let state = AppState::new(&store.settings).await.unwrap();
    let front = start_front_with(store.settings.clone(), Some(photo_path::router(&state))).await;
    (state, front)
}

fn photo() -> Vec<u8> {
    fs::read(Path::new(env!("CARGO_MANIFEST_DIR")).join(FIXTURE)).unwrap()
}

fn item(key: &str, destination: &str, location: &str, extra: Value) -> Value {
    let mut body = json!({"key": key, "destination": destination, "location": location});
    body.as_object_mut()
        .unwrap()
        .extend(extra.as_object().unwrap().clone());
    body
}

fn kind(entry: &Value) -> &str {
    entry["error"]["kind"]
        .as_str()
        .unwrap_or_else(|| panic!("{entry}"))
}

/// Every tag `exiftool` reads from the stored copy.
async fn read_back(state: &AppState, destination: &str) -> serde_json::Map<String, Value> {
    let bytes = state
        .derived
        .get(&StorageKey::parse(destination).unwrap())
        .await
        .unwrap();
    let dir = tempfile::tempdir_in(env!("CARGO_TARGET_TMPDIR")).unwrap();
    let file = dir.path().join("read-back.jpg");
    fs::write(&file, &bytes).unwrap();
    state.exiftool.read_everything(&file).await.unwrap()
}

fn tags() -> Value {
    json!({
        "MWG:Keywords": ["Travel", "Portugal"],
        "XMP-dc:Title": "Sunset at the pier",
        "XMP-xmp:Rating": "-1",
        "XMP-iptcExt:PersonInImage": "Ann Smith",
    })
}

fn position() -> Value {
    json!({"latitude": 48.5, "longitude": -122.25, "altitude_m": 12.0})
}

#[tokio::test]
async fn a_copy_of_a_source_photo_carries_the_tags_and_the_position() {
    bounded("export_copy_source", async {
        let store = Store::new(&[]);
        let bytes = photo();
        let key = store.source("trip/a.jpg", &bytes);
        let (state, front) = front_of(&store).await;
        let destination = format!("{EXPORTS}/work/1.copy");
        let body = json!({"project_key": 12, "items": [item(
            &key, &destination, "keep", json!({"tags": tags(), "position": position()}))]});
        let got = results(&post(&front, body).await);
        assert_eq!(got[0]["destination"], destination.as_str(), "{got:?}");
        let after = read_back(&state, &destination).await;
        assert_eq!(after["XMP-dc:Title"], "Sunset at the pier");
        assert_eq!(after["XMP-xmp:Rating"], -1);
        assert_eq!(after["XMP-iptcExt:PersonInImage"], "Ann Smith");
        assert_eq!(after["GPS:GPSLatitude"], 48.5);
        assert_eq!(after["GPS:GPSLongitudeRef"], "W");
    })
    .await;
}

#[tokio::test]
async fn a_burned_picture_of_the_project_is_a_source_and_gets_its_position_from_the_request() {
    bounded("export_copy_burned", async {
        let store = Store::new(&[]);
        let (state, front) = front_of(&store).await;
        let burned = StorageKey::parse(BURNED).unwrap();
        state
            .derived
            .put(&burned, axum::body::Bytes::from(photo()))
            .await
            .unwrap();
        let kept = format!("{EXPORTS}/work/kept.copy");
        let coarse = format!("{EXPORTS}/work/coarse.copy");
        let body = json!({"project_key": 12, "items": [
            item(BURNED, &kept, "keep", json!({"tags": tags(), "position": position()})),
        ]});
        let got = results(&post(&front, body).await);
        assert_eq!(got[0]["destination"], kept.as_str(), "{got:?}");
        let after = read_back(&state, &kept).await;
        assert_eq!(after["XMP-dc:Title"], "Sunset at the pier");
        assert_eq!(after["GPS:GPSLatitude"], 48.5);
        let body = json!({"project_key": 12, "items": [
            item(BURNED, &coarse, "coarse", json!({"tags": tags(), "position": {"latitude": 48.123_456, "longitude": -122.987_654}})),
        ]});
        results(&post(&front, body).await);
        let after = read_back(&state, &coarse).await;
        assert_eq!(after["GPS:GPSLatitude"], 48.12);
    })
    .await;
}

/// The refused items: what the item breaks, the item, and the kind of error the call answers with.
fn refused_items(key: &str) -> Vec<(&'static str, Value, &'static str)> {
    let there = |name: &str| format!("{EXPORTS}/work/{name}.copy");
    vec![
        (
            "a drop copy with a position",
            item(key, &there("a"), "drop", json!({"position": position()})),
            "not_allowed",
        ),
        (
            "a strip copy with a tag",
            item(key, &there("b"), "strip", json!({"tags": tags()})),
            "not_allowed",
        ),
        (
            "a share's copy with a tag",
            item(
                key,
                &there("c"),
                "coarse",
                json!({"allow_list": true, "tags": tags()}),
            ),
            "not_allowed",
        ),
        (
            "a place tag",
            item(
                key,
                &there("d"),
                "keep",
                json!({"tags": {"GPS:GPSLatitude": "48.1"}}),
            ),
            "not_allowed",
        ),
        (
            "a keep copy with nothing to write",
            item(key, &there("e"), "keep", json!({})),
            "not_allowed",
        ),
        (
            "an unknown choice",
            item(key, &there("f"), "everything", json!({})),
            "not_allowed",
        ),
        (
            "a destination in the sidecar folder",
            item(
                key,
                "projects/12/derived/sidecars/source_root/a.copy",
                "keep",
                json!({"tags": tags()}),
            ),
            "not_allowed",
        ),
        (
            "another project's folder",
            item(
                key,
                "projects/13/derived/exports/work/g.copy",
                "keep",
                json!({"tags": tags()}),
            ),
            "not_allowed",
        ),
        (
            "an original as the destination",
            item(
                key,
                "source/source_root/a.jpg",
                "keep",
                json!({"tags": tags()}),
            ),
            "not_allowed",
        ),
        (
            "another project's burned picture",
            item(
                "projects/13/derived/exports/outbound/abc123/def456/full.jpg",
                &there("h"),
                "keep",
                json!({"tags": tags()}),
            ),
            "bad_key",
        ),
    ]
}

#[tokio::test]
async fn the_rules_of_the_call_are_item_errors_and_nothing_is_written_for_them() {
    bounded("export_copy_rules", async {
        let store = Store::new(&[]);
        let key = store.source("a.jpg", &photo());
        let (state, front) = front_of(&store).await;
        let there = |name: &str| format!("{EXPORTS}/work/{name}.copy");
        let cases = refused_items(&key);
        for (what, one, expected) in cases {
            let got = results(&post(&front, json!({"project_key": 12, "items": [one]})).await);
            assert_eq!(kind(&got[0]), expected, "{what}: {got:?}");
        }
        for name in "abcdefh".chars() {
            let stored = state
                .derived
                .get(&StorageKey::parse(&there(&name.to_string())).unwrap())
                .await;
            assert!(
                stored.is_err(),
                "{name}: nothing is written for a refused item"
            );
        }
        assert_eq!(
            post(
                &front,
                json!({"project_key": 12, "items": [
                item(&key, &there("x"), "keep", json!({"tags": tags()})),
                item(&key, &there("x"), "keep", json!({"tags": tags()}))]})
            )
            .await
            .status,
            StatusCode::UNPROCESSABLE_ENTITY,
            "a destination named twice refuses the call"
        );
    })
    .await;
}
