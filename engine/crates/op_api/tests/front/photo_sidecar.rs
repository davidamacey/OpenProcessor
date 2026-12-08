//! `POST /internal/photo-path/v1/sidecar`: real XMP files written by the real ExifTool, read back with
//! `exiftool` itself (the capture reader never reads the exporter's sidecar), and the guards that keep
//! a write from ever landing beside or over an original.

use std::fs;

use axum::body::Body;
use http::StatusCode;
use op_api::photo_path;
use op_api::state::AppState;
use op_storage::error::StorageError;
use op_storage::keys::StorageKey;
use serde_json::{Value, json};

use crate::photo_fingerprint::{Store, results};
use crate::support::{Answer, Front, bounded, request, send, start_front_with};

const CALL: &str = "/internal/photo-path/v1/sidecar";
const SIDECARS: &str = "projects/12/derived/sidecars";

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

fn item(key: &str, destination: &str, tags: Value) -> Value {
    json!({"key": key, "destination": destination, "tags": tags})
}

fn kind(entry: &Value) -> &str {
    entry["error"]["kind"]
        .as_str()
        .unwrap_or_else(|| panic!("{entry}"))
}

async fn stored(state: &AppState, destination: &str) -> Result<Vec<u8>, StorageError> {
    let key = StorageKey::parse(destination).unwrap();
    state.derived.get(&key).await.map(|bytes| bytes.to_vec())
}

/// What `exiftool` reads from sidecar bytes: only the XMP groups the export writes.
async fn read_back(state: &AppState, bytes: &[u8]) -> Value {
    let dir = tempfile::tempdir_in(env!("CARGO_TARGET_TMPDIR")).unwrap();
    let file = dir.path().join("read-back.xmp");
    fs::write(&file, bytes).unwrap();
    let all = state
        .exiftool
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
        .unwrap();
    Value::Object(
        all.into_iter()
            .filter(|(k, _)| k.starts_with("XMP-") && k != "XMP-x:XMPToolkit")
            .collect(),
    )
}

#[tokio::test]
async fn every_exported_field_reads_back_with_exiftool_and_the_original_is_untouched() {
    bounded("sidecar_round_trip", async {
        let store = Store::new(&[]);
        let original = b"not really a photo, and never read".to_vec();
        let photo = store.source("trip/a.jpg", &original);
        let (state, front) = front_of(&store).await;
        let destination = format!("{SIDECARS}/source_root/trip/a.jpg.xmp");
        let tags = json!({
            "XMP-dc:Title": "Sunset at the pier",
            "XMP-dc:Description": "Line one\nline two é 日本",
            "XMP-dc:Subject": ["Pier", "Trip"],
            "XMP-lr:HierarchicalSubject": ["Pier", "Places|Coast|Pier"],
            "XMP-exif:DateTimeOriginal": "2020:01:02 03:04:05+02:00",
            "XMP-photoshop:DateCreated": "2020:01:02 03:04:05+02:00",
            "XMP-exif:GPSLatitude": "48.12345679",
            "XMP-exif:GPSLongitude": "-122.98765432",
            "XMP-exif:GPSAltitude": "12.500",
            "XMP-exif:GPSAltitudeRef": "1",
        });
        let answer = post(
            &front,
            json!({"project_key": 12, "items": [item(&photo, &destination, tags)]}),
        )
        .await;
        let got = results(&answer);
        assert_eq!(got[0]["key"], photo.as_str());
        assert_eq!(got[0]["destination"], destination.as_str());

        let bytes = stored(&state, &destination).await.unwrap();
        assert_eq!(got[0]["size"], bytes.len());
        let expected = json!({
            "XMP-dc:Title": "Sunset at the pier",
            "XMP-dc:Description": "Line one\nline two é 日本",
            "XMP-dc:Subject": ["Pier", "Trip"],
            "XMP-lr:HierarchicalSubject": ["Pier", "Places|Coast|Pier"],
            "XMP-exif:DateTimeOriginal": "2020:01:02 03:04:05+02:00",
            "XMP-photoshop:DateCreated": "2020:01:02 03:04:05+02:00",
            "XMP-exif:GPSLatitude": 48.123_456_79,
            "XMP-exif:GPSLongitude": -122.987_654_32,
            "XMP-exif:GPSAltitude": 12.5,
            "XMP-exif:GPSAltitudeRef": 1,
        });
        assert_eq!(read_back(&state, &bytes).await, expected);
        let kept = store.source("trip/a.jpg", &original);
        assert_eq!(kept, photo, "the source file is where it was");

        // An export again replaces the file.
        let again = post(
            &front,
            json!({"project_key": 12, "items": [item(&photo, &destination, json!({"XMP-dc:Title": "Second"}))]}),
        )
        .await;
        results(&again);
        let bytes = stored(&state, &destination).await.unwrap();
        assert_eq!(
            read_back(&state, &bytes).await,
            json!({"XMP-dc:Title": "Second"})
        );
    })
    .await;
}

#[tokio::test]
async fn a_destination_beside_or_over_an_original_or_outside_the_folder_is_that_items_error() {
    bounded("sidecar_guards", async {
        let store = Store::new(&[]);
        let photo = store.source("trip/a.jpg", b"x");
        let kept = store.original(&"ab".repeat(32), b"kept original");
        let (state, front) = front_of(&store).await;
        let title = json!({"XMP-dc:Title": "t"});
        let cases = [
            ("source/source_root/trip/a.jpg.xmp", "not_allowed"),
            (kept.as_str(), "not_allowed"),
            (
                "projects/12/derived/thumbs/source_root/a.xmp",
                "not_allowed",
            ),
            (
                "projects/13/derived/sidecars/source_root/a.xmp",
                "not_allowed",
            ),
            ("projects/12/derived/sidecars/source_root/a.jpg", "bad_key"),
        ];
        for (destination, expected) in cases {
            let one = [item(&photo, destination, title.clone())];
            let got = results(&post(&front, json!({"project_key": 12, "items": one})).await);
            assert_eq!(kind(&got[0]), expected, "{destination}");
        }
        // The original and the folders hold what they held.
        assert_eq!(store.source("trip/a.jpg", b"x"), photo);
        assert!(matches!(
            stored(&state, "projects/12/derived/sidecars/source_root/a.jpg").await,
            Err(StorageError::NotFound { .. })
        ));
    })
    .await;
}

#[tokio::test]
async fn a_key_that_is_not_a_present_source_photo_and_a_bad_tag_are_item_errors() {
    bounded("sidecar_item_errors", async {
        let store = Store::new(&[]);
        let photo = store.source("a.jpg", b"x");
        let other = store.source("c.jpg", b"x");
        let landed = store.landing("l.jpg", b"x");
        let (_state, front) = front_of(&store).await;
        let good = format!("{SIDECARS}/source_root/a.jpg.xmp");
        let body = json!({"project_key": 12, "items": [
            item("source/source_root/missing.jpg", &format!("{SIDECARS}/source_root/missing.jpg.xmp"), json!({"XMP-dc:Title": "t"})),
            item(&landed, &format!("{SIDECARS}/landing/l.jpg.xmp"), json!({"XMP-dc:Title": "t"})),
            item(&photo, &good, json!({"EXIF:Orientation": "1"})),
            item(&other, &format!("{SIDECARS}/source_root/c.jpg.xmp"), json!({})),
            item("source/../x", &format!("{SIDECARS}/x.xmp"), json!({"XMP-dc:Title": "t"})),
        ]});
        let got = results(&post(&front, body).await);
        let kinds: Vec<&str> = got.iter().map(kind).collect();
        assert_eq!(kinds, ["not_found", "bad_key", "not_allowed", "failed", "bad_key"]);
        assert_eq!(got[4]["key"], "source/../x");
    })
    .await;
}

#[tokio::test]
async fn a_key_or_destination_named_twice_and_more_than_512_items_refuse_the_call() {
    bounded("sidecar_call_bounds", async {
        let store = Store::new(&[]);
        let photo = store.source("a.jpg", b"x");
        let (_state, front) = front_of(&store).await;
        let t = json!({"XMP-dc:Title": "t"});
        let dest = |n: &str| format!("{SIDECARS}/source_root/{n}.xmp");
        let twice_key = json!({"project_key": 12, "items": [
            item(&photo, &dest("a"), t.clone()), item(&photo, &dest("b"), t.clone())]});
        let twice_dest = json!({"project_key": 12, "items": [
            item(&photo, &dest("a"), t.clone()), item("source/source_root/b.jpg", &dest("a"), t.clone())]});
        let many: Vec<Value> = (0..513)
            .map(|n| item(&format!("source/source_root/{n}.jpg"), &dest(&n.to_string()), t.clone()))
            .collect();
        for body in [twice_key, twice_dest, json!({"project_key": 12, "items": many})] {
            assert_eq!(post(&front, body).await.status, StatusCode::UNPROCESSABLE_ENTITY);
        }
    })
    .await;
}
