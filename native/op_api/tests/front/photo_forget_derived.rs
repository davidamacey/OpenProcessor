//! The `forget_derived` call over the internal listener (`INTERFACE.md` section 3.5): crops and
//! thumbnails are erased by photo, by name, by path or all of a project's at once, and a call that
//! breaks a rule is refused whole.
//!
//! The tests share one store folder, so each takes its own project keys.

use std::os::unix::fs::PermissionsExt;
use std::path::PathBuf;

use axum::body::Body;
use http::StatusCode;
use serde_json::{Value, json};

use crate::support::{
    Answer, Front, bounded, get_path, request, send, settings, shared_folders, start_both,
    start_stub,
};

const IMG_A: &str = "aa000000000000000000000000000001";
const IMG_B: &str = "bb000000000000000000000000000002";
const CROP_1: &str = "0123456789abcdef_0.jpg";
const CROP_2: &str = "fedcba9876543210_1f.jpg";

fn store() -> PathBuf {
    shared_folders().0.clone()
}

/// Put a file under the derived key `projects/<project>/derived/<rel>`; its key.
fn place(project: i64, rel: &str) -> String {
    let key = format!("projects/{project}/derived/{rel}");
    let path = store().join(&key);
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(path, b"derived").unwrap();
    key
}

fn exists(key: &str) -> bool {
    store().join(key).exists()
}

async fn front() -> Front {
    let (stub, _control) = start_stub().await;
    let (public, internal) = start_both(settings(stub, &[])).await;
    public.stop().await;
    internal
}

async fn call(internal: &Front, body: Value) -> Answer {
    send(
        request(internal, "POST", "/internal/photo-path/v1/forget_derived")
            .header("content-type", "application/json")
            .body(Body::from(body.to_string()))
            .unwrap(),
    )
    .await
}

#[tokio::test]
async fn image_ids_erase_that_photos_crops_and_thumbs_only() {
    bounded("forget_derived_ids", async {
        let internal = front().await;
        let gone = [
            place(9401, &format!("crops/{IMG_A}/{CROP_1}")),
            place(9401, &format!("crops/{IMG_A}/{CROP_2}")),
            place(9401, &format!("thumbs/{IMG_A}/256.jpg")),
        ];
        let kept = [
            place(9401, &format!("crops/{IMG_B}/{CROP_1}")),
            place(9401, &format!("thumbs/{IMG_B}/256.jpg")),
        ];

        let first = call(
            &internal,
            json!({"project_key": 9401, "image_ids": [IMG_A]}),
        )
        .await;
        let again = call(
            &internal,
            json!({"project_key": 9401, "image_ids": [IMG_A]}),
        )
        .await;

        assert_eq!(
            (first.status, first.json()),
            (StatusCode::OK, json!({"deleted": 3}))
        );
        assert_eq!(
            (again.status, again.json()),
            (StatusCode::OK, json!({"deleted": 0}))
        );
        assert!(gone.iter().all(|k| !exists(k)) && kept.iter().all(|k| exists(k)));
        internal.stop().await;
    })
    .await;
}

#[tokio::test]
async fn all_erases_the_projects_derived_files_and_leaves_another_project() {
    bounded("forget_derived_all", async {
        let internal = front().await;
        let mine = [
            place(9402, &format!("crops/{IMG_A}/{CROP_1}")),
            place(9402, "exports/set/a.zip"),
        ];
        let other = place(9403, &format!("crops/{IMG_A}/{CROP_1}"));

        let first = call(&internal, json!({"project_key": 9402, "all": true})).await;
        let again = call(&internal, json!({"project_key": 9402, "all": true})).await;

        assert_eq!(first.json(), json!({"deleted": 2}));
        assert_eq!(
            (again.status, again.json()),
            (StatusCode::OK, json!({"deleted": 0}))
        );
        assert!(mine.iter().all(|k| !exists(k)) && exists(&other));
        internal.stop().await;
    })
    .await;
}

#[tokio::test]
async fn names_erase_only_those_crop_files_of_both_photos() {
    bounded("forget_derived_names", async {
        let internal = front().await;
        let gone = [
            place(9404, &format!("crops/{IMG_A}/{CROP_1}")),
            place(9404, &format!("crops/{IMG_B}/{CROP_2}")),
        ];
        let kept = [
            place(9404, &format!("crops/{IMG_A}/{CROP_2}")),
            place(9404, &format!("crops/{IMG_B}/{CROP_1}")),
        ];
        let body = json!({"project_key": 9404, "names": [
            {"image_id": IMG_A, "names": [CROP_1]},
            {"image_id": IMG_B, "names": [CROP_2]},
        ]});

        let first = call(&internal, body.clone()).await;
        let again = call(&internal, body).await;

        assert_eq!(first.json(), json!({"deleted": 2}));
        assert_eq!(
            (again.status, again.json()),
            (StatusCode::OK, json!({"deleted": 2}))
        );
        assert!(gone.iter().all(|k| !exists(k)) && kept.iter().all(|k| exists(k)));
        internal.stop().await;
    })
    .await;
}

#[tokio::test]
async fn boxes_erase_every_variant_of_those_boxes_only() {
    bounded("forget_derived_boxes", async {
        let internal = front().await;
        let (box_1, box_2) = ("0123456789abcdef", "fedcba9876543210");
        let gone = [
            place(9410, &format!("crops/{IMG_A}/{box_1}_0.jpg")),
            place(9410, &format!("crops/{IMG_A}/{box_1}_89abcdef.jpg")),
            place(9410, &format!("crops/{IMG_B}/{box_2}_0.jpg")),
        ];
        let kept = [
            place(9410, &format!("crops/{IMG_A}/{box_2}_0.jpg")),
            place(9410, &format!("crops/{IMG_B}/{box_1}_0.jpg")),
            place(9410, &format!("thumbs/{IMG_A}/{box_1}_0.jpg")),
        ];
        let body = json!({"project_key": 9410, "boxes": [
            {"image_id": IMG_A, "box_ids": [box_1]},
            {"image_id": IMG_B, "box_ids": [box_2]},
        ]});

        let first = call(&internal, body.clone()).await;
        let again = call(&internal, body).await;

        assert_eq!(first.json(), json!({"deleted": 3}));
        assert_eq!(
            (again.status, again.json()),
            (StatusCode::OK, json!({"deleted": 0}))
        );
        assert!(gone.iter().all(|k| !exists(k)) && kept.iter().all(|k| exists(k)));
        internal.stop().await;
    })
    .await;
}

#[tokio::test]
async fn a_bad_box_id_or_too_many_boxes_refuse_the_call_whole() {
    bounded("forget_derived_boxes_refused", async {
        let internal = front().await;
        let file = place(9411, &format!("crops/{IMG_A}/0123456789abcdef_0.jpg"));
        let many: Vec<String> = (0..513).map(|i| format!("{i:016x}")).collect();
        let bodies = [
            ("a short id", json!({"boxes": [{"image_id": IMG_A, "box_ids": ["0123"]}]})),
            (
                "an upper-case id",
                json!({"boxes": [{"image_id": IMG_A, "box_ids": ["0123456789ABCDEF"]}]}),
            ),
            ("a bad photo", json!({"boxes": [{"image_id": "nope", "box_ids": ["0123456789abcdef"]}]})),
            ("513 boxes", json!({"boxes": [{"image_id": IMG_A, "box_ids": many}]})),
            (
                "boxes with names",
                json!({"boxes": [{"image_id": IMG_A, "box_ids": ["0123456789abcdef"]}], "all": true}),
            ),
        ];
        for (what, mut body) in bodies {
            body["project_key"] = json!(9411);
            let answer = call(&internal, body).await;
            assert_eq!(answer.status, StatusCode::UNPROCESSABLE_ENTITY, "{what}");
        }
        assert!(exists(&file), "a refused call removed something");
        internal.stop().await;
    })
    .await;
}

#[tokio::test]
async fn paths_erase_a_crop_and_a_thumb_file() {
    bounded("forget_derived_paths", async {
        let internal = front().await;
        let crop = format!("crops/{IMG_A}/{CROP_1}");
        let thumb = format!("thumbs/{IMG_A}/256.jpg");
        let gone = [place(9405, &crop), place(9405, &thumb)];
        let kept = place(9405, &format!("crops/{IMG_A}/{CROP_2}"));

        let answer = call(
            &internal,
            json!({"project_key": 9405, "paths": [crop, thumb]}),
        )
        .await;

        assert_eq!(
            (answer.status, answer.json()),
            (StatusCode::OK, json!({"deleted": 2}))
        );
        assert!(gone.iter().all(|k| !exists(k)) && exists(&kept));
        internal.stop().await;
    })
    .await;
}

#[tokio::test]
async fn a_call_that_breaks_a_rule_is_refused_whole_and_removes_nothing() {
    bounded("forget_derived_refused", async {
        let internal = front().await;
        let file = place(9406, &format!("crops/{IMG_A}/{CROP_1}"));
        let ids513: Vec<String> = (0..513).map(|i| format!("{i:032x}")).collect();
        let names513: Vec<String> = (0..513).map(|i| format!("{i:016x}_1.jpg")).collect();
        let paths513: Vec<String> = (0..513).map(|i| format!("crops/{IMG_A}/{i}.jpg")).collect();
        let good_path = format!("crops/{IMG_A}/{CROP_1}");
        let bodies = [
            ("513 ids", json!({"image_ids": ids513})),
            ("a bad id", json!({"image_ids": [IMG_A, "XYZ"]})),
            (
                "513 names",
                json!({"names": [{"image_id": IMG_A, "names": names513}]}),
            ),
            (
                "a bad name",
                json!({"names": [{"image_id": IMG_A, "names": [CROP_1, "x.jpg"]}]}),
            ),
            (
                "a bad name id",
                json!({"names": [{"image_id": "nope", "names": [CROP_1]}]}),
            ),
            ("513 paths", json!({"paths": paths513})),
            ("dot dot", json!({"paths": [good_path, "crops/../../x"]})),
            (
                "leading slash",
                json!({"paths": [good_path, "/crops/a/b.jpg"]}),
            ),
            (
                "empty segment",
                json!({"paths": [good_path, "crops//b.jpg"]}),
            ),
            ("backslash", json!({"paths": [good_path, "crops\\b.jpg"]})),
            ("all with ids", json!({"image_ids": [IMG_A], "all": true})),
            (
                "ids with paths",
                json!({"image_ids": [IMG_A], "paths": [good_path]}),
            ),
            ("all false", json!({"all": false})),
            ("none", json!({})),
        ];
        for (what, mut body) in bodies {
            body["project_key"] = json!(9406);
            let answer = call(&internal, body).await;
            assert_eq!(
                answer.status,
                StatusCode::UNPROCESSABLE_ENTITY,
                "{what}: {:?}",
                answer.body
            );
        }
        assert!(exists(&file), "a refused call removed something");
        internal.stop().await;
    })
    .await;
}

#[tokio::test]
async fn a_read_only_store_folder_is_an_error_that_names_the_path() {
    bounded("forget_derived_read_only", async {
        let internal = front().await;
        let folder = format!("crops/{IMG_A}");
        let key = place(9407, &format!("{folder}/{CROP_1}"));
        let dir = store().join(format!("projects/9407/derived/{folder}"));
        std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o555)).unwrap();

        let answer = call(
            &internal,
            json!({"project_key": 9407, "paths": [format!("{folder}/{CROP_1}")]}),
        )
        .await;

        std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o755)).unwrap();
        assert_eq!(answer.status, StatusCode::SERVICE_UNAVAILABLE);
        assert!(
            String::from_utf8_lossy(&answer.body).contains(&key),
            "{:?}",
            answer.body
        );
        assert!(exists(&key));
        internal.stop().await;
    })
    .await;
}

#[tokio::test]
async fn a_store_that_cannot_remove_a_file_is_a_503_counted_as_unavailable_not_as_item_errors() {
    bounded("forget_derived_store_failure", async {
        let (stub, _control) = start_stub().await;
        let (public, internal) = start_both(settings(stub, &[])).await;
        // a folder under the file key's name cannot be unlinked, whoever runs the test
        let folder = format!("crops/{IMG_A}/{CROP_1}");
        std::fs::create_dir_all(store().join(format!("projects/9408/derived/{folder}"))).unwrap();

        let answer = call(&internal, json!({"project_key": 9408, "paths": [folder]})).await;

        assert_eq!(answer.status, StatusCode::SERVICE_UNAVAILABLE);
        assert!(answer.headers.contains_key("retry-after"));
        assert_eq!(answer.json()["detail"]["error"], "store_failed");
        let metrics =
            String::from_utf8(get_path(&internal, "/metrics/front").await.body.to_vec()).unwrap();
        let counted = "photo_path_calls_total{call=\"forget_derived\",outcome=\"unavailable\"} 1";
        assert!(metrics.contains(counted), "{metrics}");
        assert!(
            !metrics.contains("call=\"forget_derived\",outcome=\"item_errors\""),
            "{metrics}"
        );
        public.stop().await;
        internal.stop().await;
    })
    .await;
}

#[tokio::test]
async fn a_refusal_names_the_body_field_in_fastapis_shape() {
    bounded("forget_derived_refusal_shape", async {
        let internal = front().await;
        let ids513: Vec<String> = (0..513).map(|i| format!("{i:032x}")).collect();
        let bodies = [
            (
                json!({"project_key": 9409, "image_ids": ids513}),
                json!(["body", "image_ids"]),
                "too_long",
                "at most 512 image_ids per call, got 513",
            ),
            (
                json!({"project_key": 9409, "image_ids": [IMG_A], "all": true}),
                json!(["body", "all"]),
                "value_error",
                "send exactly one of image_ids, names, boxes, paths or all",
            ),
            (
                json!({"project_key": 9409, "paths": [IMG_A, "a//b"]}),
                json!(["body", "paths", 1]),
                "value_error",
                "a//b must be a relative path with no empty segment, .. or backslash",
            ),
            (
                json!({"project_key": 9409}),
                json!(["body", "image_ids"]),
                "missing",
                "send image_ids, names, boxes, paths or all: true",
            ),
        ];
        for (body, loc, kind, msg) in bodies {
            let answer = call(&internal, body).await;
            assert_eq!(answer.status, StatusCode::UNPROCESSABLE_ENTITY);
            let issue = &answer.json()["detail"][0];
            assert_eq!(issue["loc"], loc);
            assert_eq!(issue["type"], kind);
            assert_eq!(issue["msg"], msg);
        }
        internal.stop().await;
    })
    .await;
}
