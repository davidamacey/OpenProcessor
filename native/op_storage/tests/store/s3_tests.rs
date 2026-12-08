//! Against a real S3-compatible server. Owed to the sweep: a lane has no network service. Run with
//!
//! ```text
//! AWS_ACCESS_KEY_ID=<key> AWS_SECRET_ACCESS_KEY=<secret> AWS_DEFAULT_REGION=us-east-1 \
//! OP_TEST_S3_ENDPOINT=http://127.0.0.1:<port> OP_TEST_S3_BUCKET=<existing bucket> \
//! cargo test -p op_storage --test store s3_ -- --ignored
//! ```
//!
//! Pass rule: every `s3_` test passes. The server is the local S3 server (Silo, a MinIO fork, lane
//! `BK8b`) and the bucket must exist. What this run proves that no other step does:
//! `S3ConditionalPut::ETagMatch` needs the server to honour `If-Match` and `If-None-Match`
//! (`object_store` 0.14.2 docs), and Silo's own pages do not state that; `make_durable`'s
//! create-only write and the "second write is not created" assertions below fail if it does not.
//! Then `make_durable` needs the fallback the crate documents (a red gate for lane BK1, reported
//! to the coordinator). Amazon S3, MinIO and Cloudflare R2 are known to honour them. The run also
//! proves that `originals::read`, `stream` (with a range) and `materialise`, and
//! `erase::delete_prefix`, behave on a real server as they do on `InMemory`.
//! `S3CopyIfNotExists::Multipart` needs the server to honour `If-None-Match` on
//! `CompleteMultipartUpload`; the combine copy test fails if it does not.

use std::time::{SystemTime, UNIX_EPOCH};

use futures_util::TryStreamExt;
use object_store::ObjectStoreExt;
use op_config::Env;
use op_storage::durable::{Durable, STORAGE_URL_KEY};
use op_storage::erase;
use op_storage::error::StorageError;
use op_storage::keys::{ProjectId, StorageKey};
use op_storage::originals::{self, ByteRange};

use crate::support::{land, pattern, sha, world};

fn server() -> Env {
    let var = |name: &str| std::env::var(name).unwrap_or_else(|_| panic!("{name} must be set"));
    Env::from_pairs([
        (
            STORAGE_URL_KEY.to_owned(),
            format!("s3://{}", var("OP_TEST_S3_BUCKET")),
        ),
        (
            "OP_STORAGE_S3_ENDPOINT".to_owned(),
            var("OP_TEST_S3_ENDPOINT"),
        ),
        ("OP_STORAGE_S3_ALLOW_HTTP".to_owned(), "true".to_owned()),
    ])
}

/// A project id and a data seed no earlier run used, so the bytes are new to the bucket.
fn fresh() -> (i64, usize) {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    (
        i64::try_from(nanos % 1_000_000_000).unwrap(),
        usize::try_from(nanos % 251).unwrap(),
    )
}

#[tokio::test]
#[ignore = "owed to the sweep: needs an S3-compatible server (see the module docs for the command)"]
async fn s3_a_small_photo_is_created_once_and_a_resend_is_accepted() {
    let w = world();
    let durable = Durable::from_settings(&server(), &w.roots).unwrap();
    let (project, seed) = fresh();
    let data = pattern(200_000, seed);
    let first = durable
        .make_durable(&land(&w, project, 1, &data).await)
        .await
        .unwrap();
    assert!(first.created);
    let second = durable
        .make_durable(&land(&w, project, 2, &data).await)
        .await
        .unwrap();
    assert!(!second.created);
    let stored = durable
        .store()
        .get(first.key.as_path())
        .await
        .unwrap()
        .bytes()
        .await
        .unwrap();
    assert_eq!(stored.as_ref(), data.as_slice());

    let mut wrong = land(&w, project, 3, &data).await;
    wrong.size += 1;
    let err = durable.make_durable(&wrong).await.unwrap_err();
    assert!(matches!(err, StorageError::SizeMismatch { .. }), "{err}");
    let key = StorageKey::original(wrong.project, &sha(&data));
    assert!(durable.exists(&key).await.unwrap());
}

#[tokio::test]
#[ignore = "owed to the sweep: needs an S3-compatible server (see the module docs for the command)"]
async fn s3_a_big_photo_goes_through_a_multipart_upload_with_the_checksum() {
    let w = world();
    let durable = Durable::from_settings(&server(), &w.roots).unwrap();
    let (project, seed) = fresh();
    let data = pattern(21 * 1024 * 1024 + 7, seed);
    let object = durable
        .make_durable(&land(&w, project, 1, &data).await)
        .await
        .unwrap();
    assert!(object.created);
    assert_eq!(object.size, data.len() as u64);
    let again = durable
        .make_durable(&land(&w, project, 2, &data).await)
        .await
        .unwrap();
    assert!(!again.created);
}

#[tokio::test]
#[ignore = "owed to the sweep: needs an S3-compatible server (see the module docs for the command)"]
async fn s3_a_stored_original_is_read_streamed_in_ranges_and_landed_for_exiftool() {
    let w = world();
    let durable = Durable::from_settings(&server(), &w.roots).unwrap();
    let (project, seed) = fresh();
    let data = pattern(3 * 1024 * 1024 + 11, seed);
    let object = durable
        .make_durable(&land(&w, project, 1, &data).await)
        .await
        .unwrap();
    let key = object.key.to_string();

    let read = originals::read(&durable, &key, 4 * 1024 * 1024)
        .await
        .unwrap();
    assert_eq!(read.as_ref(), data.as_slice());
    assert_eq!(
        originals::size(&durable, &key).await.unwrap(),
        data.len() as u64
    );

    let whole = originals::stream(&durable, &key, None).await.unwrap();
    assert_eq!(whole.total, data.len() as u64);
    let chunks: Vec<bytes::Bytes> = whole.body.try_collect().await.unwrap();
    assert_eq!(chunks.concat(), data);

    let range = ByteRange::Span {
        start: 1_000,
        end_inclusive: Some(1_999),
    };
    let part = originals::stream(&durable, &key, Some(range))
        .await
        .unwrap();
    assert_eq!(part.served, 1_000..2_000);
    let body: Vec<bytes::Bytes> = part.body.try_collect().await.unwrap();
    assert_eq!(body.concat(), data[1_000..2_000]);
    let tail = originals::stream(&durable, &key, Some(ByteRange::Suffix(50)))
        .await
        .unwrap();
    assert_eq!(tail.served, data.len() as u64 - 50..data.len() as u64);
    let past = ByteRange::Span {
        start: data.len() as u64,
        end_inclusive: None,
    };
    assert!(matches!(
        originals::stream(&durable, &key, Some(past)).await,
        Err(StorageError::RangeNotSatisfiable { .. })
    ));

    let temp = originals::materialise(&durable, &key, &w.landing)
        .await
        .unwrap();
    assert_eq!(std::fs::read(temp.path()).unwrap(), data);
    temp.remove().await.unwrap();
}

#[tokio::test]
#[ignore = "owed to the sweep: needs an S3-compatible server (see the module docs for the command)"]
async fn s3_deleting_the_originals_prefix_of_a_fresh_project_answers_the_count_then_zero() {
    let w = world();
    let durable = Durable::from_settings(&server(), &w.roots).unwrap();
    let (project, seed) = fresh();
    for (upload, extra) in [(1, 0), (2, 1)] {
        let data = pattern(50_000, seed + extra);
        durable
            .make_durable(&land(&w, project, upload, &data).await)
            .await
            .unwrap();
    }
    let prefix = StorageKey::originals_prefix(ProjectId(project));
    assert_eq!(erase::delete_prefix(&durable, &prefix).await.unwrap(), 2);
    assert_eq!(erase::delete_prefix(&durable, &prefix).await.unwrap(), 0);
}

#[tokio::test]
#[ignore = "owed to the sweep: needs an S3-compatible server (see the module docs for the command)"]
async fn s3_an_original_is_copied_to_another_project_once_and_never_overwritten() {
    // A project combine places another project's kept original with `copy_if_not_exists`
    // (op_api photo_path::keep); the second copy must answer AlreadyExists, not overwrite.
    let w = world();
    let durable = Durable::from_settings(&server(), &w.roots).unwrap();
    let (project, seed) = fresh();
    let data = pattern(120_000, seed);
    let kept = durable
        .make_durable(&land(&w, project, 1, &data).await)
        .await
        .unwrap();
    let to = StorageKey::original(ProjectId(project + 1), &sha(&data));
    let store = durable.store();
    store
        .copy_if_not_exists(kept.key.as_path(), to.as_path())
        .await
        .unwrap();
    let again = store
        .copy_if_not_exists(kept.key.as_path(), to.as_path())
        .await;
    assert!(
        matches!(again, Err(object_store::Error::AlreadyExists { .. })),
        "{again:?}"
    );
    let copied = store
        .get(to.as_path())
        .await
        .unwrap()
        .bytes()
        .await
        .unwrap();
    assert_eq!(copied.as_ref(), data.as_slice());
}
