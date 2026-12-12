//! Reading stored originals, byte ranges and direct-upload objects through the store's object API,
//! on a store that chunks its bodies and counts what it is asked and what it returns.

use std::fmt;
use std::future::Future;
use std::path::Path;
use std::pin::Pin;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use bytes::Bytes;
use futures_util::TryStreamExt;
use futures_util::stream::BoxStream;
use object_store::chunked::ChunkedStore;
use object_store::memory::InMemory;
use object_store::path::Path as StorePath;
use object_store::{
    CopyOptions, GetOptions, GetResult, ListResult, MultipartUpload, ObjectMeta, ObjectStore,
    ObjectStoreExt, PutMultipartOptions, PutOptions, PutPayload, PutResult, Result,
};
use op_storage::durable::{Backend, Durable};
use op_storage::error::StorageError;
use op_storage::keys::{ContentHash, ProjectId, StorageKey};
use op_storage::originals::{self, ByteRange};
use op_storage::{incoming, landing::Landing};

use crate::support::{World, pattern, sha, world};

type Boxed<'c, T> = Pin<Box<dyn Future<Output = Result<T>> + Send + 'c>>;

/// A store that counts the body requests it gets and the body bytes it returns (a `head` is not a
/// body request). `ObjectStore` is declared with `#[async_trait]`, so its async methods are written
/// the way the macro expands them, which keeps that crate off this test's dependencies.
#[derive(Debug)]
struct Counting {
    inner: Arc<dyn ObjectStore>,
    gets: Arc<AtomicU64>,
    bytes: Arc<AtomicU64>,
}

impl fmt::Display for Counting {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("Counting")
    }
}

impl ObjectStore for Counting {
    fn put_opts<'a, 'b, 'c>(
        &'a self,
        location: &'b StorePath,
        payload: PutPayload,
        opts: PutOptions,
    ) -> Boxed<'c, PutResult>
    where
        'a: 'c,
        'b: 'c,
        Self: 'c,
    {
        self.inner.put_opts(location, payload, opts)
    }

    fn put_multipart_opts<'a, 'b, 'c>(
        &'a self,
        location: &'b StorePath,
        opts: PutMultipartOptions,
    ) -> Boxed<'c, Box<dyn MultipartUpload>>
    where
        'a: 'c,
        'b: 'c,
        Self: 'c,
    {
        self.inner.put_multipart_opts(location, opts)
    }

    fn get_opts<'a, 'b, 'c>(
        &'a self,
        location: &'b StorePath,
        options: GetOptions,
    ) -> Boxed<'c, GetResult>
    where
        'a: 'c,
        'b: 'c,
        Self: 'c,
    {
        Box::pin(async move {
            let head = options.head;
            let result = self.inner.get_opts(location, options).await?;
            if !head {
                self.gets.fetch_add(1, Ordering::SeqCst);
                self.bytes
                    .fetch_add(result.range.end - result.range.start, Ordering::SeqCst);
            }
            Ok(result)
        })
    }

    fn delete_stream(
        &self,
        locations: BoxStream<'static, Result<StorePath>>,
    ) -> BoxStream<'static, Result<StorePath>> {
        self.inner.delete_stream(locations)
    }

    fn list(&self, prefix: Option<&StorePath>) -> BoxStream<'static, Result<ObjectMeta>> {
        self.inner.list(prefix)
    }

    fn list_with_delimiter<'a, 'b, 'c>(
        &'a self,
        prefix: Option<&'b StorePath>,
    ) -> Boxed<'c, ListResult>
    where
        'a: 'c,
        'b: 'c,
        Self: 'c,
    {
        self.inner.list_with_delimiter(prefix)
    }

    fn copy_opts<'a, 'b, 'c, 'd>(
        &'a self,
        from: &'b StorePath,
        to: &'c StorePath,
        options: CopyOptions,
    ) -> Boxed<'d, ()>
    where
        'a: 'd,
        'b: 'd,
        'c: 'd,
        Self: 'd,
    {
        self.inner.copy_opts(from, to, options)
    }
}

/// A bucket that returns 64 KiB chunks, with its counters.
struct Bucket {
    durable: Durable,
    gets: Arc<AtomicU64>,
    bytes: Arc<AtomicU64>,
}

impl Bucket {
    fn new() -> Self {
        let chunked = ChunkedStore::new(Arc::new(InMemory::new()), 64 * 1024);
        let (gets, bytes) = (Arc::new(AtomicU64::new(0)), Arc::new(AtomicU64::new(0)));
        let counting = Counting {
            inner: Arc::new(chunked),
            gets: Arc::clone(&gets),
            bytes: Arc::clone(&bytes),
        };
        Self {
            durable: Durable::from_store(Arc::new(counting), Backend::Streamed, true),
            gets,
            bytes,
        }
    }

    async fn put(&self, key: &str, data: &[u8]) {
        self.durable
            .store()
            .put(
                &StorePath::parse(key).unwrap(),
                Bytes::copy_from_slice(data).into(),
            )
            .await
            .unwrap();
    }

    /// Store `data` as an original of project 7 and return its key.
    async fn original(&self, data: &[u8]) -> String {
        let key = StorageKey::original(ProjectId(7), &sha(data)).to_string();
        self.put(&key, data).await;
        key
    }

    fn gets(&self) -> u64 {
        self.gets.load(Ordering::SeqCst)
    }

    fn bytes(&self) -> u64 {
        self.bytes.load(Ordering::SeqCst)
    }
}

async fn collect(stream: originals::StoredStream) -> (Vec<usize>, Vec<u8>) {
    let chunks: Vec<Bytes> = stream.body.try_collect().await.unwrap();
    (chunks.iter().map(Bytes::len).collect(), chunks.concat())
}

fn hash_of(data: &[u8]) -> ContentHash {
    sha(data)
}

/// Files below `dir`, recursively.
fn files_below(dir: &Path) -> Vec<std::path::PathBuf> {
    let mut found = Vec::new();
    for entry in std::fs::read_dir(dir).unwrap() {
        let path = entry.unwrap().path();
        if path.is_dir() {
            found.extend(files_below(&path));
        } else {
            found.push(path);
        }
    }
    found
}

fn is_refused(err: &StorageError) -> bool {
    matches!(err, StorageError::Refused { .. })
}

#[tokio::test]
async fn read_returns_the_bytes_of_a_stored_original() {
    let bucket = Bucket::new();
    let data = pattern(300_000, 3);
    let key = bucket.original(&data).await;

    let read = originals::read(&bucket.durable, &key, 1_000_000)
        .await
        .unwrap();

    assert_eq!(read.as_ref(), data.as_slice());
    assert_eq!(
        originals::size(&bucket.durable, &key).await.unwrap(),
        300_000
    );
}

#[tokio::test]
async fn read_refuses_an_object_over_the_limit_before_any_download() {
    let bucket = Bucket::new();
    let key = bucket.original(&pattern(1_000, 1)).await;

    let err = originals::read(&bucket.durable, &key, 999)
        .await
        .unwrap_err();

    assert!(is_refused(&err), "{err}");
    assert_eq!(bucket.gets(), 0, "no body was requested");
    assert!(originals::read(&bucket.durable, &key, 1_000).await.is_ok());
}

#[tokio::test]
async fn every_original_reader_refuses_a_key_that_is_not_an_originals() {
    let bucket = Bucket::new();
    let data = pattern(100, 1);
    let hash = hash_of(&data);
    let derived = "projects/7/derived/thumbs/0123456789abcdef0123456789abcdef/256.jpg";
    let landing = format!("landing/7/{hash}.00000000-0000-0000-0000-000000000001.0");
    let short = format!("projects/7/originals/{}/abc", hash.prefix());
    let w = world();
    for key in [
        derived,
        landing.as_str(),
        short.as_str(),
        "projects/7/originals/ab",
    ] {
        bucket.put(key, &data).await;
        let landing_zone = Landing::new(&w.roots);
        let errors = [
            originals::read(&bucket.durable, key, 1_000)
                .await
                .unwrap_err(),
            originals::stream(&bucket.durable, key, None)
                .await
                .unwrap_err(),
            originals::size(&bucket.durable, key).await.unwrap_err(),
            originals::materialise(&bucket.durable, key, &landing_zone)
                .await
                .unwrap_err(),
        ];
        assert!(errors.iter().all(is_refused), "{key}: {errors:?}");
    }
    assert_eq!(bucket.gets(), 0);
}

#[tokio::test]
async fn a_missing_original_is_not_found_for_read_size_and_stream() {
    let bucket = Bucket::new();
    let key = StorageKey::original(ProjectId(7), &hash_of(b"nothing")).to_string();
    assert!(matches!(
        originals::read(&bucket.durable, &key, 10).await,
        Err(StorageError::NotFound { .. })
    ));
    assert!(matches!(
        originals::size(&bucket.durable, &key).await,
        Err(StorageError::NotFound { .. })
    ));
    assert!(matches!(
        originals::stream(&bucket.durable, &key, None).await,
        Err(StorageError::NotFound { .. })
    ));
}

#[tokio::test]
async fn a_20_mib_original_streams_in_many_chunks_never_as_one_buffer() {
    let bucket = Bucket::new();
    let data = pattern(20 * 1024 * 1024, 5);
    let key = bucket.original(&data).await;

    let stream = originals::stream(&bucket.durable, &key, None)
        .await
        .unwrap();
    assert_eq!(stream.total, data.len() as u64);
    assert_eq!(stream.served, 0..data.len() as u64);
    let (sizes, body) = collect(stream).await;

    assert!(sizes.len() >= 100, "{} chunks", sizes.len());
    assert!(sizes.iter().all(|s| *s <= 64 * 1024));
    assert_eq!(body, data);
}

#[tokio::test]
async fn a_range_returns_exactly_those_bytes_and_reads_only_those() {
    let bucket = Bucket::new();
    let data = pattern(1_000, 9);
    let key = bucket.original(&data).await;
    let cases = [
        (
            ByteRange::Span {
                start: 100,
                end_inclusive: Some(199),
            },
            100..200,
        ),
        (
            ByteRange::Span {
                start: 100,
                end_inclusive: None,
            },
            100..1_000,
        ),
        (ByteRange::Suffix(50), 950..1_000),
        (
            ByteRange::Span {
                start: 900,
                end_inclusive: Some(5_000),
            },
            900..1_000,
        ),
        (
            ByteRange::Span {
                start: 0,
                end_inclusive: Some(0),
            },
            0..1,
        ),
    ];
    for (range, want) in cases {
        let before = bucket.bytes();
        let stream = originals::stream(&bucket.durable, &key, Some(range))
            .await
            .unwrap();
        assert_eq!(stream.total, 1_000, "{range:?}");
        assert_eq!(stream.served, want, "{range:?}");
        let (_, body) = collect(stream).await;
        assert_eq!(
            body,
            data[want.start as usize..want.end as usize],
            "{range:?}"
        );
        assert_eq!(bucket.bytes() - before, want.end - want.start, "{range:?}");
    }
}

#[tokio::test]
async fn a_range_with_no_byte_in_the_object_is_not_satisfiable_and_reads_nothing() {
    let bucket = Bucket::new();
    let key = bucket.original(&pattern(1_000, 9)).await;
    let empty = bucket.original(b"").await;
    let unsatisfiable = [
        (
            &key,
            ByteRange::Span {
                start: 1_000,
                end_inclusive: None,
            },
        ),
        (
            &key,
            ByteRange::Span {
                start: 5_000,
                end_inclusive: Some(6_000),
            },
        ),
        (
            &key,
            ByteRange::Span {
                start: 200,
                end_inclusive: Some(100),
            },
        ),
        (&key, ByteRange::Suffix(0)),
        (&empty, ByteRange::Suffix(5)),
        (
            &empty,
            ByteRange::Span {
                start: 0,
                end_inclusive: None,
            },
        ),
    ];
    for (key, range) in unsatisfiable {
        let err = originals::stream(&bucket.durable, key, Some(range))
            .await
            .unwrap_err();
        assert!(
            matches!(err, StorageError::RangeNotSatisfiable { .. }),
            "{range:?}: {err}"
        );
    }
    assert_eq!(bucket.gets(), 0, "no body was requested");
}

#[tokio::test]
async fn materialise_writes_the_bytes_into_a_landing_file_and_remove_deletes_it() {
    let w: World = world();
    let bucket = Bucket::new();
    let data = pattern(700_000, 2);
    let key = bucket.original(&data).await;

    let temp = originals::materialise(&bucket.durable, &key, &w.landing)
        .await
        .unwrap();

    assert!(temp.path().starts_with(&w.roots.landing));
    assert_eq!(temp.size(), data.len() as u64);
    assert_eq!(std::fs::read(temp.path()).unwrap(), data);
    let path = temp.path().to_path_buf();
    temp.remove().await.unwrap();
    assert!(!path.exists());
    assert!(files_below(&w.roots.landing).is_empty());
}

#[tokio::test]
async fn materialise_of_bytes_that_do_not_match_their_key_leaves_no_file() {
    let w = world();
    let bucket = Bucket::new();
    let key = StorageKey::original(ProjectId(7), &hash_of(b"the real bytes")).to_string();
    bucket.put(&key, b"other bytes entirely").await;

    let err = originals::materialise(&bucket.durable, &key, &w.landing)
        .await
        .unwrap_err();

    assert!(matches!(err, StorageError::ContentMismatch { .. }), "{err}");
    assert!(files_below(&w.roots.landing).is_empty());
}

const STILL: &str =
    "projects/7/derived/video/0123456789abcdef0123456789abcdef/stills/000012500.jpg";

#[tokio::test]
async fn materialise_still_copies_a_kept_video_still_into_a_landing_file_whatever_its_bytes() {
    let w: World = world();
    let bucket = Bucket::new();
    let data = pattern(300_000, 3);
    bucket.put(STILL, &data).await;

    let temp = originals::materialise_still(&bucket.durable, STILL, &w.landing)
        .await
        .unwrap();

    assert!(temp.path().starts_with(&w.roots.landing));
    assert_eq!(std::fs::read(temp.path()).unwrap(), data);
    temp.remove().await.unwrap();
    assert!(files_below(&w.roots.landing).is_empty());
}

#[tokio::test]
async fn materialise_still_refuses_every_other_key_and_fetches_nothing() {
    let w = world();
    let bucket = Bucket::new();
    let original = StorageKey::original(ProjectId(7), &hash_of(b"x")).to_string();
    for key in [
        original.as_str(),
        "projects/7/derived/thumbs/0123456789abcdef0123456789abcdef/grid_360.jpg",
        "projects/7/derived/video/0123456789abcdef0123456789abcdef/stills/12.jpg",
        "projects/7/derived/video/0123456789abcdef0123456789abcdef/posters/000012500.jpg",
        "landing/7/abc",
    ] {
        bucket.put(key, b"bytes").await;
        let err = originals::materialise_still(&bucket.durable, key, &w.landing)
            .await
            .unwrap_err();
        assert!(is_refused(&err), "{key}: {err}");
    }
    assert_eq!(bucket.gets(), 0);
    assert!(files_below(&w.roots.landing).is_empty());
}

#[tokio::test]
async fn materialise_still_of_a_missing_still_is_not_found_and_leaves_no_file() {
    let w = world();
    let bucket = Bucket::new();

    let err = originals::materialise_still(&bucket.durable, STILL, &w.landing)
        .await
        .unwrap_err();

    assert!(matches!(err, StorageError::NotFound { .. }), "{err}");
    assert!(files_below(&w.roots.landing).is_empty());
}

const UPLOAD: &str = "0123456789abcdef0123456789abcdef";

#[tokio::test]
async fn incoming_fetch_lands_a_direct_upload_with_and_without_an_extension() {
    let w = world();
    let bucket = Bucket::new();
    let data = pattern(50_000, 4);
    for name in ["0", "12.jpg", "3.heic", "4.cr3"] {
        let key = format!("incoming/my-lib_1/{UPLOAD}/{name}");
        bucket.put(&key, &data).await;

        let temp = incoming::fetch(&bucket.durable, &key, 1_000_000, &w.landing)
            .await
            .unwrap();

        assert_eq!(std::fs::read(temp.path()).unwrap(), data, "{key}");
        temp.remove().await.unwrap();
    }
}

#[tokio::test]
async fn incoming_fetch_refuses_a_key_of_another_form_before_any_download() {
    let w = world();
    let bucket = Bucket::new();
    let data = pattern(100, 4);
    let wrong_id = format!("incoming/lib/{}/0", &UPLOAD[1..]);
    let upper_id = format!("incoming/lib/{}/0", UPLOAD.to_uppercase());
    let long_slug = format!("incoming/{}/{UPLOAD}/0", "a".repeat(65));
    let keys = [
        format!("projects/7/originals/ab/{UPLOAD}"),
        format!("incoming/../{UPLOAD}/0"),
        format!("incoming/lib/{UPLOAD}/../0"),
        wrong_id,
        upper_id,
        long_slug,
        format!("incoming/Lib/{UPLOAD}/0"),
        format!("incoming//{UPLOAD}/0"),
        format!("incoming/lib/{UPLOAD}/x.jpg"),
        format!("incoming/lib/{UPLOAD}/0.JPG"),
        format!("incoming/lib/{UPLOAD}/0.toolong"),
        format!("incoming/lib/{UPLOAD}/0."),
        format!("incoming/lib/{UPLOAD}/0/extra"),
        format!("incoming/lib/{UPLOAD}"),
    ];
    for key in &keys {
        // a key with `..` or an empty part cannot be stored at all; the refusal must still come
        if StorePath::parse(key).is_ok() {
            bucket.put(key, &data).await;
        }
        let err = incoming::fetch(&bucket.durable, key, 1_000, &w.landing)
            .await
            .unwrap_err();
        assert!(is_refused(&err), "{key}: {err}");
    }
    assert_eq!(bucket.gets(), 0);
    assert!(files_below(&w.roots.landing).is_empty());
}

#[tokio::test]
async fn incoming_fetch_refuses_an_object_over_the_limit_before_any_download() {
    let w = world();
    let bucket = Bucket::new();
    let key = format!("incoming/lib/{UPLOAD}/0.jpg");
    bucket.put(&key, &pattern(1_000, 4)).await;

    let err = incoming::fetch(&bucket.durable, &key, 999, &w.landing)
        .await
        .unwrap_err();

    assert!(is_refused(&err), "{err}");
    assert_eq!(bucket.gets(), 0);
    let missing = format!("incoming/lib/{UPLOAD}/9.jpg");
    assert!(matches!(
        incoming::fetch(&bucket.durable, &missing, 999, &w.landing).await,
        Err(StorageError::NotFound { .. })
    ));
}
