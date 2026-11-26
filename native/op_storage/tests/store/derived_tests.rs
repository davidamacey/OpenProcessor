use std::fs;
use std::sync::Arc;
use std::time::{Duration, SystemTime};

use bytes::Bytes;
use futures_util::TryStreamExt;
use object_store::chunked::ChunkedStore;
use object_store::memory::InMemory;
use op_config::Env;
use op_storage::cache::DiskCache;
use op_storage::derived::{CACHE_MAX_BYTES_KEY, CACHE_ROOT_KEY, Derived};
use op_storage::durable::{Backend, Durable};
use op_storage::error::StorageError;
use op_storage::keys::{DerivedKind, ImageId, ProjectId, StorageKey};
use op_storage::originals::ByteRange;

use crate::support::{World, pattern, sha, world};

const DAY: Duration = Duration::from_secs(86_400);

fn derived(w: &World, cap: Option<u64>) -> Derived {
    let durable = Durable::from_store(Arc::new(InMemory::new()), Backend::Streamed, true);
    let cache = cap.map(|c| DiskCache::new(&w.base.join("cache"), c, DAY).unwrap());
    Derived::new(durable, cache)
}

fn image(photo: u128) -> ImageId {
    ImageId::parse(&format!("{photo:032x}")).unwrap()
}

fn thumb(photo: u128, name: &str) -> StorageKey {
    StorageKey::derived(ProjectId(1), DerivedKind::Thumbs, &image(photo), name).unwrap()
}

fn cache_file(w: &World, key: &StorageKey) -> std::path::PathBuf {
    w.base.join("cache").join(key.as_str())
}

#[tokio::test]
async fn derived_hands_out_the_durable_store_it_was_built_on() {
    let store = Arc::new(InMemory::new());
    let durable =
        Durable::from_store_named(store.clone(), Backend::Streamed, true, Some("b".to_owned()));
    let d = Derived::new(durable, None);
    assert_eq!(d.durable().bucket(), Some("b"));
    assert!(std::ptr::addr_eq(
        Arc::as_ptr(d.durable().store()),
        Arc::as_ptr(&store)
    ));
}

#[tokio::test]
async fn a_derived_file_is_written_read_replaced_and_deleted_by_prefix() {
    let w = world();
    let d = derived(&w, None);
    let key = thumb(42, "256.jpg");
    d.put(&key, Bytes::from_static(b"v1")).await.unwrap();
    assert_eq!(d.get(&key).await.unwrap(), "v1");
    d.put(&key, Bytes::from_static(b"v2 longer")).await.unwrap();
    assert_eq!(d.get(&key).await.unwrap(), "v2 longer");

    let other = thumb(4, "256.jpg");
    d.put(&other, Bytes::from_static(b"keep")).await.unwrap();
    let prefix = StorageKey::derived_prefix(ProjectId(1), DerivedKind::Thumbs, &image(42));
    assert_eq!(d.delete_prefix(&prefix).await.unwrap(), 1);
    assert!(matches!(
        d.get(&key).await,
        Err(StorageError::NotFound { .. })
    ));
    assert_eq!(d.get(&other).await.unwrap(), "keep");
    assert_eq!(d.delete_prefix(&prefix).await.unwrap(), 0);
}

#[tokio::test]
async fn delete_file_removes_one_file_and_leaves_its_sibling() {
    let w = world();
    let d = derived(&w, Some(1 << 20));
    let (gone, kept) = (thumb(7, "a.jpg"), thumb(7, "b.jpg"));
    d.put(&gone, Bytes::from_static(b"a")).await.unwrap();
    d.put(&kept, Bytes::from_static(b"b")).await.unwrap();
    d.get(&gone).await.unwrap();
    assert!(cache_file(&w, &gone).exists());

    d.delete_file(&gone).await.unwrap();
    d.delete_file(&gone).await.unwrap();

    assert!(matches!(
        d.get(&gone).await,
        Err(StorageError::NotFound { .. })
    ));
    assert!(!cache_file(&w, &gone).exists());
    assert_eq!(d.get(&kept).await.unwrap(), "b");
    for refused in ["landing/1/abc", "projects/1/originals/ab/cd"] {
        let key = StorageKey::parse(refused).unwrap();
        assert!(matches!(
            d.delete_file(&key).await,
            Err(StorageError::Refused { .. })
        ));
    }
}

#[tokio::test]
async fn sidecar_and_video_files_are_derived_files_and_an_unknown_kind_is_refused() {
    let w = world();
    let d = derived(&w, None);
    for name in [
        "projects/12/derived/sidecars/photos/a.xmp",
        "projects/12/derived/video/0123/play.mp4",
    ] {
        let key = StorageKey::parse(name).unwrap();
        d.put(&key, Bytes::from_static(b"x")).await.unwrap();
        d.delete_file(&key).await.unwrap();
        assert!(matches!(
            d.get(&key).await,
            Err(StorageError::NotFound { .. })
        ));
    }
    let unknown = StorageKey::parse("projects/12/derived/albums/photos/a.xmp").unwrap();
    assert!(matches!(
        d.delete_file(&unknown).await,
        Err(StorageError::Refused { .. })
    ));
}

fn crop(photo: u128, name: &str) -> StorageKey {
    StorageKey::derived(ProjectId(1), DerivedKind::Crops, &image(photo), name).unwrap()
}

#[tokio::test]
async fn delete_box_removes_every_variant_of_one_box_and_nothing_else() {
    let w = world();
    let d = derived(&w, Some(1 << 20));
    let box_id = "0123456789abcdef";
    let gone = [
        crop(7, &format!("{box_id}_0.jpg")),
        crop(7, &format!("{box_id}_89abcdef.jpg")),
        crop(7, &format!("{box_id}_00000400.jpg")),
    ];
    let kept = [
        crop(7, "fedcba9876543210_0.jpg"),
        crop(8, &format!("{box_id}_0.jpg")),
        thumb(7, &format!("{box_id}_0.jpg")),
    ];
    for key in gone.iter().chain(&kept) {
        d.put(key, Bytes::from_static(b"x")).await.unwrap();
        d.get(key).await.unwrap();
    }

    let prefix = StorageKey::derived_prefix(ProjectId(1), DerivedKind::Crops, &image(7));
    assert_eq!(d.delete_box(&prefix, box_id).await.unwrap(), 3);
    assert_eq!(d.delete_box(&prefix, box_id).await.unwrap(), 0);

    for key in &gone {
        assert!(matches!(
            d.get(key).await,
            Err(StorageError::NotFound { .. })
        ));
        assert!(!cache_file(&w, key).exists());
    }
    for key in &kept {
        assert_eq!(d.get(key).await.unwrap(), "x");
    }
}

#[tokio::test]
async fn only_derived_keys_are_accepted() {
    let w = world();
    let d = derived(&w, None);
    let original = StorageKey::parse("projects/1/originals/ab/cd").unwrap();
    let unknown_kind = StorageKey::parse("projects/1/derived/other/1/x").unwrap();
    for key in [&original, &unknown_kind] {
        let err = d.put(key, Bytes::new()).await.unwrap_err();
        assert!(matches!(err, StorageError::Refused { .. }), "{err}");
        assert!(d.get(key).await.is_err());
    }
    let whole_project = StorageKey::parse("projects/1/originals").unwrap();
    assert!(matches!(
        d.delete_prefix(&whole_project).await,
        Err(StorageError::Refused { .. })
    ));
    let all_derived = StorageKey::parse("projects/1/derived").unwrap();
    assert_eq!(d.delete_prefix(&all_derived).await.unwrap(), 0);
}

#[tokio::test]
async fn a_cached_file_is_served_from_disk_while_the_store_says_it_is_current() {
    let w = world();
    let d = derived(&w, Some(1 << 20));
    let key = thumb(1, "a.jpg");
    d.put(&key, Bytes::from_static(b"the real bytes"))
        .await
        .unwrap();
    assert_eq!(d.get(&key).await.unwrap(), "the real bytes");

    // Change the cached body in place: it is what a hit serves.
    let path = cache_file(&w, &key);
    let mut raw = fs::read(&path).unwrap();
    let n = raw.len();
    raw[n - 5..].copy_from_slice(b"CACHE");
    fs::write(&path, raw).unwrap();
    assert_eq!(d.get(&key).await.unwrap(), "the real CACHE");
}

#[tokio::test]
async fn a_replaced_file_is_never_served_from_the_cache() {
    let w = world();
    let d = derived(&w, Some(1 << 20));
    let key = thumb(1, "a.jpg");
    d.put(&key, Bytes::from_static(b"old")).await.unwrap();
    assert_eq!(d.get(&key).await.unwrap(), "old");
    d.put(&key, Bytes::from_static(b"new")).await.unwrap();
    assert_eq!(d.get(&key).await.unwrap(), "new");
}

#[tokio::test]
async fn a_file_erased_behind_the_cache_is_not_served_and_its_copy_is_dropped() {
    let w = world();
    let durable = Durable::from_store(Arc::new(InMemory::new()), Backend::Streamed, true);
    let cache = DiskCache::new(&w.base.join("cache"), 1 << 20, DAY).unwrap();
    let writer = Derived::new(durable.clone(), None);
    let reader = Derived::new(durable, Some(cache));
    let key = thumb(1, "a.jpg");
    writer
        .put(&key, Bytes::from_static(b"secret"))
        .await
        .unwrap();
    assert_eq!(reader.get(&key).await.unwrap(), "secret");
    assert!(cache_file(&w, &key).exists());

    let prefix = StorageKey::derived_prefix(ProjectId(1), DerivedKind::Thumbs, &image(1));
    writer.delete_prefix(&prefix).await.unwrap();

    assert!(matches!(
        reader.get(&key).await,
        Err(StorageError::NotFound { .. })
    ));
    assert!(!cache_file(&w, &key).exists());
}

#[tokio::test]
async fn deleting_by_prefix_empties_this_processs_cache_for_it() {
    let w = world();
    let d = derived(&w, Some(1 << 20));
    let key = thumb(1, "a.jpg");
    d.put(&key, Bytes::from_static(b"x")).await.unwrap();
    d.get(&key).await.unwrap();
    assert!(cache_file(&w, &key).exists());
    d.delete_prefix(&StorageKey::derived_prefix(
        ProjectId(1),
        DerivedKind::Thumbs,
        &image(1),
    ))
    .await
    .unwrap();
    assert!(!cache_file(&w, &key).exists());
}

#[tokio::test]
async fn the_cache_evicts_the_files_read_longest_ago_at_its_cap() {
    let w = world();
    let cache = DiskCache::new(&w.base.join("cache"), 3_600, DAY).unwrap();
    let d = Derived::new(
        Durable::from_store(Arc::new(InMemory::new()), Backend::Streamed, true),
        Some(cache),
    );
    let body = Bytes::from(vec![b'x'; 1_000]);
    let keys: Vec<StorageKey> = (1..=3).map(|i| thumb(i, "a.jpg")).collect();
    for key in &keys {
        d.put(key, body.clone()).await.unwrap();
        d.get(key).await.unwrap();
    }
    // Make the first file the oldest read and the second the next, then read the first again.
    let now = SystemTime::now();
    for (i, key) in keys.iter().enumerate() {
        let f = fs::File::options()
            .write(true)
            .open(cache_file(&w, key))
            .unwrap();
        let read_at = now - Duration::from_secs(100 - 10 * i as u64);
        f.set_times(fs::FileTimes::new().set_accessed(read_at))
            .unwrap();
    }
    d.get(&keys[0]).await.unwrap();

    let fourth = thumb(4, "a.jpg");
    d.put(&fourth, body.clone()).await.unwrap();
    d.get(&fourth).await.unwrap();

    assert!(
        !cache_file(&w, &keys[1]).exists(),
        "the file read longest ago goes"
    );
    for kept in [&keys[0], &keys[2], &fourth] {
        assert!(cache_file(&w, kept).exists(), "{kept}");
    }
}

fn s3_durable(w: &World) -> Durable {
    let env = Env::from_pairs([("OP_STORAGE_URL", "s3://photos")]);
    Durable::from_settings(&env, &w.roots).unwrap()
}

#[test]
fn an_s3_store_with_a_cache_needs_its_own_cache_root_and_creates_nothing_in_landing() {
    let w = world();
    let err = Derived::from_settings(&Env::from_pairs([("X", "1")]), s3_durable(&w))
        .unwrap_err()
        .to_string();
    assert!(err.contains(CACHE_ROOT_KEY), "{err}");

    let root = w.base.join("derived_cache");
    let env = Env::from_pairs([(CACHE_ROOT_KEY, root.to_str().unwrap())]);
    Derived::from_settings(&env, s3_durable(&w)).unwrap();
    let zero_age = Env::from_pairs([
        (CACHE_ROOT_KEY, root.to_str().unwrap()),
        ("OP_STORAGE_CACHE_MAX_AGE_S", "0"),
    ]);
    let err = Derived::from_settings(&zero_age, s3_durable(&w))
        .unwrap_err()
        .to_string();
    assert!(err.contains("OP_STORAGE_CACHE_MAX_AGE_S"), "{err}");
    assert!(root.is_dir());
    assert_eq!(fs::read_dir(w.base.join("landing")).unwrap().count(), 0);
}

#[test]
fn the_cache_root_is_ignored_for_a_local_store_or_a_zero_cap() {
    let w = world();
    let local = Durable::from_store(Arc::new(InMemory::new()), Backend::Streamed, false);
    Derived::from_settings(&Env::from_pairs([("X", "1")]), local).unwrap();
    let off = Env::from_pairs([(CACHE_MAX_BYTES_KEY, "0")]);
    Derived::from_settings(&off, s3_durable(&w)).unwrap();
    assert_eq!(fs::read_dir(w.base.join("landing")).unwrap().count(), 0);
}

fn age_file(path: &std::path::Path, by: Duration) {
    let f = fs::File::options().write(true).open(path).unwrap();
    f.set_modified(SystemTime::now() - by).unwrap();
}

fn shared_cache(w: &World, max_age: Duration) -> DiskCache {
    DiskCache::new(&w.base.join("cache"), 1 << 20, max_age).unwrap()
}

#[tokio::test]
async fn erasing_through_one_process_removes_the_copy_every_process_of_the_host_shares() {
    let w = world();
    let durable = Durable::from_store(Arc::new(InMemory::new()), Backend::Streamed, true);
    let first = Derived::new(durable.clone(), Some(shared_cache(&w, DAY)));
    let second = Derived::new(durable, Some(shared_cache(&w, DAY)));
    let key = thumb(1, "a.jpg");
    first.put(&key, Bytes::from_static(b"face")).await.unwrap();
    first.get(&key).await.unwrap();
    assert!(cache_file(&w, &key).exists());

    let prefix = StorageKey::derived_prefix(ProjectId(1), DerivedKind::Thumbs, &image(1));
    second.delete_prefix(&prefix).await.unwrap();

    assert!(!cache_file(&w, &key).exists(), "the shared copy is gone");
    assert!(matches!(
        first.get(&key).await,
        Err(StorageError::NotFound { .. })
    ));
}

#[tokio::test]
async fn a_file_older_than_the_max_age_is_removed_by_the_scan() {
    let w = world();
    let durable = Durable::from_store(Arc::new(InMemory::new()), Backend::Streamed, true);
    let d = Derived::new(durable, Some(shared_cache(&w, Duration::from_secs(1_000))));
    let (old, young) = (thumb(1, "a.jpg"), thumb(2, "a.jpg"));
    for key in [&old, &young] {
        d.put(key, Bytes::from_static(b"x")).await.unwrap();
        d.get(key).await.unwrap();
    }
    age_file(&cache_file(&w, &old), Duration::from_secs(2_000));

    // Another process's scan, over the same directory, with room to spare under the cap.
    shared_cache(&w, Duration::from_secs(1_000)).evict().await;

    assert!(!cache_file(&w, &old).exists());
    assert!(cache_file(&w, &young).exists());
}

#[tokio::test]
async fn a_read_of_an_older_file_confirms_it_with_the_store_and_rewrites_it() {
    let w = world();
    let d = Derived::new(
        Durable::from_store(Arc::new(InMemory::new()), Backend::Streamed, true),
        Some(shared_cache(&w, Duration::from_secs(1_000))),
    );
    let key = thumb(1, "a.jpg");
    d.put(&key, Bytes::from_static(b"photo")).await.unwrap();
    d.get(&key).await.unwrap();
    let path = cache_file(&w, &key);
    age_file(&path, Duration::from_secs(2_000));

    assert_eq!(d.get(&key).await.unwrap(), "photo");

    let age = SystemTime::now()
        .duration_since(fs::metadata(&path).unwrap().modified().unwrap())
        .unwrap();
    assert!(
        age < Duration::from_secs(1_000),
        "rewritten, now {age:?} old"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn processes_writing_reading_and_evicting_in_one_directory_never_see_a_bad_file() {
    let w = world();
    let durable = Durable::from_store(Arc::new(InMemory::new()), Backend::Streamed, true);
    let caches: Vec<Arc<Derived>> = (0..2)
        .map(|_| {
            let cache = DiskCache::new(&w.base.join("cache"), 4_500, DAY).unwrap();
            Arc::new(Derived::new(durable.clone(), Some(cache)))
        })
        .collect();
    let body = |i: i64| Bytes::from(vec![u8::try_from(i).unwrap(); 1_000]);
    let mut tasks = tokio::task::JoinSet::new();
    for who in 0..4_usize {
        let d = Arc::clone(&caches[who % 2]);
        tasks.spawn(async move {
            for round in 0..40_i64 {
                let i = (round + who as i64) % 8 + 1;
                let key = thumb(i.unsigned_abs().into(), "a.jpg");
                d.put(&key, body(i)).await.unwrap();
                assert_eq!(d.get(&key).await.unwrap(), body(i), "key {i}");
            }
        });
    }
    while let Some(done) = tasks.join_next().await {
        done.unwrap();
    }
    let leftovers = fs::read_dir(
        w.base
            .join("cache")
            .join(format!("projects/1/derived/thumbs/{}", image(1))),
    )
    .map(|d| {
        d.flatten()
            .filter(|e| e.file_name().to_string_lossy().ends_with(".tmp"))
            .count()
    })
    .unwrap_or(0);
    assert_eq!(leftovers, 0);
}

/// Derived files in a store that returns its bodies in 64 KiB chunks.
fn chunked() -> Derived {
    let store = ChunkedStore::new(Arc::new(InMemory::new()), 64 * 1024);
    let durable = Durable::from_store(Arc::new(store), Backend::Streamed, true);
    Derived::new(durable, None)
}

fn export(name: &str) -> StorageKey {
    StorageKey::derived(ProjectId(1), DerivedKind::Exports, &image(5), name).unwrap()
}

#[tokio::test]
async fn a_20_mib_export_streams_in_chunks_with_its_size_and_a_head_gives_the_size() {
    let d = chunked();
    let data = pattern(20 * 1024 * 1024, 6);
    let key = export("run.zip");
    d.put(&key, Bytes::from(data.clone())).await.unwrap();

    assert_eq!(d.head(&key).await.unwrap(), data.len() as u64);
    let stream = d.stream(&key, None).await.unwrap();
    assert_eq!(stream.total, data.len() as u64);
    assert_eq!(stream.served, 0..data.len() as u64);
    let chunks: Vec<Bytes> = stream.body.try_collect().await.unwrap();
    assert!(chunks.len() >= 100, "{} chunks", chunks.len());
    assert_eq!(chunks.concat(), data);
}

#[tokio::test]
async fn a_range_of_an_export_is_exactly_those_bytes_and_a_start_past_the_end_is_refused() {
    let d = chunked();
    let data = pattern(5_000, 1);
    let key = export("run.zip");
    d.put(&key, Bytes::from(data.clone())).await.unwrap();

    let stream = d
        .stream(
            &key,
            Some(ByteRange::Span {
                start: 100,
                end_inclusive: Some(199),
            }),
        )
        .await
        .unwrap();
    assert_eq!((stream.total, stream.served.clone()), (5_000, 100..200));
    let chunks: Vec<Bytes> = stream.body.try_collect().await.unwrap();
    assert_eq!(chunks.concat(), data[100..200]);

    let last = d.stream(&key, Some(ByteRange::Suffix(50))).await.unwrap();
    assert_eq!(last.served, 4_950..5_000);

    let past = ByteRange::Span {
        start: 5_000,
        end_inclusive: None,
    };
    let err = d.stream(&key, Some(past)).await.unwrap_err();
    assert!(
        matches!(err, StorageError::RangeNotSatisfiable { total: 5_000, .. }),
        "{err}"
    );
}

#[tokio::test]
async fn stream_and_head_of_a_missing_file_are_not_found_and_other_keys_are_refused() {
    let d = chunked();
    let missing = export("absent.zip");
    assert!(matches!(
        d.head(&missing).await,
        Err(StorageError::NotFound { .. })
    ));
    assert!(matches!(
        d.stream(&missing, None).await,
        Err(StorageError::NotFound { .. })
    ));

    let original = StorageKey::original(ProjectId(1), &sha(b"x"));
    let landing = StorageKey::landing(ProjectId(1), &sha(b"x"), uuid::Uuid::from_u128(1), 0);
    for key in [original, landing] {
        assert!(
            matches!(d.head(&key).await, Err(StorageError::Refused { .. })),
            "{key}"
        );
        assert!(
            matches!(
                d.stream(&key, None).await,
                Err(StorageError::Refused { .. })
            ),
            "{key}"
        );
    }
}

#[tokio::test]
async fn a_sidecar_is_stored_read_back_and_deleted_and_an_unknown_kind_is_refused() {
    let d = chunked();
    let key =
        StorageKey::derived(ProjectId(1), DerivedKind::Sidecars, &image(9), "IMG.xmp").unwrap();
    d.put(&key, Bytes::from_static(b"<xmp/>")).await.unwrap();
    assert_eq!(d.get(&key).await.unwrap(), "<xmp/>");
    d.delete_file(&key).await.unwrap();
    assert!(matches!(
        d.get(&key).await,
        Err(StorageError::NotFound { .. })
    ));

    let unknown =
        StorageKey::parse(&format!("projects/1/derived/bogus/{}/IMG.xmp", image(9))).unwrap();
    assert!(matches!(
        d.put(&unknown, Bytes::from_static(b"x")).await,
        Err(StorageError::Refused { .. })
    ));
}
