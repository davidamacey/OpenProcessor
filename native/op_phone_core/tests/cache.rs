//! The picture cache: the cap, least-recently-used eviction, withdrawn photos and a hostile id.

use op_phone_core::cache::{Cache, CacheError, Variant};
use tempfile::TempDir;

fn bytes(n: usize) -> Vec<u8> {
    vec![7; n]
}

#[test]
fn the_cache_never_exceeds_its_cap_and_evicts_the_least_recently_used() {
    let dir = TempDir::new().unwrap();
    let cache = Cache::open(dir.path(), 1000).unwrap();
    cache.put(Variant::Thumbnail, "a", &bytes(400)).unwrap();
    cache.put(Variant::Thumbnail, "b", &bytes(400)).unwrap();
    // Opening `a` makes `b` the oldest.
    assert!(cache.get(Variant::Thumbnail, "a").unwrap().is_some());
    cache.put(Variant::Preview, "c", &bytes(400)).unwrap();

    assert!(cache.used_bytes() <= 1000, "{}", cache.used_bytes());
    assert!(
        cache.get(Variant::Thumbnail, "b").unwrap().is_none(),
        "b was the oldest"
    );
    assert!(cache.get(Variant::Thumbnail, "a").unwrap().is_some());
    assert!(cache.get(Variant::Preview, "c").unwrap().is_some());
    for n in 0..50 {
        cache
            .put(Variant::Preview, &format!("x{n}"), &bytes(300))
            .unwrap();
        assert!(cache.used_bytes() <= 1000);
    }
}

#[test]
fn a_picture_larger_than_the_cap_is_not_stored() {
    let dir = TempDir::new().unwrap();
    let cache = Cache::open(dir.path(), 100).unwrap();
    assert!(
        cache
            .put(Variant::Preview, "big", &bytes(101))
            .unwrap()
            .is_none()
    );
    assert_eq!(cache.used_bytes(), 0);
}

#[test]
fn a_withdrawn_photos_files_are_removed_and_a_reset_removes_all() {
    let dir = TempDir::new().unwrap();
    let cache = Cache::open(dir.path(), 10_000).unwrap();
    let thumb = cache
        .put(Variant::Thumbnail, "p1", &bytes(10))
        .unwrap()
        .unwrap();
    let preview = cache
        .put(Variant::Preview, "p1", &bytes(20))
        .unwrap()
        .unwrap();
    let other = cache
        .put(Variant::Thumbnail, "p2", &bytes(30))
        .unwrap()
        .unwrap();
    cache.remove_photo("p1").unwrap();
    assert!(!thumb.exists() && !preview.exists() && other.exists());
    assert_eq!(cache.used_bytes(), 30);
    cache.clear().unwrap();
    assert!(!other.exists());
    assert_eq!(cache.used_bytes(), 0);
}

#[test]
fn the_cache_is_indexed_again_from_its_folder_and_lowering_the_cap_evicts() {
    let dir = TempDir::new().unwrap();
    {
        let cache = Cache::open(dir.path(), 10_000).unwrap();
        for id in ["a", "b", "c"] {
            cache.put(Variant::Thumbnail, id, &bytes(100)).unwrap();
        }
    }
    let cache = Cache::open(dir.path(), 10_000).unwrap();
    assert_eq!(cache.used_bytes(), 300);
    cache.set_cap(150).unwrap();
    assert!(cache.used_bytes() <= 150);
    let reopened = Cache::open(dir.path(), 120).unwrap();
    assert!(reopened.used_bytes() <= 120);
}

#[test]
fn an_id_that_could_leave_the_folder_is_refused() {
    let dir = TempDir::new().unwrap();
    let cache = Cache::open(dir.path(), 1000).unwrap();
    for bad in ["../x", "a/b", "", "a b", "x.y"] {
        assert!(
            matches!(
                cache.put(Variant::Preview, bad, b"x"),
                Err(CacheError::BadId(_))
            ),
            "{bad:?}"
        );
    }
    assert!(!dir.path().join("x").exists());
}
