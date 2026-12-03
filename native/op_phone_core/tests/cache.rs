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

#[test]
fn an_original_larger_than_the_cap_is_kept_as_the_only_entry_until_the_next_one_arrives() {
    let dir = TempDir::new().unwrap();
    let cache = Cache::open_for(dir.path(), 100, &Variant::ORIGINALS).unwrap();
    let first = cache.put(Variant::Original, "a", &bytes(300)).unwrap();
    assert!(
        first.is_some(),
        "an original is kept though it alone exceeds the cap"
    );
    assert_eq!(cache.used_bytes(), 300);
    let second = cache.put(Variant::Original, "b", &bytes(250)).unwrap();
    assert!(second.is_some());
    assert!(
        cache.get(Variant::Original, "a").unwrap().is_none(),
        "the older one left"
    );
    assert!(cache.get(Variant::Original, "b").unwrap().is_some());
    assert_eq!(cache.used_bytes(), 250);
    // A small one next to the large one: the large one is the oldest and goes.
    cache.put(Variant::Motion, "c", &bytes(40)).unwrap();
    assert!(cache.get(Variant::Original, "b").unwrap().is_none());
    assert_eq!(cache.used_bytes(), 40);
}

#[test]
fn a_download_is_adopted_with_its_content_type_and_a_withdrawn_photo_takes_every_file_with_it() {
    let dir = TempDir::new().unwrap();
    let cache = Cache::open_for(dir.path(), 1_000_000, &Variant::ORIGINALS).unwrap();
    let partial = cache.partial_path(Variant::Original, "p1").unwrap();
    std::fs::write(&partial, bytes(500)).unwrap();
    let path = cache
        .adopt(Variant::Original, "p1", &partial, Some("image/heic"))
        .unwrap();
    assert!(path.is_file() && !partial.exists());
    assert_eq!(cache.used_bytes(), 500);
    assert_eq!(
        cache.content_type(Variant::Original, "p1").as_deref(),
        Some("image/heic")
    );
    cache.put(Variant::Motion, "p1", &bytes(10)).unwrap();
    cache.put(Variant::Edited, "p1", &bytes(10)).unwrap();
    let half = cache.partial_path(Variant::Motion, "p2").unwrap();
    std::fs::write(&half, bytes(5)).unwrap();
    let other = cache.partial_path(Variant::Edited, "p1").unwrap();
    std::fs::write(&other, bytes(5)).unwrap();

    cache.remove_photo("p1").unwrap();

    for variant in Variant::ORIGINALS {
        assert!(cache.get(variant, "p1").unwrap().is_none());
    }
    assert_eq!(cache.used_bytes(), 0);
    assert!(
        !other.exists(),
        "the half file of the withdrawn photo is removed"
    );
    assert!(half.exists(), "another photo's half file stays");
    assert_eq!(cache.content_type(Variant::Original, "p1"), None);

    cache.clear().unwrap();
    assert!(!half.exists(), "a reset removes every half file");
}

#[test]
fn a_reopened_originals_cache_keeps_its_files_and_its_half_files() {
    let dir = TempDir::new().unwrap();
    {
        let cache = Cache::open_for(dir.path(), 1_000_000, &Variant::ORIGINALS).unwrap();
        cache.put(Variant::Original, "p1", &bytes(30)).unwrap();
        let half = cache.partial_path(Variant::Edited, "p2").unwrap();
        std::fs::write(&half, bytes(5)).unwrap();
    }
    let cache = Cache::open_for(dir.path(), 1_000_000, &Variant::ORIGINALS).unwrap();
    assert_eq!(cache.used_bytes(), 30);
    assert!(cache.get(Variant::Original, "p1").unwrap().is_some());
    assert!(
        cache.partial_path(Variant::Edited, "p2").unwrap().exists(),
        "the half file survives a restart, so the next call resumes it"
    );
}
