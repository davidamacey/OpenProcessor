//! The order of a describe batch: the album record comes before any photo that names it.

use op_phone_core::import_batches::batches;
use op_phone_core::wire::{ImportItem, MAX_IMPORT_ITEMS};

fn photo(name: &str, albums: &[&str]) -> ImportItem {
    ImportItem {
        subject_kind: "photo".into(),
        source_ref: format!("dev/{name}"),
        image_id: Some(format!("{name:0>32}")),
        title: None,
        taken_local: None,
        offset_minutes: None,
        taken_utc: None,
        albums: (!albums.is_empty()).then(|| albums.iter().map(|a| (*a).to_owned()).collect()),
        favourite: None,
        archived: None,
        description: None,
        latitude: None,
        longitude: None,
        altitude_m: None,
        place_is_estimate: false,
    }
}

/// Every photo of every batch has the albums it names earlier in the same batch.
fn assert_albums_first(all: &[Vec<ImportItem>]) {
    for batch in all {
        assert!(batch.len() <= MAX_IMPORT_ITEMS);
        let mut known = std::collections::HashSet::new();
        for item in batch {
            if item.subject_kind == "album" {
                assert!(known.insert(item.source_ref.clone()), "an album twice");
            } else {
                for album in item.albums.iter().flatten() {
                    assert!(
                        known.contains(album),
                        "{album} not before {}",
                        item.source_ref
                    );
                }
            }
        }
    }
}

#[test]
fn a_photo_in_an_album_follows_the_album_record() {
    let all = batches(vec![photo("a", &["Trip"]), photo("b", &["Trip", "Home"])]);
    assert_eq!(all.len(), 1);
    let kinds: Vec<&str> = all[0].iter().map(|i| i.subject_kind.as_str()).collect();
    assert_eq!(kinds[..2], ["album", "album"], "albums first, each once");
    assert_eq!(kinds[2..], ["photo", "photo"]);
    let trip = all[0].iter().find(|i| i.source_ref == "Trip").unwrap();
    assert_eq!(trip.title.as_deref(), Some("Trip"));
    assert_albums_first(&all);
}

#[test]
fn photos_in_no_album_send_no_album_record() {
    let all = batches(vec![photo("a", &[]), photo("b", &[])]);
    assert_eq!(all.len(), 1);
    assert!(all[0].iter().all(|i| i.subject_kind == "photo"));
    assert!(batches(Vec::new()).is_empty());
}

#[test]
fn a_long_title_is_cut_for_the_title_and_kept_whole_as_the_reference() {
    let long = "x".repeat(300);
    let all = batches(vec![photo("a", &[long.as_str()])]);
    let album = &all[0][0];
    assert_eq!(album.source_ref, long);
    assert_eq!(album.title.as_ref().unwrap().chars().count(), 200);
}

#[test]
fn every_batch_of_a_long_list_carries_the_albums_of_its_own_photos() {
    let photos: Vec<ImportItem> = (0..1300)
        .map(|n| {
            photo(
                &format!("p{n}"),
                &["Everything", &format!("Album {}", n % 40)],
            )
        })
        .collect();
    let all = batches(photos);
    assert!(all.len() >= 3, "{} batches", all.len());
    assert_albums_first(&all);
    let photos_sent: usize = all
        .iter()
        .map(|b| b.iter().filter(|i| i.subject_kind == "photo").count())
        .sum();
    assert_eq!(photos_sent, 1300, "no photo is lost or doubled");
}
