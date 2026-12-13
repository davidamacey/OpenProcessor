//! The order of a describe batch: the album record before any photo that names it.
//!
//! The server refuses a photo whose album it does not know (`UNKNOWN_ALBUM`, "send the album before
//! its photos"), and it knows the albums of this batch and of earlier ones. A batch is refused
//! item by item, so a photo sent with no album record before it in its own batch is lost for that
//! batch. Every batch built here therefore opens with the albums its photos name.

use std::collections::HashSet;

use crate::wire::{ImportItem, MAX_IMPORT_ITEMS};

/// The longest album title the server takes (`ImportItem.title`).
const MAX_TITLE_CHARS: usize = 200;

fn album_record(title: &str) -> ImportItem {
    ImportItem {
        subject_kind: "album".to_owned(),
        source_ref: title.to_owned(),
        image_id: None,
        title: Some(title.chars().take(MAX_TITLE_CHARS).collect()),
        taken_local: None,
        offset_minutes: None,
        taken_utc: None,
        albums: None,
        favourite: None,
        archived: None,
        description: None,
        latitude: None,
        longitude: None,
        altitude_m: None,
        place_is_estimate: false,
    }
}

/// Batches of at most [`MAX_IMPORT_ITEMS`] items for these photo items, in order. Each batch holds the
/// album records its photos name first, each album once, then the photos. An album named in
/// several batches is sent in each of them, so no batch depends on another.
#[must_use]
pub fn batches(photos: Vec<ImportItem>) -> Vec<Vec<ImportItem>> {
    let mut out = Vec::new();
    let mut albums: Vec<ImportItem> = Vec::new();
    let mut named: HashSet<String> = HashSet::new();
    let mut chunk: Vec<ImportItem> = Vec::new();
    for photo in photos {
        let new = photo
            .albums
            .iter()
            .flatten()
            .filter(|title| !named.contains(*title))
            .collect::<HashSet<_>>()
            .len();
        if !chunk.is_empty() && albums.len() + new + chunk.len() + 1 > MAX_IMPORT_ITEMS {
            out.push(close(&mut albums, &mut chunk));
            named.clear();
        }
        for title in photo.albums.iter().flatten() {
            if named.insert(title.clone()) {
                albums.push(album_record(title));
            }
        }
        chunk.push(photo);
    }
    if !chunk.is_empty() {
        out.push(close(&mut albums, &mut chunk));
    }
    out
}

fn close(albums: &mut Vec<ImportItem>, chunk: &mut Vec<ImportItem>) -> Vec<ImportItem> {
    let mut batch = std::mem::take(albums);
    batch.append(chunk);
    batch
}
