//! The seeded photo store the browse test and the browse bench share: one place that makes the rows,
//! so the bench times the same shape the test checks.

#![expect(
    clippy::unwrap_used,
    reason = "clippy.toml allows unwrap only inside #[test] functions; the seeding helper panics on a broken fixture"
)]

use std::path::PathBuf;

use op_phone_core::store::{Reader, Store, StoreError, photos};
use op_phone_core::wire::{Media, PhotoRow};
use tempfile::TempDir;

pub fn photo(n: u32, months: u32, undated_from: u32) -> PhotoRow {
    let taken_local = (n < undated_from).then(|| {
        let month = n % months;
        let (year, mo) = (2023 + month / 12, 1 + month % 12);
        let day = 1 + (n / 7) % 28;
        // Three hours only, so many photos share one capture time and the image id breaks the tie.
        let hour = n % 3;
        format!("{year:04}-{mo:02}-{day:02}T{hour:02}:00:00")
    });
    PhotoRow {
        image_id: format!("p{n:06}"),
        aspect: 1.5,
        thumbhash: None,
        taken_local,
        taken_utc: None,
        favourite: n.is_multiple_of(7),
        in_timeline: !n.is_multiple_of(50),
        media: Media::Photo,
        duration_s: None,
        stack_id: None,
        stack_pick: None,
        badges: Vec::new(),
        alt: "Photo".into(),
        updated: "2026-12-01T10:00:00Z".into(),
        hdr_kind: None,
        content_etag: None,
    }
}

/// A file store with `photo_count` photos written, its reader, and the rows; `ANALYZE` has run.
pub fn seeded_photos(
    photo_count: u32,
    months: u32,
    undated_from: u32,
) -> (TempDir, PathBuf, Store, Reader, Vec<PhotoRow>) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("phone.sqlite");
    let mut store = Store::open(&path).unwrap();
    let reader = Store::open_reader(&path).unwrap();
    let all: Vec<PhotoRow> = (0..photo_count)
        .map(|n| photo(n, months, undated_from))
        .collect();
    store
        .write::<_, StoreError>(|tx| {
            for p in &all {
                photos::upsert(tx, p)?;
            }
            Ok(())
        })
        .unwrap();
    store.conn().execute_batch("ANALYZE").unwrap();
    (dir, path, store, reader, all)
}
