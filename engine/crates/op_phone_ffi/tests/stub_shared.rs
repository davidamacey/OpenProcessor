//! The shared albums over the stub server: the examples of the contract after a sync, read-only,
//! and their pictures through the share.

#![expect(
    clippy::unwrap_used,
    reason = "the helper panics on a broken fixture; clippy.toml allows unwrap only inside #[test] functions"
)]

use std::sync::Arc;

use op_phone_ffi::{CancelToken, Core, PictureKind, ShareDetails, StubScenario};
use tempfile::TempDir;

const DEVICE: &str = "6f1c2d3e-4a5b-4c6d-8e7f-9a0b1c2d3e4f";

fn open(dir: &TempDir, scenario: StubScenario) -> Arc<Core> {
    Core::open_stub(
        dir.path().join("data").to_string_lossy().into_owned(),
        dir.path().join("caches").to_string_lossy().into_owned(),
        DEVICE.into(),
        scenario,
    )
    .unwrap()
}

#[tokio::test]
async fn a_sync_brings_the_shared_album_and_its_photo() {
    let dir = TempDir::new().unwrap();
    let core = open(&dir, StubScenario::Full);
    let shared = core.shared_albums();
    assert!(shared.albums_page(None, 50).unwrap().albums.is_empty());

    core.sync_engine().sync(CancelToken::new()).await.unwrap();

    let page = shared.albums_page(None, 50).unwrap();
    assert_eq!(page.next, None);
    let album = &page.albums[0];
    assert_eq!(album.name, "Trip to Lisbon");
    assert_eq!(album.details, ShareDetails::Coarse);
    assert!(album.allow_download);
    assert_eq!(album.shared_by.as_deref(), Some("Ana"));
    let same = shared
        .album(album.share_id.clone(), album.album_id.clone())
        .unwrap();
    assert_eq!(same.as_ref(), Some(album));
    assert!(
        shared
            .album("nope".into(), "nope".into())
            .unwrap()
            .is_none()
    );

    let photos = shared
        .album_page(album.share_id.clone(), album.album_id.clone(), None, 50)
        .unwrap();
    assert_eq!(photos.photos.len(), 1);
    assert_eq!(photos.photos[0].place.as_deref(), Some("Lisbon, Portugal"));
    assert_eq!(
        photos.photos[0].file_name, None,
        "coarse keeps no file name"
    );

    for kind in [PictureKind::Thumbnail, PictureKind::Preview] {
        let path = shared
            .picture(
                album.share_id.clone(),
                photos.photos[0].image_id.clone(),
                kind,
                CancelToken::new(),
            )
            .await
            .unwrap();
        assert!(std::path::Path::new(&path).exists());
    }
}

#[tokio::test]
async fn an_empty_library_has_no_shared_albums() {
    let dir = TempDir::new().unwrap();
    let core = open(&dir, StubScenario::Empty);
    core.sync_engine().sync(CancelToken::new()).await.unwrap();
    assert!(
        core.shared_albums()
            .albums_page(None, 50)
            .unwrap()
            .albums
            .is_empty()
    );
}
