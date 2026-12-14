//! The browse object over the stub server: the examples of the contract after a sync, and the
//! change signal.

#![expect(
    clippy::unwrap_used,
    reason = "the helper panics on a broken fixture; clippy.toml allows unwrap only inside #[test] functions"
)]

use std::sync::{Arc, Mutex};
use std::time::Duration;

use op_phone_ffi::{
    Browse, CancelToken, Core, MediaPart, PhoneError, PhotoHdr, PhotoMedia, StoreChange,
    StoreObserver, StubScenario, TransferListener, decode_thumbhash,
};
use tempfile::TempDir;

const DEVICE: &str = "6f1c2d3e-4a5b-4c6d-8e7f-9a0b1c2d3e4f";
const PHOTO: &str = "3fa85f6457174562b3fc2c963f66afa6";
const ALBUM: &str = "0b6f6c3e-52f0-4a61-9d3c-1f0f4ea3c1aa";

fn open(dir: &TempDir) -> Arc<Core> {
    Core::open_stub(
        dir.path().join("data").to_string_lossy().into_owned(),
        dir.path().join("caches").to_string_lossy().into_owned(),
        DEVICE.into(),
        StubScenario::Full,
    )
    .unwrap()
}

#[derive(Default)]
struct Recorder {
    seen: Mutex<Vec<StoreChange>>,
}

impl StoreObserver for Recorder {
    fn store_changed(&self, change: StoreChange) {
        self.seen.lock().unwrap().push(change);
    }
}

/// An observer that reads the core from inside the callback.
struct Reading {
    browse: Arc<Browse>,
    found: Mutex<Vec<Option<String>>>,
}

impl StoreObserver for Reading {
    fn store_changed(&self, _: StoreChange) {
        let photo = self.browse.photo(PHOTO.into()).unwrap();
        let count = self.browse.months().unwrap().len();
        assert_eq!(count, 1);
        self.found.lock().unwrap().push(photo.map(|p| p.image_id));
    }
}

#[tokio::test]
async fn the_stub_cores_months_and_timeline_show_the_example_photo_after_a_sync() {
    let dir = TempDir::new().unwrap();
    let core = open(&dir);
    let browse = core.browse();
    assert!(browse.months().unwrap().is_empty());
    assert_eq!(browse.version(), 0);

    core.sync_engine().sync(CancelToken::new()).await.unwrap();

    let months = browse.months().unwrap();
    assert_eq!(months.len(), 1);
    assert_eq!((months[0].month.as_str(), months[0].count), ("2019-06", 1));
    let page = browse.timeline_page("2019-06".into(), None, 50).unwrap();
    assert_eq!(page.next, None);
    let photo = &page.photos[0];
    assert_eq!(photo.image_id, PHOTO);
    assert_eq!(photo.media, PhotoMedia::Photo);
    assert_eq!(photo.hdr_kind, Some(PhotoHdr::GainMap));
    assert_eq!(
        photo.thumbhash.as_deref(),
        Some("YtgJVZCDh4ePiIh3eFiHiYRwCYh3")
    );
    assert_eq!(browse.photo(PHOTO.into()).unwrap().as_ref(), Some(photo));
    assert!(browse.photo("nope".into()).unwrap().is_none());
    assert!(browse.favourites_page(None, 10).unwrap().photos.is_empty());
    let albums = browse.albums_page(None, 10).unwrap();
    assert_eq!(albums.albums.len(), 1);
    assert_eq!(albums.albums[0].sort, "taken_asc");
    assert_eq!(
        browse.album(ALBUM.into()).unwrap().unwrap().name,
        "Trip to Lisbon"
    );
    let inside = browse.album_page(ALBUM.into(), None, 10).unwrap();
    assert_eq!(inside.photos[0].image_id, PHOTO);
    assert!(browse.album("nope".into()).unwrap().is_none());
}

#[tokio::test]
async fn a_synced_page_bumps_the_version_and_tells_the_observer() {
    let dir = TempDir::new().unwrap();
    let core = open(&dir);
    let browse = core.browse();
    let recorder = Arc::new(Recorder::default());
    browse.set_observer(Some(Arc::clone(&recorder) as Arc<dyn StoreObserver>));

    core.sync_engine().sync(CancelToken::new()).await.unwrap();

    {
        let seen = recorder.seen.lock().unwrap();
        assert_eq!(seen.len(), 1, "the example feed is one page");
        assert_eq!(seen[0].version, 1);
        assert!(seen[0].photos && seen[0].albums && !seen[0].reset);
    }
    assert_eq!(browse.version(), 1);
    browse.set_observer(None);
    core.sync_engine().reset(CancelToken::new()).await.unwrap();
    assert_eq!(
        browse.version(),
        2,
        "a reset counts although no one listens"
    );
    assert_eq!(recorder.seen.lock().unwrap().len(), 1);
}

#[tokio::test]
async fn an_observer_may_read_the_browse_object_inside_the_callback() {
    let dir = TempDir::new().unwrap();
    let core = open(&dir);
    let browse = core.browse();
    let reading = Arc::new(Reading {
        browse: Arc::clone(&browse),
        found: Mutex::default(),
    });
    browse.set_observer(Some(Arc::clone(&reading) as Arc<dyn StoreObserver>));
    tokio::time::timeout(
        Duration::from_secs(5),
        core.sync_engine().sync(CancelToken::new()),
    )
    .await
    .expect("the sync finished: no lock is held while the observer reads")
    .unwrap();
    assert_eq!(*reading.found.lock().unwrap(), [Some(PHOTO.to_owned())]);
}

#[tokio::test]
async fn the_example_photos_thumbhash_decodes_through_the_interface() {
    let dir = TempDir::new().unwrap();
    let core = open(&dir);
    core.sync_engine().sync(CancelToken::new()).await.unwrap();
    let photo = core.browse().photo(PHOTO.into()).unwrap().unwrap();
    let placeholder = decode_thumbhash(photo.thumbhash.unwrap()).unwrap();
    assert_eq!(
        placeholder.rgba.len(),
        placeholder.width as usize * placeholder.height as usize * 4
    );
    assert!(placeholder.width <= 32 && placeholder.height <= 32);
    let error = decode_thumbhash("not base64!".into()).unwrap_err();
    assert!(matches!(error, PhoneError::Failed { .. }), "{error:?}");
}

#[tokio::test]
async fn the_stub_core_answers_the_info_sheet_and_the_favourite_for_a_held_photo() {
    let dir = TempDir::new().unwrap();
    let core = open(&dir);
    let browse = core.browse();
    core.sync_engine().sync(CancelToken::new()).await.unwrap();
    let before = browse.version();

    let info = browse
        .detail(PHOTO.into(), CancelToken::new())
        .await
        .unwrap();
    assert_eq!(info.image_id, PHOTO);
    assert_eq!(info.file_name, "IMG_0042.JPG");
    assert_eq!(info.camera_model.as_deref(), Some("X-T3"));
    assert_eq!(
        info.place_label.as_deref(),
        Some("Near Belém Tower, Lisbon, Portugal")
    );
    assert_eq!(info.albums[0].title, "Portugal 2019");
    assert_eq!(info.text_ocr.as_deref(), Some("TAP Air Portugal"));
    assert_eq!(info.phone_hints.len(), 1);

    let photo = browse
        .set_favourite(PHOTO.into(), true, CancelToken::new())
        .await
        .unwrap();
    assert!(photo.favourite);
    assert_eq!(browse.version(), before + 1);
    assert_eq!(browse.favourites_page(None, 10).unwrap().photos.len(), 1);
}

#[tokio::test]
async fn a_photo_the_core_does_not_hold_is_gone_without_a_request() {
    let dir = TempDir::new().unwrap();
    let core = open(&dir);
    let browse = core.browse();
    core.sync_engine().sync(CancelToken::new()).await.unwrap();
    let detail = browse
        .detail("nope".into(), CancelToken::new())
        .await
        .unwrap_err();
    let favourite = browse
        .set_favourite("nope".into(), true, CancelToken::new())
        .await
        .unwrap_err();
    for error in [detail, favourite] {
        assert!(
            matches!(&error, PhoneError::Gone { image_id } if image_id == "nope"),
            "{error:?}"
        );
    }
}

#[derive(Default)]
struct Progress {
    told: Mutex<Vec<(u64, Option<u64>)>>,
}

impl TransferListener for Progress {
    fn progress(&self, done_bytes: u64, total_bytes: Option<u64>) {
        self.told.lock().unwrap().push((done_bytes, total_bytes));
    }
}

#[tokio::test]
async fn the_stub_core_downloads_an_original_to_a_file_and_tells_the_listener() {
    let dir = TempDir::new().unwrap();
    let core = open(&dir);
    let browse = core.browse();
    core.sync_engine().sync(CancelToken::new()).await.unwrap();
    let listener = Arc::new(Progress::default());

    let file = browse
        .original(
            PHOTO.into(),
            MediaPart::Original,
            Some(Arc::clone(&listener) as Arc<dyn TransferListener>),
            CancelToken::new(),
        )
        .await
        .unwrap();

    let bytes = std::fs::read(&file.path).unwrap();
    assert_eq!(&bytes[1..4], b"PNG");
    assert_eq!(file.size_bytes, bytes.len() as u64);
    assert_eq!(
        *listener.told.lock().unwrap(),
        [(file.size_bytes, Some(file.size_bytes))]
    );
    assert!(file.path.contains("originals"), "{}", file.path);
    // A reset of the cache takes the original with it.
    core.cache().clear().unwrap();
    assert!(!std::path::Path::new(&file.path).exists());
}

#[tokio::test]
async fn the_stub_cores_media_request_is_a_file_url_with_no_headers_and_a_missing_photo_is_gone() {
    let dir = TempDir::new().unwrap();
    let core = open(&dir);
    let browse = core.browse();
    core.sync_engine().sync(CancelToken::new()).await.unwrap();
    let request = browse
        .media_request(PHOTO.into(), MediaPart::Motion)
        .unwrap();
    assert!(request.url.starts_with("file://"), "{}", request.url);
    assert!(request.headers.is_empty());
    let error = browse
        .media_request("nope".into(), MediaPart::Original)
        .unwrap_err();
    assert!(matches!(error, PhoneError::Gone { .. }), "{error:?}");
    let error = browse
        .original("nope".into(), MediaPart::Edited, None, CancelToken::new())
        .await
        .unwrap_err();
    assert!(matches!(error, PhoneError::Gone { .. }), "{error:?}");
}

#[tokio::test]
async fn the_covers_of_the_cells_on_screen_are_asked_once_for_the_photos_the_phone_holds() {
    let dir = TempDir::new().unwrap();
    let core = open(&dir);
    core.sync_engine().sync(CancelToken::new()).await.unwrap();
    let browse = core.browse();

    let covers = browse
        .covers(
            vec![PHOTO.into(), "nowhere".into(), PHOTO.into()],
            CancelToken::new(),
        )
        .await;

    assert_eq!(covers.len(), 2, "one answer per distinct id");
    assert_eq!(covers[0].image_id, PHOTO);
    assert!(covers[0].redact.is_empty() && !covers[0].redact_pending);
    assert_eq!(covers[1].image_id, "nowhere");
    assert!(
        covers[1].redact_pending,
        "a photo the phone does not hold is covered whole"
    );
}
