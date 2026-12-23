//! A photo that carries `derived` writes its crops, cuts and thumbnails to the store and answers
//! their names (`derived_flow.rs`), on the fake device and a store in a temporary directory.

use std::path::{Path, PathBuf};

use object_store::memory::InMemory;
use object_store::path::Path as StorePath;
use object_store::{
    CopyOptions, GetOptions, GetResult, ListResult, MultipartUpload, ObjectMeta, ObjectStore,
    ObjectStoreExt, PutMultipartOptions, PutOptions, PutPayload, PutResult,
};
use op_config::Env;
use op_storage::durable::{Backend, Durable, STORAGE_URL_KEY};

use super::derived_files::{DerivedStore, crop_name};
use super::device::CutSpec;
use super::*;
use crate::geometry::{letterbox_geometry, undo_letterbox};
use crate::wire::derived::parse_derived;

const IMAGE_ID: &str = "0123456789abcdef0123456789abcdef";
const BRANCHLESS: &str = r#"{"version": 1, "branches": []}"#;

pub(super) struct TestStore {
    _root: tempfile::TempDir,
    pub(super) store: PathBuf,
    handle: Arc<DerivedStore>,
}

pub(super) fn test_store() -> TestStore {
    let root = tempfile::tempdir().expect("a directory");
    let make = |name: &str| {
        let dir = root.path().join(name);
        std::fs::create_dir(&dir).expect("made");
        dir
    };
    let (store, landing, sources) = (make("store"), make("landing"), make("sources"));
    let env = Env::from_pairs([(STORAGE_URL_KEY, format!("file://{}", store.display()))]);
    let handle = DerivedStore::from_settings(&env, Some(&landing), Some(&sources))
        .expect("built")
        .expect("a store");
    TestStore {
        _root: root,
        store,
        handle,
    }
}

pub(super) fn bed_over(store: &TestStore) -> Bed {
    let Bed { fake, flow } = bed();
    let flow = PhotoFlow {
        derived: Some(Arc::clone(&store.handle)),
        ..flow
    };
    Bed { fake, flow }
}

/// A bucket for the tests: an in-memory store that knows its bucket name and is remote, as the
/// store an `s3://` URL builds is.
pub(super) struct Bucket {
    pub(super) memory: Arc<InMemory>,
}

/// A durable store over `store` that knows its bucket name, as the one an `s3://` URL builds does.
pub(super) fn bucket_over(store: Arc<dyn ObjectStore>) -> Durable {
    Durable::from_store_named(store, Backend::Streamed, true, Some("photos".to_owned()))
}

pub(super) fn bucket() -> Bucket {
    Bucket {
        memory: Arc::new(InMemory::new()),
    }
}

/// A flow whose store is `durable`.
pub(super) fn bed_over_durable(durable: Durable) -> Bed {
    let Bed { fake, flow } = bed();
    let flow = PhotoFlow {
        derived: Some(Arc::new(DerivedStore::new(durable))),
        ..flow
    };
    Bed { fake, flow }
}

pub(super) fn bed_over_bucket(bucket: &Bucket) -> Bed {
    bed_over_durable(bucket_over(
        Arc::clone(&bucket.memory) as Arc<dyn ObjectStore>
    ))
}

pub(super) fn derived_json(project: u32, body: &str) -> String {
    format!(r#"{{"dir": "projects/{project}/derived", "image_id": "{IMAGE_ID}", {body}}}"#)
}

pub(super) fn photo_with(plan: &str, derived: &str) -> Photo {
    let request = parse_derived(derived.as_bytes()).expect("derived");
    Photo {
        plan: parse_plan(plan.as_bytes(), false, request.has_work()).expect("plan"),
        derived: Some(request),
        ..photo(INGEST)
    }
}

fn file_of(store: &TestStore, project: u32, kind: &str, name: &str) -> PathBuf {
    store.store.join(format!(
        "projects/{project}/derived/{kind}/{IMAGE_ID}/{name}"
    ))
}

fn names_of(answer: &PhotoAnswer) -> Vec<String> {
    let Some(Tensor::Bytes(items)) = output(answer, "derived_names") else {
        panic!("derived_names is BYTES: {:?}", answer.outputs);
    };
    items
        .iter()
        .map(|b| String::from_utf8(b.to_vec()).expect("text"))
        .collect()
}

fn files_under(dir: &Path) -> Vec<String> {
    let mut out = Vec::new();
    let mut stack = vec![dir.to_path_buf()];
    while let Some(d) = stack.pop() {
        for entry in std::fs::read_dir(&d).into_iter().flatten().flatten() {
            let path = entry.path();
            if path.is_dir() {
                stack.push(path);
            } else {
                out.push(path.display().to_string());
            }
        }
    }
    out.sort();
    out
}

/// The answer of a photo whose derived files cannot be written: `projects/9` is a file in the
/// store, so nothing can be made below it.
pub(super) async fn answer_of_a_refused_write() -> PhotoAnswer {
    let store = test_store();
    std::fs::write(store.store.join("projects"), b"in the way").expect("blocked");
    let derived = derived_json(
        9,
        r#""crops": true, "cuts": [], "renditions": ["grid_360"]"#,
    );
    bed_over(&store)
        .flow
        .process(photo_with(INGEST, &derived))
        .await
        .expect("an answer, not an error")
}

/// The three detections of [`ROWS`] as the product names them: the float frame box (the canvas
/// row mapped back through the letterbox) over the frame size, clamped to 0 to 1, as
/// `bbox_norm` of `src/services/detection/geometry.py` does, not the cut's integer rectangle.
fn detected_names() -> Vec<String> {
    let lb = letterbox_geometry(1000, 750, 640).expect("letterbox");
    ROWS.iter()
        .map(|row| {
            let canvas = [row[0], row[1], row[2], row[3]].map(f64::from);
            let [x1, y1, x2, y2] = undo_letterbox(canvas, lb.scale, (lb.pad_w, lb.pad_h));
            let unit = |v: f64, size: f64| (v / size).clamp(0.0, 1.0);
            crop_name(
                [
                    unit(x1, 1000.0),
                    unit(y1, 750.0),
                    unit(x2, 1000.0),
                    unit(y2, 750.0),
                ],
                0.0,
                0,
                0,
            )
        })
        .collect()
}

#[tokio::test]
async fn a_photo_with_derived_writes_its_files_and_answers_their_names_not_their_bytes() {
    let store = test_store();
    let b = bed_over(&store);
    let derived = derived_json(
        7,
        r#""crops": true, "cuts": [], "renditions": ["grid_360"]"#,
    );
    let answer = b
        .flow
        .process(photo_with(INGEST, &derived))
        .await
        .expect("answer");
    assert_eq!(answer.status, "ok");
    assert!(output(&answer, "crop_jpegs").is_none());
    assert!(output(&answer, "derivative_jpegs").is_none());
    let mut want = detected_names();
    want.push("grid_360.jpg".to_owned());
    assert_eq!(
        names_of(&answer),
        want,
        "crops in detection order, then thumbnails"
    );
    let first = std::fs::read(file_of(&store, 7, "crops", &want[0])).expect("the first crop");
    assert_eq!(first, b"jpeg [158, 84, 470, 502]");
    let thumb = std::fs::read(file_of(&store, 7, "thumbs", "grid_360.jpg")).expect("the thumbnail");
    assert_eq!(thumb, b"jpeg (360, 270) q80 Yuv420");
    assert_released(&b).await;
}

#[tokio::test]
async fn with_a_bucket_store_the_files_are_in_the_bucket_under_their_names_and_the_answer_is_the_same()
 {
    let derived = derived_json(
        7,
        r#""crops": true, "cuts": [], "renditions": ["grid_360"]"#,
    );
    let local = test_store();
    let on_disk = bed_over(&local)
        .flow
        .process(photo_with(INGEST, &derived))
        .await
        .expect("local answer");
    let bucket = bucket();
    let in_bucket = bed_over_bucket(&bucket)
        .flow
        .process(photo_with(INGEST, &derived))
        .await
        .expect("bucket answer");
    assert_eq!(in_bucket.status, "ok");
    assert_eq!(names_of(&in_bucket), names_of(&on_disk));
    let key = |kind: &str, name: &str| {
        object_store::path::Path::from(format!("projects/7/derived/{kind}/{IMAGE_ID}/{name}"))
    };
    let names = names_of(&in_bucket);
    for name in &names[..names.len() - 1] {
        let got = bucket.memory.get(&key("crops", name)).await.expect(name);
        let on_disk = std::fs::read(file_of(&local, 7, "crops", name)).expect(name);
        assert_eq!(got.bytes().await.expect("bytes"), on_disk, "{name}");
    }
    let thumb = bucket.memory.get(&key("thumbs", "grid_360.jpg")).await;
    assert_eq!(
        thumb.expect("the thumbnail").bytes().await.expect("bytes"),
        b"jpeg (360, 270) q80 Yuv420".as_slice()
    );
}

#[tokio::test]
async fn each_rendition_is_made_at_its_long_side_and_quality() {
    let store = test_store();
    let b = bed_over(&store);
    let derived = derived_json(
        7,
        r#""crops": false, "cuts": [], "renditions": ["grid_360", "mid_720", "preview_1600"]"#,
    );
    let answer = b
        .flow
        .process(photo_with(BRANCHLESS, &derived))
        .await
        .expect("answer");
    assert_eq!(
        names_of(&answer),
        ["grid_360.jpg", "mid_720.jpg", "preview_1600.jpg"]
    );
    // the frame is 1000 x 750: the long side is fitted, never enlarged
    for (name, content) in [
        ("grid_360.jpg", "jpeg (360, 270) q80 Yuv420"),
        ("mid_720.jpg", "jpeg (720, 540) q85 Yuv420"),
        ("preview_1600.jpg", "jpeg (1000, 750) q85 Yuv420"),
    ] {
        let got = std::fs::read(file_of(&store, 7, "thumbs", name)).expect(name);
        assert_eq!(got, content.as_bytes(), "{name}");
    }
    assert!(
        b.fake.calls().is_empty(),
        "a plan with no branch makes no model call"
    );
}

#[tokio::test]
async fn a_poster_class_request_encodes_every_rendition_at_q90_in_444_and_a_photo_stays_q80_420() {
    let poster_store = test_store();
    let derived = derived_json(
        7,
        r#""crops": false, "cuts": [], "renditions": ["grid_360", "mid_720", "preview_1600"], "jpeg_class": "poster""#,
    );
    bed_over(&poster_store)
        .flow
        .process(photo_with(BRANCHLESS, &derived))
        .await
        .expect("answer");
    for (name, content) in [
        ("grid_360.jpg", "jpeg (360, 270) q90 Yuv444"),
        ("mid_720.jpg", "jpeg (720, 540) q90 Yuv444"),
        ("preview_1600.jpg", "jpeg (1000, 750) q90 Yuv444"),
    ] {
        let got = std::fs::read(file_of(&poster_store, 7, "thumbs", name)).expect(name);
        assert_eq!(got, content.as_bytes(), "{name}");
    }

    let photo_store = test_store();
    let derived = derived_json(
        7,
        r#""crops": false, "cuts": [], "renditions": ["grid_360"], "jpeg_class": "photo""#,
    );
    bed_over(&photo_store)
        .flow
        .process(photo_with(BRANCHLESS, &derived))
        .await
        .expect("answer");
    let got = std::fs::read(file_of(&photo_store, 7, "thumbs", "grid_360.jpg")).expect("thumb");
    assert_eq!(got, b"jpeg (360, 270) q80 Yuv420");
}

#[tokio::test]
async fn a_cut_is_written_under_its_variant_name_from_the_padded_rectangle() {
    let store = test_store();
    let b = bed_over(&store);
    let cut = r#"{"box": [0.1, 0.2, 0.5, 0.6], "max_side": 100, "min_side": 0, "pad": 0.5}"#;
    let derived = derived_json(
        7,
        &format!(r#""crops": false, "cuts": [{cut}], "renditions": []"#),
    );
    let answer = b
        .flow
        .process(photo_with(BRANCHLESS, &derived))
        .await
        .expect("answer");
    let name = crop_name([0.1, 0.2, 0.5, 0.6], 0.5, 0, 100);
    assert_eq!(names_of(&answer), std::slice::from_ref(&name));
    // 400 x 300 px at (100, 150) grown by half of each side, cut at the frame
    let want = CutSpec {
        rect: [0, 0, 700, 600],
        min_side: 0,
        max_side: 100,
    };
    assert_eq!(*b.fake.cuts.lock().expect("cuts"), [want]);
    let got = std::fs::read(file_of(&store, 7, "crops", &name)).expect("the cut");
    assert_eq!(got, b"cut [0, 0, 700, 600] 0 100");
    assert!(b.fake.calls().is_empty());
    assert_released(&b).await;
}

#[tokio::test]
async fn names_come_crops_first_then_cuts_then_thumbnails() {
    let store = test_store();
    let b = bed_over(&store);
    let cut = r#"{"box": [0.1, 0.2, 0.5, 0.6], "max_side": 0, "min_side": 64, "pad": 0}"#;
    let derived = derived_json(
        7,
        &format!(r#""crops": true, "cuts": [{cut}], "renditions": ["mid_720"]"#),
    );
    let answer = b
        .flow
        .process(photo_with(INGEST, &derived))
        .await
        .expect("answer");
    let names = names_of(&answer);
    assert_eq!(names.len(), 5);
    assert_eq!(names[..3], detected_names()[..]);
    assert_eq!(names[3], crop_name([0.1, 0.2, 0.5, 0.6], 0.0, 64, 0));
    assert_eq!(names[4], "mid_720.jpg");
}

#[tokio::test]
async fn the_same_photo_twice_writes_nothing_again_and_leaves_no_staging_file() {
    let store = test_store();
    let b = bed_over(&store);
    let derived = derived_json(
        7,
        r#""crops": true, "cuts": [], "renditions": ["grid_360"]"#,
    );
    let first = b
        .flow
        .process(photo_with(INGEST, &derived))
        .await
        .expect("answer");
    let dir = store.store.join("projects/7/derived");
    let stamps = |files: &[String]| -> Vec<std::time::SystemTime> {
        files
            .iter()
            .map(|f| {
                std::fs::metadata(f)
                    .and_then(|m| m.modified())
                    .expect("mtime")
            })
            .collect()
    };
    let files = files_under(&dir);
    let before = stamps(&files);
    std::thread::sleep(Duration::from_millis(30));
    let second = b
        .flow
        .process(photo_with(INGEST, &derived))
        .await
        .expect("answer");
    assert_eq!(names_of(&first), names_of(&second));
    assert_eq!(files_under(&dir), files);
    assert_eq!(stamps(&files), before, "nothing was rewritten");
    assert!(files.iter().all(|f| !f.contains('#')), "{files:?}");
}

#[tokio::test]
async fn a_request_with_derived_fails_naming_the_setting_when_the_flow_has_no_store() {
    let b = bed();
    let derived = derived_json(7, r#""crops": true, "cuts": [], "renditions": []"#);
    let err = b
        .flow
        .process(photo_with(INGEST, &derived))
        .await
        .expect_err("no store");
    assert!(
        matches!(&err, PipelineError::Engine(m) if m.contains("derived_store_missing")),
        "{err:?}"
    );
    let plain = b.flow.process(photo(INGEST)).await.expect("unchanged");
    assert!(output(&plain, "crop_jpegs").is_some());
    assert!(output(&plain, "derived_names").is_none());
}

#[tokio::test]
async fn a_failed_write_fails_that_photo_with_derived_failed_and_the_others_succeed() {
    let store = test_store();
    // `projects/9` is a file, so nothing can be written below it
    std::fs::create_dir_all(store.store.join("projects")).expect("made");
    std::fs::write(store.store.join("projects/9"), b"in the way").expect("blocked");
    let b = bed_over(&store);
    let derived = |project| {
        derived_json(
            project,
            r#""crops": true, "cuts": [], "renditions": ["grid_360"]"#,
        )
    };
    let failed = b
        .flow
        .process(photo_with(INGEST, &derived(9)))
        .await
        .expect("an answer, not an error");
    assert_eq!(failed.status, "derived_failed");
    assert_eq!(failed.decode_route, "none");
    assert!(failed.outputs.is_empty());
    let served = b
        .flow
        .process(photo_with(INGEST, &derived(8)))
        .await
        .expect("answer");
    assert_eq!(served.status, "ok");
    assert_eq!(names_of(&served).len(), 4);
    assert_released(&b).await;
}

fn thumbhash_of(answer: &PhotoAnswer) -> Option<Vec<u8>> {
    let Some(Tensor::Bytes(items)) = output(answer, "thumbhash") else {
        return None;
    };
    assert_eq!(items.len(), 1, "one hash per photo");
    Some(items[0].to_vec())
}

/// The reference encoder's hash of the picture the fake reads back for `size`.
fn reference_hash(size: (u32, u32)) -> Vec<u8> {
    let pixels = fake::placeholder_pixels(size);
    let rgba: Vec<u8> = pixels
        .rgb
        .as_chunks::<3>()
        .0
        .iter()
        .flat_map(|p| [p[0], p[1], p[2], 255])
        .collect();
    thumbhash::rgba_to_thumb_hash(size.0 as usize, size.1 as usize, &rgba)
}

#[tokio::test]
async fn a_photo_with_derived_answers_the_placeholder_of_its_frame_after_the_names() {
    let store = test_store();
    let b = bed_over(&store);
    let derived = derived_json(
        7,
        r#""crops": false, "cuts": [], "renditions": ["grid_360"]"#,
    );
    let answer = b
        .flow
        .process(photo_with(BRANCHLESS, &derived))
        .await
        .expect("answer");
    // the frame is 1000 x 750: the placeholder's picture is 100 x 75
    let hash = thumbhash_of(&answer).expect("a thumbhash");
    assert!(hash.len() <= 100, "{} bytes", hash.len());
    assert_eq!(hash, reference_hash((100, 75)));
    let names: Vec<_> = answer.outputs.iter().map(|(n, _)| n.as_str()).collect();
    assert_eq!(&names[names.len() - 2..], ["derived_names", "thumbhash"]);
    assert_released(&b).await;
}

#[tokio::test]
async fn the_placeholder_does_not_need_a_thumbnail_in_the_request() {
    let store = test_store();
    let b = bed_over(&store);
    let derived = derived_json(7, r#""crops": true, "cuts": [], "renditions": []"#);
    let answer = b
        .flow
        .process(photo_with(INGEST, &derived))
        .await
        .expect("answer");
    assert_eq!(thumbhash_of(&answer), Some(reference_hash((100, 75))));
    assert_eq!(names_of(&answer), detected_names());
}

#[tokio::test]
async fn a_photo_the_card_could_not_give_a_placeholder_for_answers_without_one_and_is_not_failed() {
    let store = test_store();
    let b = bed_over(&store);
    b.fake.set(|s| s.no_placeholder = true);
    let derived = derived_json(
        7,
        r#""crops": false, "cuts": [], "renditions": ["grid_360"]"#,
    );
    let answer = b
        .flow
        .process(photo_with(BRANCHLESS, &derived))
        .await
        .expect("answer");
    assert_eq!(answer.status, "ok");
    assert!(thumbhash_of(&answer).is_none());
    assert_eq!(names_of(&answer), ["grid_360.jpg"]);
}

#[tokio::test]
async fn a_request_without_derived_makes_and_answers_no_placeholder() {
    let b = bed();
    let derivatives = r#", "derivatives": [{"name": "grid", "side": 360, "quality": 80}]}"#;
    let plan = format!("{}{derivatives}", &INGEST[..INGEST.len() - 1]);
    let answer = b.flow.process(photo(&plan)).await.expect("answer");
    assert!(thumbhash_of(&answer).is_none());
    assert!(matches!(
        output(&answer, "derivative_jpegs"),
        Some(Tensor::Bytes(items)) if items.len() == 1
    ));
    let events = b.fake.log.lock().expect("log");

    assert_eq!(
        events
            .iter()
            .filter(|e| matches!(e, fake::Event::Renditions(_)))
            .count(),
        1,
        "the one job of the plan"
    );
}

/// A store whose writes each wait until as many as the barrier counts are under way at once; one
/// that waits in vain fails.
#[derive(Debug)]
struct Together {
    inner: InMemory,
    barrier: tokio::sync::Barrier,
}

impl std::fmt::Display for Together {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Together")
    }
}

type BoxStream<T> = std::pin::Pin<Box<dyn tokio_stream::Stream<Item = T> + Send>>;
type Boxed<'a, T> =
    std::pin::Pin<Box<dyn std::future::Future<Output = object_store::Result<T>> + Send + 'a>>;

impl ObjectStore for Together {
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
        Box::pin(async move {
            let wait = std::time::Duration::from_secs(5);
            tokio::time::timeout(wait, self.barrier.wait())
                .await
                .map_err(|e| object_store::Error::Generic {
                    store: "together",
                    source: Box::new(e),
                })?;
            self.inner.put_opts(location, payload, opts).await
        })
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
        self.inner.get_opts(location, options)
    }

    fn delete_stream(
        &self,
        locations: BoxStream<object_store::Result<StorePath>>,
    ) -> BoxStream<object_store::Result<StorePath>> {
        self.inner.delete_stream(locations)
    }

    fn list(&self, prefix: Option<&StorePath>) -> BoxStream<object_store::Result<ObjectMeta>> {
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

/// A photo with 40 objects took 11 s when each synced crop waited for the one before it.
#[tokio::test]
async fn the_crops_of_one_photo_are_written_at_the_same_time_and_named_in_detection_order() {
    let store = Arc::new(Together {
        inner: InMemory::new(),
        barrier: tokio::sync::Barrier::new(ROWS.len()),
    });
    let durable = bucket_over(store as Arc<dyn ObjectStore>);
    let derived = derived_json(7, r#""crops": true, "cuts": [], "renditions": []"#);
    let answer = bed_over_durable(durable)
        .flow
        .process(photo_with(INGEST, &derived))
        .await
        .expect("answer");
    assert_eq!(answer.status, "ok");
    assert_eq!(names_of(&answer), detected_names());
}
