use std::sync::Arc;
use std::time::{Duration, Instant};

use super::steering::Script;
use super::*;
use crate::admission::RequestClock;
use crate::pipeline::RequestState;
use crate::wire::parse_plan;

#[path = "stub_obb_tests.rs"]
mod obb;

const FRAME: &str = r#"{"version": 1, "branches": ["detect", "embed_frame"], "detector": {"model": "d", "input_size": 640, "letterbox_fill": 114}, "embed": {"model": "pe", "size": 336}}"#;
const WITH_POSE: &str = r#"{"version": 1, "branches": ["detect", "pose"], "detector": {"model": "d", "input_size": 640, "letterbox_fill": 114}, "pose": {"model": "p", "input_size": 640, "letterbox_fill": 114}}"#;
const INGEST: &str = r#"{"version": 1, "branches": ["detect", "embed_frame", "embed_crops"], "crops": "inline", "detector": {"model": "d", "input_size": 640, "letterbox_fill": 114}, "embed": {"model": "pe", "size": 336}, "crop_embed": {"model": "c", "size": 224, "batch": 32}}"#;

fn photo(image: &[u8], plan: &str, boxes: Option<Vec<[f64; 4]>>) -> Photo {
    let clock = RequestClock::start(Instant::now(), 30.0);
    Photo {
        image: ImageInput::Bytes(Bytes::copy_from_slice(image)),
        plan: parse_plan(plan.as_bytes(), boxes.is_some(), false).expect("plan"),
        boxes,
        derived: None,
        request: Arc::new(RequestState::new(clock)),
    }
}

#[tokio::test]
async fn a_plain_photo_gets_every_tensor_of_its_plan_with_the_contracts_types() {
    let stub = StubPipeline::new(None);
    for plan in [FRAME, INGEST, WITH_POSE] {
        let p = photo(b"\xff\xd8x", plan, None);
        let expected = p.plan.expected_outputs();
        let answer = stub.process(p).await.expect("answer");
        assert_eq!(
            (answer.status.as_str(), answer.decode_route.as_str()),
            ("ok", "gpu")
        );
        let names: Vec<&str> = answer.outputs.iter().map(|(n, _)| n.as_str()).collect();
        assert_eq!(names[..2], ["size", "frame"]);
        assert_eq!(&names[2..], expected.as_slice());
        for (name, tensor) in &answer.outputs {
            let declared = contract().tensor(name).expect("a protocol tensor");
            assert_eq!(tensor.datatype(), declared.datatype, "{name}");
        }
    }
}

#[tokio::test]
async fn given_boxes_get_the_frames_blur_row_then_one_per_box() {
    const BOXES: &str = r#"{"version": 1, "branches": ["embed_crops"], "crops": "inline", "crop_embed": {"model": "c", "size": 224, "batch": 32}}"#;
    let stub = StubPipeline::new(None);
    let boxes = vec![[0.0, 0.0, 0.5, 0.5], [0.5, 0.5, 1.0, 1.0]];
    let answer = stub
        .process(photo(b"\xff\xd8x", BOXES, Some(boxes)))
        .await
        .expect("answer");
    let names: Vec<&str> = answer.outputs.iter().map(|(n, _)| n.as_str()).collect();
    assert_eq!(
        names,
        [
            "size",
            "frame",
            "crop_embeddings",
            "crop_embedded",
            "blur_sums",
            "box_exposure",
            "crop_jpegs"
        ]
    );
    let Some((_, Tensor::Int64 { shape, data })) =
        answer.outputs.iter().find(|(n, _)| n == "blur_sums")
    else {
        panic!("blur_sums is INT64")
    };
    assert_eq!(shape, &vec![3, 3]);
    let pixels: Vec<i64> = data.chunks(3).map(|r| r[0]).collect();
    let (w, h) = (i64::from(super::FRAME.0), i64::from(super::FRAME.1));
    assert_eq!(pixels, [w * h, (w / 2) * (h / 2), (w / 2) * (h / 2)]);
}

/// A pose-only plan that cuts crops: the stub finds no one, so the crop tensors have no row and
/// the blur sums hold the frame's row only.
#[tokio::test]
async fn a_pose_only_plan_with_crops_answers_empty_crop_rows_and_the_frames_blur_row() {
    const POSE_CROPS: &str = r#"{"version": 1, "branches": ["pose", "embed_crops"], "crops": "inline", "pose": {"model": "p", "input_size": 640, "letterbox_fill": 114}, "crop_embed": {"model": "c", "size": 224, "batch": 32}}"#;
    let answer = StubPipeline::new(None)
        .process(photo(b"\xff\xd8x", POSE_CROPS, None))
        .await
        .expect("answer");
    let shape_of = |name: &str| match answer.outputs.iter().find(|(n, _)| n == name) {
        Some((_, Tensor::Fp32 { shape, .. } | Tensor::Int64 { shape, .. })) => shape.clone(),
        Some((_, Tensor::Bytes(data))) => vec![data.len() as i64],
        other => panic!("{name}: {other:?}"),
    };
    assert_eq!(shape_of("pose_boxes"), [0, 4]);
    assert_eq!(shape_of("crop_embeddings"), [0, super::ENCODER_DIM as i64]);
    assert_eq!(shape_of("crop_jpegs"), [0]);
    assert_eq!(shape_of("blur_sums"), [1, 3]);
    assert_eq!(shape_of("box_exposure"), [1, 3]);
}

/// What the API does with an answer (`src/services/curation/ingest_gpu_decode.py`): it
/// divides by the blur pixel counts, L2-normalises the vectors and stores them in indexes of
/// fixed width, and indexes the crop JPEGs by detection row.
#[tokio::test]
#[expect(
    clippy::suspicious_operation_groupings,
    reason = "n * sum of squares - sum squared is the variance numerator"
)]
async fn a_plain_answer_is_one_the_api_can_store() {
    let stub = StubPipeline::new(None);
    for plan in [FRAME, INGEST] {
        let answer = stub
            .process(photo(b"\xff\xd8x", plan, None))
            .await
            .expect("answer");
        let get = |name: &str| {
            answer
                .outputs
                .iter()
                .find(|(n, _)| n == name)
                .map(|(_, t)| t)
        };
        let Some(Tensor::Int32 { data: size, .. }) = get("size") else {
            panic!("size")
        };
        let (w, h) = (i64::from(size[0]), i64::from(size[1]));
        let Some(Tensor::Fp32 { data: whole, .. }) = get("whole_embedding") else {
            panic!("whole_embedding")
        };
        assert_eq!(whole.len(), 1024, "the width of the pe_embedding index");
        assert!(
            whole.iter().any(|v| *v != 0.0),
            "a zero vector has no direction"
        );
        let Some(Tensor::Int64 { shape, data: blur }) = get("blur_sums") else {
            panic!("blur_sums")
        };
        let detections = usize::try_from(shape[0]).expect("rows") - 1;
        for (i, row) in blur.chunks(3).enumerate() {
            let [n, total, squares] = [row[0], row[1], row[2]];
            assert!(n > 0, "row {i}: the API divides by the pixel count");
            assert!(n <= w * h, "row {i}: more pixels than the frame has");
            assert!(
                n * squares - total * total > 0,
                "row {i}: a flat photo, no variance"
            );
        }
        let Some(Tensor::Fp64 { data: lb, .. }) = get("letterbox") else {
            panic!("letterbox")
        };
        let canvas = 640.0;
        let Some(Tensor::Fp32 { data: boxes, .. }) = get("det_boxes") else {
            panic!("det_boxes")
        };
        assert_eq!(boxes.len(), 4 * detections);
        for b in boxes.chunks(4) {
            assert!(b[0] < b[2] && b[1] < b[3], "{b:?} is empty");
            assert!(
                b.iter().all(|v| (0.0..=canvas).contains(&f64::from(*v))),
                "{b:?} is outside the canvas"
            );
            assert!(
                f64::from(b[0]) >= lb[1] && f64::from(b[1]) >= lb[2] - 1e-3,
                "{b:?} is in the padding"
            );
        }
        let Some(Tensor::Fp32 { shape, data }) = get("crop_embeddings") else {
            continue;
        };
        assert_eq!(shape, &vec![detections as i64, 1024]);
        assert!(data.iter().any(|v| *v != 0.0));
        let Some(Tensor::Bytes(jpegs)) = get("crop_jpegs") else {
            panic!("crop_jpegs")
        };
        assert_eq!(
            jpegs.len(),
            detections,
            "the API indexes the JPEGs by detection row"
        );
    }
}

#[tokio::test]
async fn the_rows_follow_the_stored_boxes_or_the_two_detections() {
    let stub = StubPipeline::new(None);
    let plan = r#"{"version": 1, "branches": ["embed_crops"], "crop_embed": {"model": "c", "size": 224, "batch": 32}, "crops": "inline"}"#;
    let rows = vec![[0.1, 0.1, 0.5, 0.5]; 3];
    let answer = stub
        .process(photo(b"x", plan, Some(rows)))
        .await
        .expect("answer");
    let get = |name: &str| {
        answer
            .outputs
            .iter()
            .find(|(n, _)| n == name)
            .map(|(_, t)| t.clone())
            .expect(name)
    };
    assert_eq!(
        get("crop_embeddings"),
        Tensor::Fp32 {
            shape: vec![3, 1024],
            data: vectors(3, 1024)
        }
    );
    let Tensor::Bytes(jpegs) = get("crop_jpegs") else {
        panic!("bytes")
    };
    assert_eq!(jpegs.len(), 3, "one crop JPEG per stored box");
    let answer = stub
        .process(photo(b"x", INGEST, None))
        .await
        .expect("answer");
    let Some((_, Tensor::Fp32 { shape, .. })) =
        answer.outputs.iter().find(|(n, _)| n == "crop_embeddings")
    else {
        panic!("crop_embeddings");
    };
    assert_eq!(shape, &vec![2, 1024]);
}

#[test]
fn the_scripts_in_the_image_are_read() {
    assert_eq!(script(b"\xff\xd8").expect("plain"), Script::default());
    let s = script(b"stub:fail=overload,hold_ms=40,stage=embed_pe_frame,status=corrupt")
        .expect("script");
    assert_eq!(s.fail.as_deref(), Some("overload"));
    assert_eq!(s.hold, Some(Duration::from_millis(40)));
    assert_eq!(s.stage, Some("embed_pe_frame"));
    assert_eq!(s.status.as_deref(), Some("corrupt"));
    for bad in [
        &b"stub:nonsense"[..],
        b"stub:hold_ms=x",
        b"stub:stage=nope",
        b"stub:what=1",
    ] {
        assert!(
            matches!(script(bad), Err(PipelineError::Engine(_))),
            "{bad:?}"
        );
    }
}

#[tokio::test]
async fn each_failure_word_is_its_error_class() {
    let stub = StubPipeline::new(None);
    let fail = |word: &'static str| {
        let stub = &stub;
        async move {
            stub.process(photo(format!("stub:fail={word}").as_bytes(), FRAME, None))
                .await
                .expect_err(word)
        }
    };
    assert!(matches!(fail("overload").await, PipelineError::Overload(_)));
    assert!(matches!(
        fail("unavailable").await,
        PipelineError::ModelServerUnavailable(_)
    ));
    assert!(matches!(
        fail("context_lost").await,
        PipelineError::ContextLost(_)
    ));
    assert!(matches!(fail("internal").await, PipelineError::Engine(_)));
}

#[tokio::test]
async fn a_refused_photo_reports_image_failed_for_every_branch_and_no_tensor() {
    let answer = StubPipeline::new(None)
        .process(photo(b"stub:status=corrupt", INGEST, None))
        .await
        .expect("answer");
    assert_eq!(
        (answer.status.as_str(), answer.decode_route.as_str()),
        ("corrupt", "none")
    );
    assert!(answer.outputs.is_empty());
    assert_eq!(answer.branches.len(), 3);
    assert!(
        answer
            .branches
            .values()
            .all(|b| *b == BranchState::Error(IMAGE_FAILED))
    );
}

#[tokio::test]
async fn a_held_photo_is_in_the_named_stage_and_a_failed_call_wakes_the_health_tick() {
    let stub = Arc::new(StubPipeline::new(None));
    let p = photo(b"stub:hold_ms=300,stage=embed_pe_frame", FRAME, None);
    let state = Arc::clone(&p.request);
    let running = tokio::spawn({
        let stub = Arc::clone(&stub);
        async move { stub.process(p).await }
    });
    tokio::time::sleep(Duration::from_millis(50)).await;
    assert_eq!(state.stage(), "embed_pe_frame");
    running.await.expect("joined").expect("answered");
    let waiting = tokio::time::timeout(Duration::from_millis(50), stub.wake().notified()).await;
    assert!(waiting.is_err(), "no call failed yet");
    let _ = stub
        .process(photo(b"stub:fail=unavailable", FRAME, None))
        .await;
    tokio::time::timeout(Duration::from_secs(1), stub.wake().notified())
        .await
        .expect("woken");
}

#[tokio::test]
async fn readiness_follows_the_file_when_the_health_tick_reads_it() {
    let file = std::env::temp_dir().join(format!("fe-stub-notready-{}", std::process::id()));
    let _ = std::fs::remove_file(&file);
    let stub = StubPipeline::new(Some(file.clone()));
    assert!(stub.ready());
    std::fs::write(&file, b"").expect("create");
    assert!(
        stub.ready(),
        "readiness is one atomic: it changes when the tick has probed"
    );
    stub.check().await;
    assert!(!stub.ready());
    std::fs::remove_file(&file).expect("remove");
    stub.check().await;
    assert!(stub.ready());
    assert!(!stub.lost());
}

const DERIVED: &str = r#"{"crops": true, "cuts": [{"box": [0.1, 0.2, 0.5, 0.6], "max_side": 0, "min_side": 0, "pad": 0.5}], "dir": "projects/12/derived", "image_id": "0123456789abcdef0123456789abcdef", "renditions": ["grid_360"]}"#;

fn photo_asking(plan: &str, boxes: Option<Vec<[f64; 4]>>) -> Photo {
    let request = crate::wire::derived::parse_derived(DERIVED.as_bytes()).expect("derived");
    Photo {
        image: ImageInput::Bytes(Bytes::from_static(b"\xff\xd8x")),
        plan: parse_plan(plan.as_bytes(), boxes.is_some(), request.has_work()).expect("plan"),
        boxes,
        derived: Some(request),
        request: Arc::new(RequestState::new(RequestClock::start(Instant::now(), 30.0))),
    }
}

fn names_of(answer: &PhotoAnswer) -> Vec<String> {
    let Some((_, Tensor::Bytes(items))) = answer.outputs.iter().find(|(n, _)| n == "derived_names")
    else {
        panic!("no derived_names in {:?}", answer.outputs);
    };
    items
        .iter()
        .map(|b| String::from_utf8(b.to_vec()).unwrap())
        .collect()
}

#[tokio::test]
async fn a_request_with_derived_is_answered_with_the_names_and_without_the_jpegs() {
    let stub = StubPipeline::new(None);
    let answer = stub
        .process(photo_asking(INGEST, None))
        .await
        .expect("answer");
    let names: Vec<&str> = answer.outputs.iter().map(|(n, _)| n.as_str()).collect();
    assert!(!names.contains(&"crop_jpegs"));
    assert_eq!(names[names.len() - 2..], ["derived_names", "thumbhash"]);
    // two detections, then the one cut, then the thumbnail
    let written = names_of(&answer);
    assert_eq!(written.len(), 4);
    assert_eq!(
        &written[2..],
        [
            crate::photo::derived_files::crop_name([0.1, 0.2, 0.5, 0.6], 0.5, 0, 0),
            "grid_360.jpg".to_owned()
        ]
    );
}

#[tokio::test]
async fn stored_boxes_are_what_the_plain_crops_are_cut_from() {
    let stub = StubPipeline::new(None);
    let boxes = vec![[0.0, 0.0, 0.5, 0.5]];
    let answer = stub
        .process(photo_asking(
            r#"{"version": 1, "branches": ["embed_crops"], "crop_embed": {"model": "c", "size": 224, "batch": 32}}"#,
            Some(boxes.clone()),
        ))
        .await
        .expect("answer");
    let written = names_of(&answer);
    assert_eq!(
        written[0],
        crate::photo::derived_files::crop_name(boxes[0], 0.0, 0, 0)
    );
    assert_eq!(written.len(), 3);
}

#[tokio::test]
async fn a_plan_with_no_branch_decodes_and_names_without_a_model() {
    let stub = StubPipeline::new(None);
    let answer = stub
        .process(photo_asking(r#"{"version": 1, "branches": []}"#, None))
        .await
        .expect("answer");
    assert_eq!(answer.status, "ok");
    assert!(answer.branches.is_empty());
    // no detector and no stored boxes: the plain crops have nothing to cut
    assert_eq!(names_of(&answer).len(), 2);
}

struct Written {
    _root: tempfile::TempDir,
    store: PathBuf,
    stub: StubPipeline,
}

fn stub_over_a_store() -> Written {
    let root = tempfile::tempdir().expect("a directory");
    let make = |name: &str| {
        let dir = root.path().join(name);
        std::fs::create_dir(&dir).expect("made");
        dir
    };
    let (store, landing, sources) = (make("store"), make("landing"), make("sources"));
    let env = op_config::Env::from_pairs([(
        op_storage::durable::STORAGE_URL_KEY,
        format!("file://{}", store.display()),
    )]);
    let handle = DerivedStore::from_settings(&env, Some(&landing), Some(&sources)).expect("built");
    Written {
        _root: root,
        store,
        stub: StubPipeline::new(None).with_store(handle),
    }
}

#[tokio::test]
async fn a_stub_with_a_store_writes_each_named_file_as_a_valid_jpeg() {
    let w = stub_over_a_store();
    let answer = w
        .stub
        .process(photo_asking(INGEST, None))
        .await
        .expect("answer");
    assert_eq!(answer.status, "ok");
    let dir = w.store.join("projects/12/derived");
    let id = "0123456789abcdef0123456789abcdef";
    let written = names_of(&answer);
    assert_eq!(written.len(), 4);
    for name in &written {
        let kind = if name.starts_with("grid_") {
            "thumbs"
        } else {
            "crops"
        };
        let bytes = std::fs::read(dir.join(kind).join(id).join(name)).expect(name);
        let image = turbojpeg::decompress(&bytes, turbojpeg::PixelFormat::RGB).expect("a JPEG");
        assert_eq!((image.width, image.height), (8, 8), "{name}");
    }
}

#[tokio::test]
async fn a_stub_whose_store_refuses_a_write_answers_derived_failed() {
    let w = stub_over_a_store();
    std::fs::create_dir_all(w.store.join("projects")).expect("made");
    std::fs::write(w.store.join("projects/12"), b"in the way").expect("blocked");
    let answer = w
        .stub
        .process(photo_asking(INGEST, None))
        .await
        .expect("answer");
    assert_eq!(answer.status, "derived_failed");
    assert!(answer.outputs.is_empty());
}

#[test]
fn a_stub_without_a_store_refuses_derived_and_names_the_setting() {
    let request = crate::wire::derived::parse_derived(DERIVED.as_bytes()).expect("derived");
    let refusal = StubPipeline::new(None)
        .check_derived(&request)
        .expect_err("no store");
    assert_eq!(
        refusal.to_string(),
        "derived_store_missing: 'OP_STORAGE_URL'"
    );
}

#[tokio::test]
async fn a_request_with_derived_gets_a_valid_placeholder_and_one_without_gets_none() {
    let stub = StubPipeline::new(None);
    let answer = stub
        .process(photo_asking(INGEST, None))
        .await
        .expect("answer");
    let Some((_, Tensor::Bytes(items))) = answer.outputs.iter().find(|(n, _)| n == "thumbhash")
    else {
        panic!("no thumbhash in {:?}", answer.outputs);
    };
    assert_eq!(items.len(), 1);
    assert!(items[0].len() <= 100, "{} bytes", items[0].len());
    let (r, g, b, a) = thumbhash::thumb_hash_to_average_rgba(&items[0]).expect("decodes");
    assert!(
        [r, g, b].iter().all(|c| (c - 128.0 / 255.0).abs() < 0.05),
        "{r} {g} {b}"
    );
    assert!((a - 1.0).abs() < 1e-6);
    let plain = stub
        .process(photo(b"\xff\xd8x", INGEST, None))
        .await
        .expect("answer");
    assert!(plain.outputs.iter().all(|(n, _)| n != "thumbhash"));
}

#[tokio::test]
async fn a_stub_with_a_bucket_store_reads_a_kept_original_from_the_bucket() {
    use object_store::{ObjectStore, ObjectStoreExt};
    use op_local_file::{FileClaim, FileRef};
    use op_storage::durable::{Backend, Durable};

    use crate::photo::read::KeyedRoots;

    let sha = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
    let key = format!("projects/7/originals/01/{sha}");
    let bytes = b"\xff\xd8bucket";
    let memory = Arc::new(object_store::memory::InMemory::new());
    let durable = Durable::from_store_named(
        Arc::clone(&memory) as Arc<dyn ObjectStore>,
        Backend::Streamed,
        true,
        Some("photos".to_owned()),
    );
    let stub = StubPipeline::new(None)
        .with_roots(KeyedRoots::new(None, None, 1 << 20).expect("no roots"))
        .with_store(Some(Arc::new(DerivedStore::new(durable))));
    let by_key = |claim: &[u8]| {
        let mut p = photo(b"", FRAME, None);
        p.image = ImageInput::File(FileRef::new(&key, FileClaim::of(claim)).expect("key"));
        p
    };
    assert!(
        stub.check_source(&FileRef::new(&key, FileClaim::of(bytes)).expect("key"))
            .is_ok()
    );
    let gone = stub.process(by_key(bytes)).await.expect("answer");
    assert_eq!(gone.status, "missing");
    let path = object_store::path::Path::from(key.as_str());
    memory
        .put(&path, bytes.to_vec().into())
        .await
        .expect("stored");
    let read = stub.process(by_key(bytes)).await.expect("answer");
    assert_eq!(read.status, "ok");
    let other = stub
        .process(by_key(b"\xff\xd8other"))
        .await
        .expect("answer");
    assert_eq!(other.status, "changed");
}

/// `top_k` classes of every box, and every box classified, for a detector's boxes and for the
/// request's.
#[tokio::test]
async fn a_classify_plan_answers_the_three_class_tensors_of_every_box() {
    const DETECTED: &str = r#"{"version": 1, "branches": ["detect", "classify_crops"], "detector": {"model": "d", "input_size": 640, "letterbox_fill": 114}, "crop_classify": {"model": "c", "size": 224, "batch": 32, "crop_recipe": "center_crop_antialias", "top_k": 3}}"#;
    const BOXES: &str = r#"{"version": 1, "branches": ["classify_crops"], "crop_classify": {"model": "c", "size": 224, "batch": 32, "crop_recipe": "center_crop_antialias", "top_k": 3}}"#;
    let stub = StubPipeline::new(None);
    let given = vec![[0.0, 0.0, 0.5, 0.5]; 3];
    for (plan, boxes, rows) in [(DETECTED, None, 2), (BOXES, Some(given), 3)] {
        let answer = stub
            .process(photo(b"\xff\xd8x", plan, boxes))
            .await
            .expect("answer");
        assert_eq!(answer.branches["classify_crops"], BranchState::Ok);
        let get = |name: &str| {
            answer
                .outputs
                .iter()
                .find(|(n, _)| n == name)
                .map(|(_, t)| t.clone())
                .expect(name)
        };
        assert_eq!(
            get("crop_class_ids"),
            Tensor::Int32 {
                shape: vec![rows, 3],
                data: [0, 1, 2].repeat(rows as usize),
            }
        );
        assert_eq!(
            get("crop_class_scores"),
            Tensor::Fp32 {
                shape: vec![rows, 3],
                data: [0.5, 0.25, 0.125].repeat(rows as usize),
            }
        );
        assert_eq!(
            get("crop_classified"),
            Tensor::Bool {
                shape: vec![rows],
                data: vec![true; rows as usize],
            }
        );
    }
}

/// The scores of the detections `plan` found in `image`.
async fn detection_scores(stub: &StubPipeline, image: &[u8], plan: &str) -> Vec<f32> {
    let answer = stub
        .process(photo(image, plan, None))
        .await
        .expect("answer");
    let scores = answer.outputs.into_iter().find(|(n, _)| n == "det_scores");
    let Some((_, Tensor::Fp32 { data, .. })) = scores else {
        panic!("no det_scores");
    };
    data
}

#[tokio::test]
async fn a_score_floor_the_stubs_score_does_not_pass_finds_nothing() {
    let floor = |conf: f64| {
        FRAME.replace(
            r#""letterbox_fill": 114}"#,
            &format!(r#""letterbox_fill": 114, "suppression": {{"conf": {conf}}}}}"#),
        )
    };
    let picture = tiny_jpeg().expect("a picture");
    for (stub, image, found) in [
        (StubPipeline::new(None), &b"\xff\xd8x"[..], 2),
        (StubPipeline::new(None).with_decode(), &picture[..], 1),
    ] {
        let kept = detection_scores(&stub, image, &floor(0.5)).await;
        assert_eq!(kept.len(), found);
        // the engine keeps a row that scores strictly above the floor, so a floor of the score drops it
        assert!(detection_scores(&stub, image, &floor(0.9)).await.is_empty());
        assert!(detection_scores(&stub, image, &floor(1.0)).await.is_empty());
    }
}

#[tokio::test]
async fn the_conformance_kits_word_holds_a_photo_and_then_answers_it() {
    let stub = Arc::new(StubPipeline::new(None).with_decode());
    let p = photo(b"fake:hold_ms=300", FRAME, None);
    let state = Arc::clone(&p.request);
    let began = Instant::now();
    let running = tokio::spawn({
        let stub = Arc::clone(&stub);
        async move { stub.process(p).await }
    });
    tokio::time::sleep(Duration::from_millis(50)).await;
    assert_eq!(state.stage(), "detect");
    let answer = running.await.expect("joined").expect("answered");
    assert!(began.elapsed() >= Duration::from_millis(300));
    assert_eq!(answer.status, "ok");
    // the kit's other word is no steering: it is bytes that are no picture
    let answer = stub
        .process(photo(b"fake:corrupt", FRAME, None))
        .await
        .expect("answered");
    assert_eq!(answer.status, "corrupt");
}
