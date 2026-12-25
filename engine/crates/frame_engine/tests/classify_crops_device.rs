//! `classify_crops` on a card: a converted classification model over the boxes of one photo,
//! through the photo flow. The photo is a PNG of the model's input size, so the box that covers it
//! reaches the model as the picture's own bytes (the host route decodes a PNG exactly, and a
//! resample to the same size changes nothing): its classes are compared with what the reference
//! implementation gives those bytes. Needs a card:
//! `CUDA_VISIBLE_DEVICES=2 cargo test -p frame_engine --features gpu-tests --test classify_crops_device`.
#![cfg(feature = "gpu-tests")]

mod yolo_card;

use std::io::Cursor;
use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, Instant};

use bytes::Bytes;
use frame_engine::admission::RequestClock;
use frame_engine::branches::ocr::ctc::CtcDecoder;
use frame_engine::colour::ColourStep;
use frame_engine::engine::Gpu;
use frame_engine::metrics::Metrics;
use frame_engine::photo::budget::{GpuBudget, HostDecodeBudget};
use frame_engine::photo::read::KeyedRoots;
use frame_engine::photo::{PhotoFlow, PhotoSettings};
use frame_engine::pipeline::{ImageInput, Photo, PhotoAnswer, RequestState, Tensor};
use frame_engine::repository::ModelRepository;
use frame_engine::wire::branch_status::BranchState;
use frame_engine::wire::parse_plan;
use gpu_nn::net::fp16::Precision;
use prometheus_client::metrics::gauge::Gauge;
use yolors::arch::{Spec, Task};
use yolors::manifest::Manifest;
use yolors::reference::{Tensor as Reference, Weights, forward};

use self::yolo_card::{Card, classifier_repository};

const NAME: &str = "classifier_under_test";
/// The device tolerance of `yolors` for a classifier in FP32 (`yolors/tests/device_gpu.rs`).
const WITHIN: f32 = 1e-4;

fn photo_flow(gpu: Gpu, metrics: Arc<Metrics>) -> PhotoFlow<Gpu, GpuBudget> {
    PhotoFlow {
        device: Arc::new(gpu),
        budget: GpuBudget::new(1, 1 << 30, 5.0, Gauge::default()),
        host: HostDecodeBudget::new(64 << 20, 5.0, Gauge::default()),
        settings: PhotoSettings {
            min_megapixels: 0.0,
            max_megapixels: 100.0,
            decoders: op_config::formats::decoders_of_setting(None).expect("every decoder"),
            budget_bytes: 1 << 30,
            budget_wait: Duration::from_secs(5),
            slab_wait: Duration::from_secs(5),
            window: 4 << 20,
            keyed: Arc::new(KeyedRoots::none()),
        },
        metrics,
        colour: ColourStep::new(2, Gauge::default()),
        dictionary: Arc::new(CtcDecoder::from_text("a\n")),
        derived: None,
    }
}

/// The whole `side` square picture and its middle quarter as the given boxes, `top_k` classes each,
/// one box a call.
fn photo(rgb: &[u8], side: usize, top_k: usize) -> Photo {
    let mut png = Vec::new();
    image::RgbImage::from_raw(side as u32, side as u32, rgb.to_vec())
        .expect("a picture")
        .write_to(&mut Cursor::new(&mut png), image::ImageFormat::Png)
        .expect("a PNG");
    let plan = format!(
        r#"{{"version": 1, "branches": ["classify_crops"], "crop_classify": {{"model": "{NAME}", "size": {side}, "batch": 1, "crop_recipe": "center_crop_antialias", "top_k": {top_k}}}}}"#
    );
    Photo {
        image: ImageInput::Bytes(Bytes::from(png)),
        plan: parse_plan(plan.as_bytes(), true, false).expect("plan"),
        boxes: Some(vec![[0.0, 0.0, 1.0, 1.0], [0.25, 0.25, 0.75, 0.75]]),
        derived: None,
        request: Arc::new(RequestState::new(RequestClock::start(Instant::now(), 60.0))),
    }
}

/// The reference implementation's probabilities of the interleaved `rgb` picture, FP32.
fn reference(spec: &Spec, weights: &Path, side: usize, rgb: &[u8]) -> Vec<f32> {
    let weights = Weights::read(weights).expect("the weights");
    let planes = (0..3)
        .flat_map(|c| rgb.iter().skip(c).step_by(3).map(|&v| f32::from(v)))
        .collect();
    let input = Reference::new(vec![1, 3, side, side], planes);
    forward(spec, &weights, &input).rows.data
}

/// The ids and scores of the answer, `top_k` of each per box.
fn classes_of(answer: &PhotoAnswer, top_k: usize) -> (Vec<i32>, Vec<f32>) {
    let get = |name: &str| {
        answer
            .outputs
            .iter()
            .find(|(n, _)| n == name)
            .map_or_else(|| panic!("no output {name}"), |(_, t)| t)
    };
    let shape = [2, i64::try_from(top_k).expect("a width")];
    let Tensor::Bool { data, .. } = get("crop_classified") else {
        panic!("crop_classified is BOOL")
    };
    assert_eq!(data, &[true, true]);
    let Tensor::Int32 {
        shape: of,
        data: ids,
    } = get("crop_class_ids")
    else {
        panic!("crop_class_ids is INT32")
    };
    assert_eq!(of, &shape);
    let Tensor::Fp32 {
        shape: of,
        data: scores,
    } = get("crop_class_scores")
    else {
        panic!("crop_class_scores is FP32")
    };
    assert_eq!(of, &shape);
    (ids.clone(), scores.clone())
}

#[tokio::test(flavor = "multi_thread")]
#[ignore = "needs a card: scripts/test/gpu_device_tests.sh runs it"]
async fn each_box_of_a_photo_gets_the_classes_the_reference_gives_its_pixels() {
    gpu_parity::inputs::require_gpu_switch();
    let source = gpu_parity::inputs::required_path(
        "OP_CLS_TEST_MODEL_DIR",
        "the folder of one converted classify model (model.json and its weights)",
    );
    let manifest = Manifest::read(&source).expect("model.json");
    let spec = Spec::from_manifest(&manifest).expect("a built-in template");
    assert_eq!(spec.task, Task::Classify, "{}", manifest.name);
    let (h, w) = manifest.input_hw().expect("an input size");
    assert_eq!(h, w, "crop_classify cuts a square");
    let classes = manifest.class_names.len();
    let top_k = classes.min(5);
    let rgb: Vec<u8> = (0..h * w * 3).map(|i| (i * 7 % 251) as u8).collect();

    let root = classifier_repository(NAME, &source, &manifest, ((h, w), classes));
    let Card {
        gpu,
        repository,
        metrics,
    } = yolo_card::card(root.path(), Precision::Fp32);
    repository.load(NAME).await.expect("the classifier loads");
    let flow = photo_flow(gpu, metrics);

    let answer = flow.process(photo(&rgb, h, top_k)).await.expect("answer");
    assert_eq!(answer.status, "ok");
    assert_eq!(answer.branches["classify_crops"], BranchState::Ok);
    let (ids, scores) = classes_of(&answer, top_k);

    let want = reference(&spec, &source.join(&manifest.file.name), h, &rgb);
    let mut best = want.clone();
    best.sort_by(|a, b| b.total_cmp(a));
    for rank in 0..top_k {
        // two classes a rounding apart may swap: each rank's score and its class's own agree
        let column = usize::try_from(ids[rank]).expect("a column");
        for near in [best[rank], want[column]] {
            assert!(
                (scores[rank] - near).abs() <= WITHIN,
                "rank {rank}: class {column} at {} against {near}",
                scores[rank]
            );
        }
    }
    let second = &scores[top_k..];
    assert!(second.windows(2).all(|w| w[0] >= w[1]), "{second:?}");
    assert!(
        ids.iter()
            .all(|id| usize::try_from(*id).is_ok_and(|id| id < classes)),
        "{ids:?}"
    );

    // every model thread ends before the card side is dropped, as at the engine's close
    let unload = tokio::task::spawn_blocking(move || repository.unload_all());
    let failed = unload.await.expect("the unload ran");
    assert!(failed.is_empty(), "{failed:?}");
    drop(flow);
}
