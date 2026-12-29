//! A real classifier on a card, end to end over the tensor route: a converted classify model is put
//! into a repository of its own, loaded by name, called with `ModelInfer`, and its probabilities
//! are compared with the host's, FP32 and FP16. The tiny fixtures of `yolors` cannot be used here:
//! their scale is not one of the built-in templates the engine loads by. Needs a card:
//! `CUDA_VISIBLE_DEVICES=2 cargo test -p frame_engine --features gpu-tests --test yolo_tasks_device`.
//!
//! The same for a converted oriented-box model (`OP_OBB_TEST_MODEL_DIR`): the rotated boxes it
//! serves over the route are the host's.
//!
//! The classifier on TensorRT against `rust`, on photos (`OP_TRT_TEST_PHOTOS`, `OP_TRT_LIB_DIR`): its folder then
//! also holds the engines `export/trt/build_engines.py --needed` built for it (`trt/`).
#![cfg(feature = "gpu-tests")]

mod classifier_rig;
mod device_rig;
mod oriented_rig;
mod yolo_card;

use std::path::Path;
use std::sync::Arc;

use frame_engine::engine::Gpu;
use frame_engine::front::door::let_in;
use frame_engine::front::{Front, FrontConfig};
use frame_engine::metrics::Metrics;
use frame_engine::pipeline::{Photo, PhotoAnswer, Pipeline, PipelineError, TensorCall};
use frame_engine::proto::grpc_inference_service_server::GrpcInferenceService;
use frame_engine::proto::model_infer_request::InferInputTensor;
use frame_engine::proto::{ModelInferRequest, RepositoryModelLoadRequest};
use frame_engine::repository::{ModelRepository, NativeRepository};
use gpu_frame::OutputTensor;
use gpu_nn::net::fp16::Precision;
use gpu_runtime::CudaDevice;
use tokio::sync::Notify;
use tonic::Request;
use yolors::arch::{Spec, Task, lower};
use yolors::exec::HostSession;
use yolors::manifest::Manifest;
use yolors::reference::{Tensor, Weights, forward};

use self::classifier_rig::classifier_repository;
use self::device_rig::{native_on_tensorrt_at, photos_of, planes};
use self::oriented_rig::oriented_repository;
use self::yolo_card::Card;

const NAME: &str = "classifier_under_test";
/// The images of one call.
const BATCH: usize = 2;
/// The device tolerance of `yolors` for a classifier in FP32 (`yolors/tests/device_gpu.rs`).
const FP32_WITHIN: f32 = 1e-4;
/// The FP16 bar of `yolors` for a score (`yolors/tests/common/mod.rs`).
const FP16_WITHIN: f32 = 1.0 / 1024.0;

/// The engine's pipeline with its tensor side only: the card's tensor calls over the native
/// repository, as `GpuPipeline` makes them, without the photo flow.
struct TensorSide {
    gpu: Gpu,
    repository: NativeRepository<CudaDevice>,
    wake: Notify,
}

impl Pipeline for TensorSide {
    fn ready(&self) -> bool {
        true
    }

    fn lost(&self) -> bool {
        false
    }

    fn wake(&self) -> &Notify {
        &self.wake
    }

    async fn check(&self) {}

    fn tensor_model_ready(&self, model: &str) -> bool {
        self.repository.is_ready(model)
    }

    async fn infer_tensors(&self, call: TensorCall) -> Result<Vec<OutputTensor>, PipelineError> {
        self.gpu.infer_host(call).await
    }

    async fn process(&self, _photo: Photo) -> Result<PhotoAnswer, PipelineError> {
        Err(PipelineError::Engine("this rig takes no photos".into()))
    }
}

/// The card side over the repository at `root` with every family on TensorRT: the engine of `precision` beside
/// each model's weights, or the model is refused.
fn tensorrt_card(root: &Path, precision: Precision) -> Card {
    let (native, _) = native_on_tensorrt_at(&yolo_card::config(root), None, precision)
        .expect("the engine starts on TensorRT");
    yolo_card::over(native, Metrics::new())
}

/// The front over a started card.
fn card_front(card: Card) -> (Front<TensorSide>, NativeRepository<CudaDevice>) {
    let Card {
        gpu,
        repository,
        metrics,
    } = card;
    let pipeline = Arc::new(TensorSide {
        gpu,
        repository: repository.clone(),
        wake: Notify::new(),
    });
    let config = FrontConfig {
        max_in_flight: 4,
        request_deadline_seconds: 120.0,
    };
    let models: Arc<dyn ModelRepository> = Arc::new(repository.clone());
    let front = Front::with_repository(pipeline, metrics, config, models).0;
    (front, repository)
}

/// What `ModelInfer` answers for each of `batches` (`[BATCH, 3, h, w]` each) once model `name` of `card`'s
/// repository is loaded: the values of `output0`, whose shape is checked to be `[BATCH, row..]`.
async fn served(
    card: Card,
    name: &str,
    (h, w): (usize, usize),
    row: &[usize],
    batches: &[Vec<u8>],
) -> Vec<Vec<f32>> {
    let (front, repository) = card_front(card);
    front
        .repository_model_load(Request::new(RepositoryModelLoadRequest {
            model_name: name.into(),
            ..Default::default()
        }))
        .await
        .expect("the model loads");
    let dim = |v: usize| i64::try_from(v).expect("a dimension");
    let shape: Vec<i64> = [BATCH].iter().chain(row).map(|&v| dim(v)).collect();
    let mut all = Vec::with_capacity(batches.len());
    for images in batches {
        let answer = front
            .model_infer(let_in(ModelInferRequest {
                model_name: name.into(),
                inputs: vec![InferInputTensor {
                    name: "images".into(),
                    datatype: "UINT8".into(),
                    shape: vec![dim(BATCH), 3, dim(h), dim(w)],
                    ..Default::default()
                }],
                raw_input_contents: vec![bytes::Bytes::copy_from_slice(images)],
                ..Default::default()
            }))
            .await
            .expect("answered")
            .into_inner();
        assert_eq!(answer.outputs.len(), 1);
        assert_eq!(answer.outputs[0].name, "output0");
        assert_eq!(answer.outputs[0].datatype, "FP32");
        assert_eq!(answer.outputs[0].shape, shape);
        all.push(
            answer.raw_output_contents[0]
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| f32::from_le_bytes(*b))
                .collect(),
        );
    }
    // every model thread ends before the card side is dropped, as at the engine's close
    let unload = tokio::task::spawn_blocking(move || repository.unload_all());
    let failed = unload.await.expect("the unload ran");
    assert!(failed.is_empty(), "{failed:?}");
    drop(front);
    all
}

/// The probabilities the reference implementation gives in FP32, image after image.
fn reference_fp32(spec: &Spec, weights: &Path, (h, w): (usize, usize), images: &[u8]) -> Vec<f32> {
    let weights = Weights::read(weights).expect("the weights");
    let pixels = images.iter().map(|&v| f32::from(v)).collect();
    let input = Tensor::new(vec![BATCH, 3, h, w], pixels);
    forward(spec, &weights, &input).rows.data
}

/// The probabilities the host runner gives in FP16, image after image.
fn host_fp16(
    spec: &Spec,
    (source, manifest): (&Path, &Manifest),
    hw: (usize, usize),
    images: &[u8],
) -> Vec<f32> {
    let lowered = lower(spec, hw).expect("a lowering");
    let weights = yolors::weights::load(source, manifest, &lowered.weights).expect("the weights");
    let (host, _) = HostSession::new(spec, hw, weights).expect("a host session");
    host.run_at(Precision::Fp16, BATCH, images)
        .expect("a host run")
        .answers
        .iter()
        .flat_map(|a| a.classes().expect("probabilities").probs.iter().copied())
        .collect()
}

fn assert_within(what: &str, got: &[f32], want: &[f32], within: f32) {
    assert_eq!(got.len(), want.len(), "{what}");
    for (at, (g, w)) in got.iter().zip(want).enumerate() {
        assert!(
            (g - w).abs() <= within,
            "{what} value {at}: {g} against {w}"
        );
    }
}

#[tokio::test(flavor = "multi_thread")]
#[ignore = "needs a card: scripts/test/gpu_device_tests.sh runs it"]
async fn a_classifier_loaded_by_name_answers_its_class_probabilities_over_the_tensor_route() {
    gpu_parity::inputs::require_gpu_switch();
    let source = gpu_parity::inputs::required_path(
        "OP_CLS_TEST_MODEL_DIR",
        "the folder of one converted classify model (model.json and its weights)",
    );
    let manifest = Manifest::read(&source).expect("model.json");
    let spec = Spec::from_manifest(&manifest).expect("a built-in template");
    assert_eq!(spec.task, Task::Classify, "{}", manifest.name);
    let hw = manifest.input_hw().expect("an input size");
    let shape = (hw, manifest.class_names.len());
    let images: Vec<u8> = (0..BATCH * 3 * hw.0 * hw.1)
        .map(|i| (i * 7 % 251) as u8)
        .collect();
    let repository = classifier_repository(NAME, &source, &manifest, shape);

    let answer = async |precision| {
        let card = yolo_card::card(repository.path(), precision);
        let one = std::slice::from_ref(&images);
        served(card, NAME, hw, &[shape.1], one).await.concat()
    };
    let fp32 = answer(Precision::Fp32).await;
    let want = reference_fp32(&spec, &source.join(&manifest.file.name), hw, &images);
    assert_within("FP32", &fp32, &want, FP32_WITHIN);

    let fp16 = answer(Precision::Fp16).await;
    let want = host_fp16(&spec, (&source, &manifest), hw, &images);
    assert_within("FP16", &fp16, &want, FP16_WITHIN);
}

const OBB_NAME: &str = "oriented_under_test";
/// The rows of one image's oriented answer.
const OBB_ROWS: [usize; 2] = [300, 7];
/// The input side the oriented model is served at here: the host references at the 1024 it is
/// converted at would take far longer.
const OBB_SIDE: usize = 320;
/// The best boxes of each image that are compared.
const OBB_COMPARED: usize = 20;

/// A row of an oriented answer: `cx, cy, w, h, score, class, angle`.
type Turned = [f32; 7];

/// Two images of bright blocks on a dark ground, of another size in each, so that each image has
/// boxes of its own.
fn oriented_images() -> Vec<u8> {
    let plane = OBB_SIDE * OBB_SIDE;
    (0..BATCH * 3 * plane)
        .map(|i| {
            let (x, y) = (i % OBB_SIDE, i / OBB_SIDE % OBB_SIDE);
            let (wide, high) = [(64, 24), (40, 96)][i / (3 * plane)];
            if (x / wide + y / high).is_multiple_of(2) {
                220
            } else {
                40
            }
        })
        .collect()
}

/// The rows that hold a box (a score above zero) of each image of `[BATCH, rows, 7]` values.
fn boxes_per_image(values: &[f32]) -> Vec<Vec<Turned>> {
    values
        .chunks(values.len() / BATCH)
        .map(|image| {
            let rows = image.as_chunks::<7>().0;
            rows.iter().copied().filter(|r| r[4] > 0.0).collect()
        })
        .collect()
}

/// The boxes the host runner gives in FP16, image after image.
fn oriented_host_fp16(
    spec: &Spec,
    (source, manifest): (&Path, &Manifest),
    hw: (usize, usize),
    images: &[u8],
) -> Vec<Vec<Turned>> {
    let lowered = lower(spec, hw).expect("a lowering");
    let weights = yolors::weights::load(source, manifest, &lowered.weights).expect("the weights");
    let (host, _) = HostSession::new(spec, hw, weights).expect("a host session");
    host.run_at(Precision::Fp16, BATCH, images)
        .expect("a host run")
        .answers
        .iter()
        .map(|a| {
            let found = a.oriented().expect("oriented boxes");
            found
                .rows
                .iter()
                .map(|d| {
                    let [cx, cy, w, h] = d.rbox;
                    [cx, cy, w, h, d.score, d.class as f32, d.angle]
                })
                .collect()
        })
        .collect()
}

/// Each of the [`OBB_COMPARED`] best boxes of `want`, image by image, is a row of `got` of its own:
/// the same class, and every other value within `within(column, value)`. Rows are matched, not
/// compared by place: two scores a rounding apart may swap.
fn assert_boxes_served(
    what: &str,
    got: &[Vec<Turned>],
    want: &[Vec<Turned>],
    within: impl Fn(usize, f32) -> f32,
) {
    assert_eq!((got.len(), want.len()), (BATCH, BATCH), "{what}");
    for (image, (got, want)) in got.iter().zip(want).enumerate() {
        assert!(
            got.windows(2).all(|w| w[0][4] >= w[1][4] - 1e-6),
            "{what} image {image}: not best first"
        );
        assert!(
            !want.is_empty(),
            "{what} image {image}: the host found no box to compare"
        );
        let mut free = vec![true; got.len()];
        for w in want.iter().take(OBB_COMPARED) {
            let at = got.iter().zip(&free).position(|(g, &unused)| {
                unused
                    && (0..7).all(|column| match column {
                        5 => g[column].to_bits() == w[column].to_bits(),
                        _ => (g[column] - w[column]).abs() <= within(column, w[column]),
                    })
            });
            let at = at.unwrap_or_else(|| panic!("{what} image {image}: no row matches {w:?}"));
            free[at] = false;
        }
    }
}

#[tokio::test(flavor = "multi_thread")]
#[ignore = "needs a card: scripts/test/gpu_device_tests.sh runs it"]
async fn an_oriented_box_model_loaded_by_name_answers_the_hosts_boxes_over_the_tensor_route() {
    gpu_parity::inputs::require_gpu_switch();
    let source = gpu_parity::inputs::required_path(
        "OP_OBB_TEST_MODEL_DIR",
        "the folder of one converted YOLO26 oriented-box model (model.json and its weights)",
    );
    let repository = oriented_repository(OBB_NAME, OBB_SIDE, &source);
    let version = repository.path().join(OBB_NAME).join("1");
    let manifest = Manifest::read(&version).expect("model.json");
    let spec = Spec::from_manifest(&manifest).expect("a built-in template");
    assert_eq!(spec.task, Task::Obb, "{}", manifest.name);
    let hw = (OBB_SIDE, OBB_SIDE);
    let images = oriented_images();

    let answer = async |precision| {
        let card = yolo_card::card(repository.path(), precision);
        let one = std::slice::from_ref(&images);
        served(card, OBB_NAME, hw, &OBB_ROWS, one).await.concat()
    };
    let fp32 = answer(Precision::Fp32).await;
    let want = reference_fp32(&spec, &version.join(&manifest.file.name), hw, &images);
    // the bar `yolors` holds its rows to against a reference summed in `f64`
    assert_boxes_served(
        "FP32",
        &boxes_per_image(&fp32),
        &boxes_per_image(&want),
        |_, value| 2e-3 + 2e-4 * value.abs(),
    );

    let fp16 = answer(Precision::Fp16).await;
    let want = oriented_host_fp16(&spec, (&version, &manifest), hw, &images);
    assert_boxes_served("FP16", &boxes_per_image(&fp16), &want, |column, _| {
        step_of(column, OBB_SIDE) * FP16_WITHIN
    });
}

/// What one FP16 step of an oriented row's `column` is measured against: the input side for a box, one for a
/// score, a half turn for the angle.
fn step_of(column: usize, side: usize) -> f32 {
    match column {
        4 => 1.0,
        6 => std::f32::consts::PI,
        _ => side as f32,
    }
}

/// The photos compared on the two executors, [`BATCH`] a call.
const PHOTOS: usize = 16;

/// The first [`PHOTOS`] photos of the folder `variable` names, resized to `hw`, in batches of [`BATCH`].
fn photo_batches(variable: &str, hw: (usize, usize)) -> Vec<Vec<u8>> {
    let photos = photos_of(variable);
    assert!(photos.len() >= PHOTOS, "{} photos", photos.len());
    photos[..PHOTOS]
        .chunks(BATCH)
        .map(|c| c.iter().flat_map(|p| planes(p, hw, (0, 1))).collect())
        .collect()
}

/// The TensorRT engines built beside the weights of `source`, copied beside those of `version`.
fn with_engines(source: &Path, version: &Path) {
    let built = source.join("trt");
    let engines = std::fs::read_dir(&built).unwrap_or_else(|e| {
        panic!(
            "{}: {e}; build the engines with export/trt/build_engines.py --needed",
            built.display()
        )
    });
    for engine in engines {
        let engine = engine.expect("an engine folder");
        let to = version.join("trt").join(engine.file_name());
        std::fs::create_dir_all(&to).expect("an engine folder");
        for file in std::fs::read_dir(engine.path()).expect("the engine's files") {
            let file = file.expect("an engine file");
            std::fs::copy(file.path(), to.join(file.file_name())).expect("a copy");
        }
    }
}

#[tokio::test(flavor = "multi_thread")]
#[ignore = "needs a card: scripts/test/gpu_device_tests.sh runs it"]
async fn a_classifier_on_tensorrt_answers_the_rust_top_class_of_photos() {
    gpu_parity::inputs::require_gpu_switch();
    let source = gpu_parity::inputs::required_path(
        "OP_CLS_TEST_MODEL_DIR",
        "the folder of one converted classify model and its TensorRT engines",
    );
    let manifest = Manifest::read(&source).expect("model.json");
    // an engine is built for its model's name
    let name = manifest.name.as_str();
    let hw = manifest.input_hw().expect("an input size");
    let classes = manifest.class_names.len();
    let batches = photo_batches("OP_TRT_TEST_PHOTOS", hw);
    let repository = classifier_repository(name, &source, &manifest, (hw, classes));
    with_engines(&source, &repository.path().join(name).join("1"));
    let root = repository.path();

    // the top class only: the project has no bar for a TensorRT engine's probabilities against `rust`'s
    for precision in [Precision::Fp32, Precision::Fp16] {
        let rust = yolo_card::card(root, precision);
        let rust = served(rust, name, hw, &[classes], &batches).await.concat();
        let trt = tensorrt_card(root, precision);
        let trt = served(trt, name, hw, &[classes], &batches).await.concat();
        let best = |row: &[f32]| (0..classes).max_by(|&a, &b| row[a].total_cmp(&row[b]));
        for (at, (t, r)) in trt.chunks(classes).zip(rust.chunks(classes)).enumerate() {
            assert_eq!(best(t), best(r), "{precision:?} photo {at}: top-1");
        }
    }
}

/// The score from which a box is one a caller sees: the product's default confidence.
const CONFIDENT: f32 = 0.25;
/// How far a box's partner may be: its centre in input pixels, its angle in radians. Under the
/// space between two neighbouring objects and over the rounding of the two executors.
const NEAR: (f32, f32) = (8.0, 0.1);
/// Two executors rank nearly equal scores differently, so an answer whose rows are all taken may
/// lack a box this little above its last score.
const AT_THE_CUT: f32 = 0.02;
/// Fewer confident boxes than this that lie clearly off the image axes, and a run has not compared
/// the angles.
const OFF_AXIS: usize = 100;

/// Holds every confident box of one image of `from` to a box of `to`: its class, its centre and
/// its angle, each box of `to` the partner of one. A box no more than [`AT_THE_CUT`] above the last
/// score of `to` may have none; an answer with rows to spare ends in zeros and excuses nothing.
/// Returns the confident boxes and, of them, those off the axes.
fn assert_partnered(from: &[Turned], to: &[Turned], what: &str) -> (usize, usize) {
    let cut = to.iter().map(|b| b[4]).fold(f32::INFINITY, f32::min);
    let mut free = vec![true; to.len()];
    let (mut seen, mut off_axis) = (0, 0);
    for a in from.iter().filter(|b| b[4] >= CONFIDENT) {
        seen += 1;
        off_axis += usize::from(a[6].abs() > NEAR.1);
        let far = |b: &Turned| (b[0] - a[0]).hypot(b[1] - a[1]);
        let partner = (0..to.len())
            .filter(|&i| free[i] && to[i][5].to_bits() == a[5].to_bits())
            .min_by(|&i, &j| far(&to[i]).total_cmp(&far(&to[j])))
            .filter(|&i| far(&to[i]) <= NEAR.0 && (to[i][6] - a[6]).abs() <= NEAR.1);
        match partner {
            Some(i) => free[i] = false,
            None => assert!(a[4] <= cut + AT_THE_CUT, "{what}: no box like {a:?}"),
        }
    }
    (seen, off_axis)
}

/// The network in TensorRT and in our own kernels round differently, so the two answers are held box
/// for box, both ways, not value for value: a TensorRT answer with a wrong angle map, box map or
/// photo leaves confident boxes without a partner.
#[tokio::test(flavor = "multi_thread")]
#[ignore = "needs a card: scripts/test/gpu_device_tests.sh runs it"]
async fn an_oriented_box_model_on_tensorrt_answers_the_rust_boxes_of_aerial_photos() {
    gpu_parity::inputs::require_gpu_switch();
    let source = gpu_parity::inputs::required_path(
        "OP_OBB_TEST_MODEL_DIR",
        "the folder of one converted YOLO26 oriented-box model and its TensorRT engines",
    );
    let manifest = Manifest::read(&source).expect("model.json");
    let name = manifest.name.as_str();
    let (side, _) = manifest.input_hw().expect("an input size");
    let hw = (side, side);
    let batches = photo_batches("OP_OBB_TEST_PHOTOS", hw);
    let repository = oriented_repository(name, side, &source);
    with_engines(&source, &repository.path().join(name).join("1"));
    let root = repository.path();

    for precision in [Precision::Fp32, Precision::Fp16] {
        let rust = yolo_card::card(root, precision);
        let rust = served(rust, name, hw, &OBB_ROWS, &batches).await;
        let trt = tensorrt_card(root, precision);
        let trt = served(trt, name, hw, &OBB_ROWS, &batches).await;
        let (mut seen, mut off_axis) = (0, 0);
        for (batch, (t, r)) in trt.iter().zip(&rust).enumerate() {
            for (image, (t, r)) in boxes_per_image(t)
                .iter()
                .zip(&boxes_per_image(r))
                .enumerate()
            {
                let at = format!("{precision:?}, photo {}", batch * BATCH + image);
                let found = assert_partnered(r, t, &format!("{at}, tensorrt"));
                assert_partnered(t, r, &format!("{at}, rust"));
                seen += found.0;
                off_axis += found.1;
            }
        }
        assert!(
            off_axis >= OFF_AXIS,
            "{precision:?}: {off_axis} of {seen} confident boxes lie off the axes"
        );
    }
}
