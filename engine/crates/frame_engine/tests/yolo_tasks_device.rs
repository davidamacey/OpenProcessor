//! A real classifier on a card, end to end over the tensor route: a converted classify model is put
//! into a repository of its own, loaded by name, called with `ModelInfer`, and its probabilities
//! are compared with the host's, FP32 and FP16. The tiny fixtures of `yolors` cannot be used here:
//! their scale is not one of the built-in templates the engine loads by. Needs a card:
//! `CUDA_VISIBLE_DEVICES=2 cargo test -p frame_engine --features gpu-tests --test yolo_tasks_device`.
#![cfg(feature = "gpu-tests")]

use std::path::Path;
use std::sync::Arc;
use std::time::Duration;

use frame_engine::engine::native::{Native, NativeConfig, Probes, default_ocr_shapes};
use frame_engine::engine::{Gpu, GpuConfig};
use frame_engine::front::{Front, FrontConfig};
use frame_engine::metrics::Metrics;
use frame_engine::models::device::CudaSessions;
use frame_engine::pipeline::{Photo, PhotoAnswer, Pipeline, PipelineError, TensorCall};
use frame_engine::proto::grpc_inference_service_server::GrpcInferenceService;
use frame_engine::proto::model_infer_request::InferInputTensor;
use frame_engine::proto::{ModelInferRequest, RepositoryModelLoadRequest};
use frame_engine::repository::{ModelRepository, NativeRepository};
use gpu_frame::{Context, FramePool, InputArena, OutputTensor};
use gpu_nn::kernels::{Options, open_runtime};
use gpu_nn::net::fp16::Precision;
use gpu_runtime::{CudaDevice, DeviceSelection, GpuError, MemoryProbe};
use tokio::sync::Notify;
use tonic::Request;
use yolors::arch::{Spec, Task, lower};
use yolors::exec::HostSession;
use yolors::manifest::Manifest;
use yolors::reference::{Tensor, Weights, forward};

const NAME: &str = "classifier_under_test";
const MIB: u64 = 1 << 20;
/// The images of one call.
const BATCH: usize = 2;
/// The device tolerance of `yolors` for a classifier in FP32 (`yolors/tests/device_gpu.rs`).
const FP32_WITHIN: f32 = 1e-4;
/// The FP16 bar of `yolors` for a score (`yolors/tests/common/mod.rs`).
const FP16_WITHIN: f32 = 1.0 / 1024.0;

struct Declared;

impl MemoryProbe for Declared {
    fn bytes(&self) -> Result<u64, GpuError> {
        Ok(0)
    }
}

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

/// The front over the repository at `root`, its sessions built at `precision`.
fn card_front(
    root: &Path,
    precision: Precision,
) -> (Front<TensorSide>, NativeRepository<CudaDevice>) {
    let metrics = Metrics::new();
    let selected = DeviceSelection::new(0).resolve_system().expect("card 0");
    let dev = Arc::new(CudaDevice::open(&selected).expect("the card"));
    let runtime = Arc::new(open_runtime(0, Options::default()).expect("kernel runtime"));
    let sessions = Arc::new(CudaSessions::new(
        runtime,
        precision,
        metrics.models.clone(),
    ));
    let cfg = NativeConfig {
        pool_bytes: 256 * MIB,
        reserve_bytes: 1024 * MIB,
        model_dir: root.to_path_buf(),
        call_timeout: Duration::from_secs(60),
        ocr_shapes: default_ocr_shapes(),
        preload: Vec::new(),
        // as with video served: a classifier still has its one shape
        rect_shapes: true,
    };
    let probes = Probes {
        vram: dev.clone(),
        pool: Arc::new(Declared),
    };
    let native = Native::start(dev, probes, &cfg, sessions, &metrics.models).expect("native start");
    let ctx = Context::new(0).expect("context");
    let frames = FramePool::new(&ctx, Arc::clone(&native.frame_pool.cap)).expect("pool");
    let arena = InputArena::new(&ctx, 16 << 20).expect("arena");
    let card = GpuConfig {
        lanes: 1,
        launch_threads: 1,
        finish_threads: 1,
        jpeg_quality: 90,
        crop_max_side: 0,
        stage_sync: false,
    };
    let calls = Arc::clone(&native.process);
    let gpu = Gpu::start(&ctx, frames, arena, &card, calls).expect("the card side");
    let repository = native.repository.clone();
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

/// What `ModelInfer` answers for `images` (`[BATCH, 3, h, w]`) once the model is loaded at
/// `precision`: the values of `output0`, whose shape is checked to be `[BATCH, classes]`.
async fn served(
    root: &Path,
    precision: Precision,
    ((h, w), classes): ((usize, usize), usize),
    images: &[u8],
) -> Vec<f32> {
    let (front, repository) = card_front(root, precision);
    front
        .repository_model_load(Request::new(RepositoryModelLoadRequest {
            model_name: NAME.into(),
            ..Default::default()
        }))
        .await
        .expect("the classifier loads");
    let dim = |v: usize| i64::try_from(v).expect("a dimension");
    let answer = front
        .model_infer(Request::new(ModelInferRequest {
            model_name: NAME.into(),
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
    assert_eq!(answer.outputs[0].shape, [dim(BATCH), dim(classes)]);
    let values = answer.raw_output_contents[0]
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect();
    // every model thread ends before the card side is dropped, as at the engine's close
    let unload = tokio::task::spawn_blocking(move || repository.unload_all());
    let failed = unload.await.expect("the unload ran");
    assert!(failed.is_empty(), "{failed:?}");
    drop(front);
    values
}

/// A repository holding the model of `source` as [`NAME`], with the serving config an upload of a
/// classifier of `classes` classes at `(h, w)` has.
fn repository_of(
    source: &Path,
    manifest: &Manifest,
    ((h, w), classes): ((usize, usize), usize),
) -> tempfile::TempDir {
    let root = tempfile::tempdir().expect("a repository");
    let version = root.path().join(NAME).join("1");
    std::fs::create_dir_all(&version).expect("a version");
    for file in ["model.json", manifest.file.name.as_str()] {
        std::fs::copy(source.join(file), version.join(file)).expect("a model file");
    }
    let config = format!(
        "name: \"{NAME}\"\nplatform: \"op_native\"\nmax_batch_size: 4\n\
         input [ {{ name: \"images\" data_type: TYPE_UINT8 dims: [ 3, {h}, {w} ] }} ]\n\
         output [ {{ name: \"output0\" data_type: TYPE_FP32 dims: [ {classes} ] }} ]\n\
         dynamic_batching {{ preferred_batch_size: [ 2 ] max_queue_delay_microseconds: 100 }}\n\
         instance_group [ {{ count: 1 kind: KIND_GPU }} ]\n"
    );
    std::fs::write(root.path().join(NAME).join("config.pbtxt"), config).expect("the config");
    root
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
    let repository = repository_of(&source, &manifest, shape);

    let fp32 = served(repository.path(), Precision::Fp32, shape, &images).await;
    let want = reference_fp32(&spec, &source.join(&manifest.file.name), hw, &images);
    assert_within("FP32", &fp32, &want, FP32_WITHIN);

    let fp16 = served(repository.path(), Precision::Fp16, shape, &images).await;
    let want = host_fp16(&spec, (&source, &manifest), hw, &images);
    assert_within("FP16", &fp16, &want, FP16_WITHIN);
}
