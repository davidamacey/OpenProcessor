//! An engine with a small model repository, a landing folder and the stub pipeline, and what a test
//! reads of the calls it sent.

use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use bytes::Bytes;
use frame_engine::branches::plates::PlatesAnswer;
use frame_engine::engine::native::stub_repository;
use frame_engine::engine::read_roots;
use frame_engine::front::Front;
use frame_engine::front::vision::Vision;
use frame_engine::front::vision::clips::{ClipSpool, Clips, Desk};
use frame_engine::front::vision::masks::{MaskDesk, Masks};
use frame_engine::pipeline::{
    CardFacts, ImageInput, Photo, PhotoAnswer, Pipeline, PipelineError, RequestState, TensorCall,
};
use frame_engine::repository::ModelRepository;
use frame_engine::settings::Settings;
use frame_engine::stub::StubPipeline;
use frame_engine::wire::EnginePlan;
use frame_engine::wire::branch_status::{BranchState, MODEL_ERROR};
use frame_engine::wire::request::RequestError;
use gpu_frame::OutputTensor;
use op_local_file::FileRef;
use op_vision_proto::v1beta1::image_source::Source;
use op_vision_proto::v1beta1::vision_service_client::VisionServiceClient;
use op_vision_proto::v1beta1::{self as pb, FileKey, ImageSource};
use serde_json::Value;
use tempfile::TempDir;
use tokio::sync::{Notify, OwnedMutexGuard, Semaphore};
use tonic::transport::Channel;
use tonic::{Code, Request, Status};
use tonic_types::StatusExt;

use crate::door_host::{APP, Files, Host, PATIENT, signed};

pub const DETECTOR: &str = "yolo26_small_trt";
pub const POSE: &str = "yolo26_small_pose";
pub const CLASSIFIER: &str = "yolo26_small_cls";
/// A second detector, with a fixed input of 320 and other class names.
pub const LITTLE: &str = "little_detector";
/// A detector that is listed and has no weights.
pub const ABSENT: &str = "absent_detector";
/// The models of the text of a picture, and the text tower of the default space.
pub const LINES: &str = "paddleocr_det_trt_uint8";
pub const READER: &str = "paddleocr_rec_trt_uint8";
pub const WORDS: &str = "pe_text_encoder";
/// The models of the number plates.
pub const PLATE_DETECTOR: &str = "plate_detector";
pub const PLATE_READER: &str = "plate_reader";
/// The photo of the landing folder, and one beside it that the app may not read.
pub const KEY: &str = "landing/open/photo.jpg";
pub const CLOSED: &str = "landing/closed/photo.jpg";
/// The photo's bytes: any text that steers nothing.
pub const PHOTO: &[u8] = b"a plain photo";

/// The stub, with what the real engine has and the stub does not: a branch that fails alone, a
/// card, and a queue that tensor calls wait in. It keeps what it was sent.
pub struct Steered {
    stub: StubPipeline,
    failing: Mutex<Option<&'static str>>,
    sent: Mutex<Vec<Sent>>,
    /// The photos in the pipeline now, and the most there were at once.
    running: AtomicUsize,
    peak: AtomicUsize,
    /// Tensor calls take turns here, in the order they came.
    turns: Arc<tokio::sync::Mutex<()>>,
    waiting: AtomicUsize,
    tensors: Mutex<Vec<SentTensors>>,
    /// The photos that begin with [`HELD`] wait here.
    gate: Semaphore,
}

/// What a photo begins with that is not answered before [`Steered::let_go`].
pub const HELD: &[u8] = b"held";

/// What the engine keeps of a tensor call.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SentTensors {
    pub rows: i64,
    /// Whose turn the call is: one key per client.
    pub owner: Option<[u8; 16]>,
}

/// One photo in the pipeline; dropped with it.
struct Running<'a>(&'a AtomicUsize);

impl Drop for Running<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::SeqCst);
    }
}

/// What the engine keeps of a photo it was sent.
#[derive(Clone)]
pub struct Sent {
    pub plan: EnginePlan,
    pub boxes: Option<Vec<[f64; 4]>>,
    pub request: Arc<RequestState>,
}

fn held<T>(lock: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    lock.lock().unwrap_or_else(PoisonError::into_inner)
}

impl Steered {
    /// Fails `branch` of every photo from now on.
    pub fn fail(&self, branch: &'static str) {
        *held(&self.failing) = Some(branch);
    }

    /// The last photo.
    pub fn last(&self) -> Sent {
        held(&self.sent).last().expect("a photo").clone()
    }

    /// The photos the engine was sent.
    pub fn photos(&self) -> usize {
        held(&self.sent).len()
    }

    /// The most photos that were in the pipeline at once.
    pub fn peak(&self) -> usize {
        self.peak.load(Ordering::SeqCst)
    }

    /// Answers the photos that are held.
    pub fn let_go(&self) {
        self.gate.close();
    }

    /// Stops every tensor call until the guard is dropped.
    pub async fn hold_tensors(&self) -> OwnedMutexGuard<()> {
        Arc::clone(&self.turns).lock_owned().await
    }

    /// The tensor calls that came, those still waiting included.
    pub fn tensor_calls(&self) -> usize {
        self.waiting.load(Ordering::SeqCst)
    }

    /// The tensor calls that ran, in order.
    pub fn tensors(&self) -> Vec<SentTensors> {
        held(&self.tensors).clone()
    }
}

impl Pipeline for Steered {
    fn ready(&self) -> bool {
        self.stub.ready()
    }

    fn lost(&self) -> bool {
        self.stub.lost()
    }

    fn wake(&self) -> &Notify {
        self.stub.wake()
    }

    fn card(&self) -> Option<CardFacts> {
        Some(CardFacts {
            name: "a card".to_owned(),
            total_bytes: 100,
            budget_bytes: 60,
            held_bytes: 7,
        })
    }

    async fn check(&self) {
        self.stub.check().await;
    }

    fn check_source(&self, file: &FileRef) -> Result<(), RequestError> {
        self.stub.check_source(file)
    }

    async fn process(&self, photo: Photo) -> Result<PhotoAnswer, PipelineError> {
        held(&self.sent).push(Sent {
            plan: photo.plan.clone(),
            boxes: photo.boxes.clone(),
            request: Arc::clone(&photo.request),
        });
        let now = self.running.fetch_add(1, Ordering::SeqCst) + 1;
        self.peak.fetch_max(now, Ordering::SeqCst);
        let _running = Running(&self.running);
        if matches!(&photo.image, ImageInput::Bytes(bytes) if bytes.starts_with(HELD)) {
            // closed: it is let go
            let _ = self.gate.acquire().await;
        }
        let failing = *held(&self.failing);
        let mut answer = self.stub.process(photo).await?;
        if let Some(state) = failing.and_then(|branch| answer.branches.get_mut(branch)) {
            *state = BranchState::Error(MODEL_ERROR);
        }
        if failing == Some("plates") {
            answer.plates = Some(PlatesAnswer::none(BranchState::Error(MODEL_ERROR)));
        }
        Ok(answer)
    }

    fn tensor_model_ready(&self, model: &str) -> bool {
        self.stub.tensor_model_ready(model)
    }

    async fn infer_tensors(&self, call: TensorCall) -> Result<Vec<OutputTensor>, PipelineError> {
        self.waiting.fetch_add(1, Ordering::SeqCst);
        let _turn = self.turns.lock().await;
        // a model takes time, in which the next call of every other caller comes and waits
        tokio::time::sleep(Duration::from_millis(20)).await;
        let rows = call.inputs.first().and_then(|input| input.shape.first());
        held(&self.tensors).push(SentTensors {
            rows: rows.copied().unwrap_or(0),
            owner: call.turn.owner,
        });
        self.stub.infer_tensors(call).await
    }
}

/// A repository in place of another.
type Wrap = fn(Arc<dyn ModelRepository>) -> Arc<dyn ModelRepository>;

/// How an engine under test differs from the plain one.
pub struct Setup {
    /// The models loaded at the start.
    pub preload: &'static str,
    pub env: &'static [(&'static str, &'static str)],
    /// Stands in for the repository of the model folder.
    pub repository: Option<Wrap>,
    /// Photos the engine admits at once.
    pub max_in_flight: u32,
    /// What looks at the frames of a clip; with it the engine takes clips.
    pub clips: Option<Arc<dyn Clips>>,
    /// What makes the masks; with it the engine answers prompts.
    pub masks: Option<Arc<dyn Masks>>,
    /// Whether the stub decodes the photos, and so knows their displayed size.
    pub decodes: bool,
    /// The calls the app may have in flight.
    pub app_places: u32,
}

impl Default for Setup {
    fn default() -> Self {
        Self {
            preload: "",
            env: &[],
            repository: None,
            max_in_flight: 16,
            clips: None,
            masks: None,
            decodes: false,
            app_places: 2,
        }
    }
}

/// The engine under test.
pub struct Engine {
    pub host: Host,
    pub pipeline: Arc<Steered>,
    pub vision: Arc<Vision>,
    pub desk: Option<Arc<Desk>>,
    pub folder: TempDir,
}

/// Writes the model folder and the landing folder of a test engine under `root`.
pub fn furnish(root: &Path) {
    let models = root.join("models");
    let shipped = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../models");
    let config = |name: &str| {
        std::fs::read_to_string(shipped.join(name).join("config.pbtxt")).expect("a shipped config")
    };
    let write = |name: &str, config: &str, manifest: Option<String>| {
        let folder = models.join(name);
        std::fs::create_dir_all(&folder).expect("a folder");
        std::fs::write(folder.join("config.pbtxt"), config).expect("a config");
        if let Some(manifest) = manifest {
            std::fs::create_dir_all(folder.join("1")).expect("a version");
            std::fs::write(folder.join("1/model.json"), manifest).expect("a manifest");
        }
    };
    let detector = config(DETECTOR);
    let coco = manifest("tiny_detect", &["person", "car", "dog"]);
    write(DETECTOR, &detector, Some(coco));
    let little = detector.replace(DETECTOR, LITTLE).replace("640", "320");
    let farm = manifest("tiny_detect", &["cow", "sheep", "hen"]);
    write(LITTLE, &little, Some(farm));
    write(ABSENT, &detector.replace(DETECTOR, ABSENT), None);
    let person = manifest("tiny_pose26", &["person"]);
    write(POSE, &config(POSE), Some(person));
    let classes = manifest("tiny_cls26", &["cat", "bus", "tree"]);
    write(CLASSIFIER, &classifier(), Some(classes));
    for name in [
        "scrfd_10g_bnkps_uint8",
        "arcface_w600k_r50_uint8",
        "facemesh_v2",
        "blendshape_v2",
        "pe_image_encoder",
        "pe_crop_encoder",
        LINES,
        READER,
        WORDS,
        PLATE_DETECTOR,
        PLATE_READER,
    ] {
        let manifest = format!("{{\"name\": \"{name}\"}}");
        write(name, &config(name), Some(manifest));
    }
    for key in [KEY, CLOSED] {
        let path = root.join(key);
        std::fs::create_dir_all(path.parent().expect("a parent")).expect("a folder");
        std::fs::write(path, PHOTO).expect("a photo");
    }
}

fn classifier() -> String {
    format!(
        "name: \"{CLASSIFIER}\"\nplatform: \"op_native\"\nmax_batch_size: 8\n\
         input [ {{ name: \"images\" data_type: TYPE_UINT8 dims: [ 3, 224, 224 ] }} ]\n\
         output [ {{ name: \"output0\" data_type: TYPE_FP32 dims: [ 3 ] }} ]\n\
         instance_group [ {{ count: 1 kind: KIND_GPU }} ]\n"
    )
}

/// The manifest of one of the repository's tiny models with these class names.
fn manifest(fixture: &str, names: &[&str]) -> String {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../yolors/tests/fixtures")
        .join(fixture)
        .join("model.json");
    let text = std::fs::read_to_string(path).expect("a tiny manifest");
    let mut value: Value = serde_json::from_str(&text).expect("JSON");
    value["class_names"] = serde_json::json!(names);
    value["num_classes"] = serde_json::json!(names.len());
    value.to_string()
}

impl Engine {
    pub async fn start() -> Self {
        Self::with(Setup::default()).await
    }

    /// The engine as `setup` says; the app may read `landing/open` alone.
    pub async fn with(setup: Setup) -> Self {
        let folder = tempfile::tempdir().expect("a folder");
        furnish(folder.path());
        let at = |name: &str| folder.path().join(name).display().to_string();
        let lookup = |name: &str| match name {
            "OP_FRAME_ENGINE_MODEL_DIR" => Some(at("models")),
            "OP_FRAME_ENGINE_LANDING_ROOT" => Some(at("landing")),
            // the size the host serves with (`door_host::config`)
            "OP_FRAME_ENGINE_MAX_MESSAGE_MIB" => Some("8".to_owned()),
            "OP_FRAME_ENGINE_CLIPS" => setup.clips.is_some().then(|| "1".to_owned()),
            "OP_FRAME_ENGINE_CLIP_DIR" => Some(at("clips")),
            "OP_FRAME_ENGINE_PRELOAD" => Some(setup.preload.to_owned()),
            _ => {
                let set = setup.env.iter().find(|(key, _)| *key == name);
                set.map(|(_, value)| (*value).to_owned())
            }
        };
        let settings = Settings::from_lookup(&lookup).expect("settings");
        let vision = Arc::new(Vision::from_settings(&settings, &lookup).expect("the task layer"));
        let models = settings.native.model_dir.clone().expect("a model folder");
        let roots = read_roots(&settings).expect("the landing folder");
        let mut stub = StubPipeline::new(None).with_roots(roots);
        if setup.decodes {
            stub = stub.with_decode();
        }
        let pipeline = Arc::new(Steered {
            stub,
            failing: Mutex::default(),
            sent: Mutex::default(),
            running: AtomicUsize::new(0),
            peak: AtomicUsize::new(0),
            turns: Arc::default(),
            waiting: AtomicUsize::new(0),
            tensors: Mutex::default(),
            gate: Semaphore::new(0),
        });
        let spool = ClipSpool::from_settings(&lookup).expect("the scratch folder");
        let desk = spool.zip(setup.clips.clone());
        let desk = desk.map(|(spool, clips)| Arc::new(Desk::new(clips, spool)));
        let taken = desk.clone();
        let masks = setup.masks.map(|masks| Arc::new(MaskDesk::new(masks)));
        let engine = Arc::clone(&pipeline);
        let layer = Arc::clone(&vision);
        let files = Files::mounting("[\"landing/open\", \"source\"]").allowing(setup.app_places);
        let host = Host::over(files, PATIENT, |metrics, mut config| {
            config.max_in_flight = setup.max_in_flight;
            let made = stub_repository(&models, &settings.native.preload, &metrics.models)
                .expect("a repository");
            let mut repository: Arc<dyn ModelRepository> = Arc::new(made);
            if let Some(wrap) = setup.repository {
                repository = wrap(repository);
            }
            let (front, handle) = Front::with_repository(engine, metrics, config, repository);
            let front = front.with_vision(layer).with_clips(taken);
            (front.with_masks(masks), handle)
        })
        .await;
        Self {
            host,
            pipeline,
            vision,
            desk,
            folder,
        }
    }

    pub async fn client(&self) -> VisionServiceClient<Channel> {
        VisionServiceClient::new(self.host.channel(self.host.addr).await)
    }

    /// What `Analyze` answers the app.
    pub async fn analyze(
        &self,
        request: pb::AnalyzeRequest,
    ) -> Result<pb::AnalyzeResponse, Status> {
        let mut client = self.client().await;
        client
            .analyze(app(request))
            .await
            .map(tonic::Response::into_inner)
    }

    /// What `Detect` answers the app.
    pub async fn detect(&self, request: pb::DetectRequest) -> Result<pb::DetectResponse, Status> {
        let mut client = self.client().await;
        client
            .detect(app(request))
            .await
            .map(tonic::Response::into_inner)
    }

    /// The photos in flight and the app's own calls, as a scrape reads them.
    pub fn held(&self) -> (u32, u32) {
        let text = self.host.metrics.render();
        let photos = text
            .lines()
            .find_map(|line| line.strip_prefix("op_frame_engine_in_flight "))
            .expect("the series");
        (photos.parse().expect("a count"), self.host.held("app"))
    }
}

/// `message` signed by the app.
pub fn app<T>(message: T) -> Request<T> {
    signed("app", APP, message)
}

pub fn bytes(photo: &'static [u8]) -> ImageSource {
    ImageSource {
        source: Some(Source::Content(Bytes::from_static(photo))),
    }
}

pub fn key(key: &str, size: usize) -> ImageSource {
    ImageSource {
        source: Some(Source::Key(FileKey {
            key: key.to_owned(),
            size_bytes: i64::try_from(size).expect("small"),
            content_hash: String::new(),
        })),
    }
}

/// A photo the stub holds far longer than any test waits.
pub const ENDLESS: &[u8] = b"stub:hold_ms=600000,stage=detect";

/// The reason, the field and the retry hint of a refusal, as a client reads them.
pub fn refusal(status: &Status) -> (String, String, Option<Duration>) {
    let details = status.get_error_details();
    let info = details.error_info().expect("a reason");
    assert_eq!(
        info.domain,
        op_vision_proto::reason::ERROR_DOMAIN,
        "{status}"
    );
    let field = details
        .bad_request()
        .and_then(|bad| bad.field_violations.first())
        .map_or_else(String::new, |violation| violation.field.clone());
    let retry = details.retry_info().and_then(|info| info.retry_delay);
    (info.reason.clone(), field, retry)
}

/// The status of a `call` that runs out of time, in the engine's words. The engine ends a call 50 ms before
/// the caller's deadline, and on a busy host the client library's own clock can still be first (`CANCELLED`).
/// That says nothing of the engine, so the call is made again.
pub async fn out_of_time<T>(call: impl AsyncFn() -> Result<T, Status>) -> Status {
    for _ in 0..5 {
        match call().await {
            Ok(_) => panic!("a call that never ends was answered"),
            Err(status) if status.code() == Code::Cancelled => {}
            Err(status) => return status,
        }
    }
    panic!("the client's own clock was first five times");
}

/// The reason of a refusal alone.
pub fn reason(status: &Status) -> String {
    refusal(status).0
}
