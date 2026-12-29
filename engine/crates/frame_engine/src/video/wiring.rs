//! The service inside the engine process: the settings, the models' facts, the listener and the
//! drain at SIGTERM.
//!
//! [`spawn`] is the one call `main` makes. It starts nothing unless `OP_VIDEO_ENGINE_PORT` is set;
//! with it, the service listens on that port, shares the photo engine's card resources
//! ([`super::card::CardParts`]) and model sessions, and drains at the same SIGTERM as the engine.
//! [`VideoTask::finished`] lets the engine wait for the drain before it closes the card, so the
//! service has let go of it.

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use gpu_nn::kernels::{Options, open_runtime};
use gpu_track::dcf::device::DcfKernels;
use gpu_track::profile::Profile;
use gpu_video::VideoError;
use tokio::net::TcpListener;
use tokio::signal::unix::{SignalKind, signal};
use tokio::sync::oneshot;
use tokio::task::JoinHandle;

use super::analyser::{AnalyserConfig, FaceModel, ObjectModel, visual_params};
use super::analysers::{Detectors, EngineAnalysers, OBJECT_FILL};
use super::card::{Card, CardParts, GpuPixelsFactory};
use super::device::{FileSources, NvdecDecoders};
use super::encoders::{GroupEncoder, plan_crop_encoder, plan_profile};
use super::metrics::{RunSink, VideoMetrics};
use super::models::{self, DetectorFacts, ModelFactsError};
use super::proto::ModelStatus;
use super::service::{Decoders, Deps, Facts, ServiceConfig, VideoService, serve};
use super::settings::{
    DRAIN, EVENT_QUEUE, FACE_THRESHOLD, FaceInput, IDLE, OBJECT_THRESHOLD, TrackerProfile,
    VideoSettings,
};
use super::slots::Admission;
use super::stage::VideoCalls;
use crate::engine::GpuPipeline;
use crate::front::door::Door;
use crate::pipeline::Pipeline;
use crate::repository::ModelRepository;
use crate::settings::Settings;
use crate::wire::plan::FaceSpec;

/// The folder of the tracker profiles the engine image ships (`docker/frame-engine/Dockerfile`
/// copies `engine/crates/frame_engine/configs/tracker/` there): `OP_VIDEO_TRACKER_PROFILE=<name>`
/// reads `<name>.toml` from it.
pub const SHIPPED_PROFILES: &str = "/usr/share/openprocessor/tracker-profiles";
/// The faces the engine keeps per frame: `topk` of `faces_primary.txt`, the C++ engine's cap.
const MAX_FACES: u32 = 300;
/// `IoU` above which two face boxes are one (`faces.nms` of the photo plan).
const FACE_NMS: f64 = 0.4;
/// The side `OP_VIDEO_FACE_INPUT=640x384` names: the face detector's rectangles are those of a
/// model converted at 640 ([`crate::geometry::DetShape`]).
const RECT_FACE_SIDE: u32 = 640;
/// The card's identity as `Status` reports it.
const CARD: usize = 0;

/// The running service.
pub struct VideoTask {
    stop: oneshot::Sender<()>,
    handle: JoinHandle<()>,
    service: VideoService,
}

impl std::fmt::Debug for VideoTask {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VideoTask").finish_non_exhaustive()
    }
}

impl VideoTask {
    /// Stops the service (it also stops by itself at SIGTERM and SIGINT) and returns when it has
    /// drained and let go of the card.
    pub async fn finished(self) {
        let _ = self.stop.send(());
        if let Err(e) = self.handle.await {
            tracing::error!("the video service ended abnormally: {e}");
        }
    }
}

/// The analyser's settings for the default request, from the models on disk: the object detector
/// the deployment names (`OP_VIDEO_OBJECT_MODEL`) is the one it runs.
///
/// `shipped` is the folder of the profiles the image ships ([`SHIPPED_PROFILES`]).
///
/// # Errors
///
/// A detector has no readable manifest, or the tracker profile is refused.
pub fn analyser_config(
    s: &VideoSettings,
    root: &Path,
    shipped: &Path,
) -> Result<AnalyserConfig, ModelFactsError> {
    let objects = models::object_detector(root, &s.object_model)?;
    let faces = models::face_detector(root, &s.face_model)?;
    if s.inputs.faces == FaceInput::Rect && faces.input_size != RECT_FACE_SIDE {
        return Err(ModelFactsError::Invalid(format!(
            "OP_VIDEO_FACE_INPUT=640x384 is the rectangle of a 640 model, and {} is converted at {}",
            s.face_model, faces.input_size
        )));
    }
    Ok(AnalyserConfig {
        objects: Some(ObjectModel {
            name: s.object_model.clone(),
            input_size: objects.input_size,
            fill: OBJECT_FILL,
            threshold: OBJECT_THRESHOLD,
        }),
        labels: objects.labels,
        ..shared_config(s, root, shipped, faces.input_size)?
    })
}

/// The settings every video shares, with no object detector: all a clip of the task layer starts from,
/// which names its own detector and has its faces found on its stills.
fn shared_config(
    s: &VideoSettings,
    root: &Path,
    shipped: &Path,
    face_size: u32,
) -> Result<AnalyserConfig, ModelFactsError> {
    let profile = tracker_profile(&s.tracker_profile, shipped).map_err(ModelFactsError::Invalid)?;
    let encoders = plan_profile(&profile, root)
        .map_err(|e| ModelFactsError::Invalid(format!("OP_VIDEO_TRACKER_PROFILE: {e}")))?;
    Ok(AnalyserConfig {
        objects: None,
        faces: FaceModel {
            spec: FaceSpec {
                detector: s.face_model.clone(),
                input_size: face_size,
                recogniser: String::new(),
                batch: 1,
                score_min: f64::from(FACE_THRESHOLD),
                nms: FACE_NMS,
                max_faces: MAX_FACES,
                coarse: 0,
                tile_side: 0,
                overlap: 0,
                regions: Vec::new(),
            },
        },
        labels: Vec::new(),
        interval: s.object_interval,
        faces_interval: s.object_interval,
        profile: Arc::new(profile),
        encoders: Arc::new(encoders),
        inputs: s.inputs,
    })
}

/// The tracker profile `OP_VIDEO_TRACKER_PROFILE` names: a shipped profile's file in `shipped`, or
/// the file at the path given. The adopted tracking rules (plan 05 section 3.5, lane
/// v8-video-interval: a frame the detector skipped counts toward a target's age, and the recovery
/// stage runs by overlap and where last seen) are each group's own `rules`, set in the file.
///
/// # Errors
///
/// The text naming the setting, and the group or file the profile is refused for.
pub fn tracker_profile(source: &TrackerProfile, shipped: &Path) -> Result<Profile, String> {
    let path = match source {
        TrackerProfile::Shipped(name) => shipped.join(format!("{name}.toml")),
        TrackerProfile::File(path) => path.clone(),
    };
    Profile::from_file(&path).map_err(|e| format!("OP_VIDEO_TRACKER_PROFILE: {e}"))
}

/// The correlation filter's kernels on card 0, on a kernel runtime of their own (the models' runtime
/// is the in-process runtime's; both are the card's primary context).
fn visual_kernels() -> Result<Arc<DcfKernels>, String> {
    let runtime = open_runtime(CARD, Options::default())
        .map_err(|e| format!("the kernel runtime of the visual tracker: {e}"))?;
    DcfKernels::load(Arc::new(runtime))
        .map(Arc::new)
        .map_err(|e| e.to_string())
}

/// The detect models of the repository on disk, and the ones `LoadModel` has loaded.
struct RepositoryDetectors {
    repository: Arc<dyn ModelRepository>,
    root: PathBuf,
    /// The names `LoadModel` was asked for and answered, in the order it first was.
    loaded: Mutex<Vec<String>>,
    /// The appearance encoders the tracker profile names: the service is ready only while they
    /// serve, and they load at start beside the detectors.
    encoders: Vec<String>,
}

impl RepositoryDetectors {
    fn loaded(&self) -> Vec<String> {
        self.loaded
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }
}

#[tonic::async_trait]
impl Detectors for RepositoryDetectors {
    fn is_ready(&self, name: &str) -> bool {
        self.repository.is_ready(name)
    }

    fn facts(&self, name: &str) -> Result<DetectorFacts, ModelFactsError> {
        models::object_detector(&self.root, name)
    }

    fn latest_version(&self, name: &str) -> Result<PathBuf, ModelFactsError> {
        models::latest_version(&self.root, name)
    }

    fn crop_encoder(&self, name: &str) -> Result<GroupEncoder, String> {
        plan_crop_encoder(&self.root, name)
    }

    async fn load(&self, name: &str) -> Result<bool, String> {
        let loaded = if self.repository.is_ready(name) {
            false
        } else {
            match self.repository.load(name).await {
                Ok(()) => true,
                // another call loaded it between the check and the load
                Err(_) if self.repository.is_ready(name) => false,
                Err(e) => return Err(format!("model {name} did not load: {e}")),
            }
        };
        let mut names = self.loaded.lock().unwrap_or_else(PoisonError::into_inner);
        if !names.iter().any(|n| n == name) {
            names.push(name.to_owned());
        }
        Ok(loaded)
    }
}

/// What `Status` reports, read each time from the repository: ready while both default models
/// serve; the models `LoadModel` loaded are listed beside them.
fn facts(
    detectors: &RepositoryDetectors,
    s: &VideoSettings,
    precision: &str,
    card: &(String, String),
    load_error: &Mutex<Option<String>>,
) -> Facts {
    let repository = &*detectors.repository;
    let names: Vec<&String> = [&s.object_model, &s.face_model]
        .into_iter()
        .chain(&detectors.encoders)
        .collect();
    let built: Vec<bool> = names.iter().map(|n| repository.is_ready(n)).collect();
    let failure = load_error
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .clone();
    let missing = names
        .iter()
        .zip(&built)
        .find(|(_, ready)| !**ready)
        .map(|(n, _)| format!("model {n} is not loaded"));
    let reason = failure.or(missing);
    Facts {
        ready: reason.is_none(),
        not_ready_reason: reason.unwrap_or_default(),
        models: names
            .iter()
            .zip(&built)
            .map(|(n, built)| ((*n).clone(), *built))
            .chain(
                detectors
                    .loaded()
                    .into_iter()
                    .filter(|n| !names.contains(&n))
                    .map(|n| {
                        let built = repository.is_ready(&n);
                        (n, built)
                    }),
            )
            .map(|(name, engine_built)| ModelStatus {
                name,
                precision: precision.to_owned(),
                engine_built,
            })
            .collect(),
        gpu_name: card.0.clone(),
        gpu_uuid: card.1.clone(),
        registry_ok: true,
    }
}

/// Loads the models the service needs; a refusal is kept for `Status`.
async fn load_models(repository: &dyn ModelRepository, names: &[String]) -> Option<String> {
    for name in names {
        if repository.is_ready(name) {
            continue;
        }
        if let Err(e) = repository.load(name).await {
            return Some(format!("model {name} did not load: {e}"));
        }
    }
    None
}

/// The decoders of the card, opened with `video`'s decode-ahead (`OP_VIDEO_DECODE_AHEAD`) as the
/// NVDEC parser's display delay, `ulMaxDisplayDelay` (NVIDIA Video Codec SDK 13.0, NVDEC Video
/// Decoder API Programming Guide 4.1.1). `open` is the NVDEC factory's opener in the engine.
fn open_decoders<D: Decoders + 'static>(
    video: &VideoSettings,
    open: impl FnOnce(u32) -> Result<D, VideoError>,
) -> Result<Arc<dyn Decoders>, String> {
    open(video.decode_ahead)
        .map(|decoders| Arc::new(decoders) as Arc<dyn Decoders>)
        .map_err(|e| format!("NVDEC: {e}"))
}

/// What the engine lends the service: the card and its models.
pub struct Resources<C: VideoCalls> {
    /// The photo engine's card resources and model calls.
    pub parts: CardParts<C>,
    /// The repository the models load from and report readiness through.
    pub repository: Arc<dyn ModelRepository>,
    /// The folder of the repository on disk, for the detectors' manifests.
    pub model_dir: PathBuf,
    /// The folder a shipped tracker profile is read from ([`SHIPPED_PROFILES`] in the image).
    pub profiles: PathBuf,
    /// The detectors' precision as `Status` names it.
    pub precision: &'static str,
    /// Where each run's stage totals go ([`crate::video::metrics::VideoMetrics::sink`] in the engine).
    pub on_run_end: crate::video::metrics::RunSink,
    /// The engine's door, which stands before this service too.
    pub door: Door,
}

/// How a service of this process takes its videos, beside what every one shares.
#[derive(Debug, Clone)]
pub struct Serving {
    /// The folders its videos lie under.
    pub media_roots: Vec<String>,
    /// How long a run waits for a client that does not read.
    pub idle: Duration,
    /// The events a run may have in flight.
    pub queue: usize,
    /// Whether the default detectors are the service's own: read at start, loaded, and what it is
    /// ready by. Without them it runs only what a request names, once that is loaded.
    pub default_models: bool,
    /// The slots of the other service of this card, which this one shares; `None` where it is the only
    /// one.
    pub slots: Option<Admission>,
}

impl Serving {
    /// The product's: its media mounts, and an analysis job that may take its time over a window.
    #[must_use]
    pub fn product(video: &VideoSettings) -> Self {
        Self {
            media_roots: video.media_roots.clone(),
            idle: IDLE,
            queue: EVENT_QUEUE,
            default_models: true,
            slots: None,
        }
    }
}

/// Makes a service of `video`'s settings, with no port: it runs what [`VideoService::run`] is handed,
/// or what [`serve_on`] takes from callers. Its models load beside it, and its status is "not ready"
/// until they do.
///
/// # Errors
///
/// The text naming what could not start: the models' manifests, the card's kernels or NVDEC.
pub fn build<C: VideoCalls>(
    video: VideoSettings,
    serving: Serving,
    res: Resources<C>,
) -> Result<VideoService, String> {
    let config = if serving.default_models {
        analyser_config(&video, &res.model_dir, &res.profiles)
    } else {
        shared_config(&video, &res.model_dir, &res.profiles, RECT_FACE_SIDE)
    };
    let config = config.map_err(|e| e.to_string())?;
    let encoder_names: Vec<String> = config
        .encoders
        .models()
        .into_iter()
        .map(str::to_owned)
        .collect();
    let visual = visual_params(&config.profile)?
        .iter()
        .any(Option::is_some)
        .then(visual_kernels)
        .transpose()?;
    let card = Card::new(res.parts, tokio::runtime::Handle::current(), visual)
        .map_err(|e| format!("the video kernels: {e}"))?;
    let identity = gpu_frame::device_identity(CARD).map_err(|e| format!("no CUDA device: {e}"))?;
    let load_error = Arc::new(Mutex::new(None));
    let detectors = Arc::new(RepositoryDetectors {
        repository: Arc::clone(&res.repository),
        root: res.model_dir.clone(),
        loaded: Mutex::new(Vec::new()),
        encoders: encoder_names.clone(),
    });
    let facts = {
        let (detectors, video, load_error, precision) = (
            Arc::clone(&detectors),
            video.clone(),
            Arc::clone(&load_error),
            res.precision,
        );
        Arc::new(move || {
            let mut now = facts(&detectors, &video, precision, &identity, &load_error);
            if !serving.default_models {
                // a request is refused by the models it names, where it is checked
                (now.ready, now.not_ready_reason) = (true, String::new());
            }
            now
        })
    };
    let deps = Deps {
        sources: Arc::new(FileSources),
        decoders: open_decoders(&video, |delay| {
            gpu_video::session::NvdecFactory::open_with_display_delay(CARD, delay)
                .map(NvdecDecoders)
        })?,
        analysers: Arc::new(EngineAnalysers::new(
            GpuPixelsFactory(Arc::new(card)),
            config,
            detectors,
        )),
    };
    let slots = match serving.slots {
        Some(shared) => Ok(shared),
        None => Admission::new(video.slots, video.fresh_slots),
    };
    let service = VideoService::new(
        ServiceConfig {
            admission: slots.map_err(|e| e.to_string())?,
            media_roots: serving.media_roots,
            idle: serving.idle,
            queue: serving.queue,
            on_run_end: res.on_run_end,
        },
        deps,
        facts,
    );
    // the models load beside the serving: `Status` answers "not ready" until they do
    let repository = res.repository;
    let defaults = [video.object_model, video.face_model];
    let defaults = defaults.into_iter().filter(|_| serving.default_models);
    let needed: Vec<String> = defaults.chain(encoder_names).collect();
    tokio::spawn(async move {
        if let Some(why) = load_models(&*repository, &needed).await {
            tracing::error!("{why}");
            *load_error.lock().unwrap_or_else(PoisonError::into_inner) = Some(why);
        }
    });
    Ok(service)
}

/// Gives `service` a port: it serves on `listener`, behind `door`, until the engine stops it
/// ([`VideoTask::finished`]) or SIGTERM or SIGINT, then drains.
///
/// # Errors
///
/// The text of a signal that cannot be watched.
pub fn serve_on(
    service: VideoService,
    listener: TcpListener,
    door: Door,
) -> Result<VideoTask, String> {
    let mut term = signal(SignalKind::terminate()).map_err(|e| e.to_string())?;
    let mut int = signal(SignalKind::interrupt()).map_err(|e| e.to_string())?;
    let (stop_tx, stop_rx) = oneshot::channel::<()>();
    let serving = service.clone();
    let handle = tokio::spawn(async move {
        let stop = async {
            tokio::select! {
                _ = term.recv() => {}
                _ = int.recv() => {}
                _ = stop_rx => {}
            }
        };
        if let Err(e) = serve(listener, &door, serving, DRAIN, stop).await {
            tracing::error!("the video service stopped: {e}");
        }
    });
    Ok(VideoTask {
        stop: stop_tx,
        handle,
        service,
    })
}

/// Starts the service on `listener` with `video`'s settings.
///
/// # Errors
///
/// As [`build`] and [`serve_on`].
pub fn start<C: VideoCalls>(
    video: VideoSettings,
    listener: TcpListener,
    res: Resources<C>,
) -> Result<VideoTask, String> {
    let (serving, door) = (Serving::product(&video), res.door.clone());
    serve_on(build(video, serving, res)?, listener, door)
}

/// What this engine process lends a service over its models.
///
/// # Errors
///
/// The text naming what is missing: the in-process models, the card's facts.
fn resources(
    settings: &Settings,
    pipeline: &Arc<GpuPipeline>,
    on_run_end: RunSink,
    door: &Door,
) -> Result<Resources<impl VideoCalls>, String> {
    let (Some(model_dir), Some(repository)) = (&settings.native.model_dir, pipeline.repository())
    else {
        return Err("the videos need the in-process models: set OP_FRAME_ENGINE_MODEL_DIR".into());
    };
    let (major, minor) = pipeline
        .gpu()
        .context()
        .compute_capability()
        .map_err(|e| format!("the card's compute capability: {e}"))?;
    let capability = (major.unsigned_abs(), minor.unsigned_abs());
    Ok(Resources {
        parts: pipeline.gpu().video_parts(),
        repository,
        model_dir: model_dir.clone(),
        profiles: PathBuf::from(SHIPPED_PROFILES),
        precision: settings
            .native
            .yolo_precision
            .resolve(capability, "the video detectors")
            .name(),
        on_run_end,
        door: door.clone(),
    })
}

/// The service that runs the clips of the task layer in this process, as `serving` says: the models and
/// the card of the product's, no port, and none of its metrics. It runs on the slots of `video`, the
/// product's service, so clips add no video to the card; every slot is a clip's where there is none.
///
/// # Errors
///
/// As [`spawn`].
pub fn for_clips(
    settings: &Settings,
    pipeline: &Arc<GpuPipeline>,
    serving: Serving,
    video: Option<&VideoTask>,
    door: &Door,
) -> Result<VideoService, String> {
    let slots = match video {
        Some(video) => video.service.slots().clips(),
        None => Admission::of_clips(settings.video.slots).map_err(|e| e.to_string())?,
    };
    let serving = Serving {
        slots: Some(slots),
        ..serving
    };
    let res = resources(settings, pipeline, Arc::new(|_| {}), door)?;
    build(settings.video.clone(), serving, res)
}

/// Starts the service of this engine process if `OP_VIDEO_ENGINE_PORT` is set.
///
/// # Errors
///
/// The text naming what could not start: a setting, the models, the card, the port.
pub async fn spawn(
    settings: &Settings,
    pipeline: &Arc<GpuPipeline>,
    metrics: &VideoMetrics,
    door: &Door,
) -> Result<Option<VideoTask>, String> {
    let video = settings.video.clone();
    let Some(port) = video.port else {
        return Ok(None);
    };
    let listener = TcpListener::bind((door.address(), port))
        .await
        .map_err(|e| format!("the video service cannot listen on port {port}: {e}"))?;
    let res = resources(settings, pipeline, metrics.sink(), door)
        .map_err(|why| format!("OP_VIDEO_ENGINE_PORT: {why}"))?;
    let slots = video.slots;
    let task = start(video, listener, res)?;
    let service = task.service.clone();
    metrics.set_running(move || service.running());
    tracing::info!("video service listening on {port} ({slots} slots)");
    Ok(Some(task))
}

#[cfg(test)]
mod tests {
    use gpu_track::config::VisualTrackerType;
    use gpu_track::profile::Profile;

    use std::collections::BTreeSet;
    use std::path::{Path, PathBuf};
    use std::sync::{Arc, Mutex};

    use gpu_video::VideoError;
    use gpu_video::demux::StreamInfo;
    use gpu_video::session::Decoder;

    use super::{
        MAX_FACES, RECT_FACE_SIDE, RepositoryDetectors, analyser_config, facts, open_decoders,
        shared_config, tracker_profile,
    };
    use crate::proto::{ModelConfig, ModelStatistics};
    use crate::repository::{IndexEntry, ModelRepository, RepositoryError};
    use crate::video::analysers::Detectors;
    use crate::video::service::Decoders;
    use crate::video::settings::{TrackerProfile, VideoSettings};
    use crate::wire::contract::TensorModel;

    /// A repository that loads what it is asked to and serves it.
    #[derive(Default)]
    struct Serving(Mutex<BTreeSet<String>>);

    #[tonic::async_trait]
    impl ModelRepository for Serving {
        async fn index(&self, _ready_only: bool) -> Result<Vec<IndexEntry>, RepositoryError> {
            Err(RepositoryError::Internal("not used".into()))
        }

        async fn load(&self, name: &str) -> Result<(), RepositoryError> {
            if !self.0.lock().expect("serving").insert(name.to_owned()) {
                return Err(RepositoryError::FailedPrecondition(format!(
                    "{name} is loaded"
                )));
            }
            Ok(())
        }

        async fn unload(&self, _name: &str) -> Result<(), RepositoryError> {
            Err(RepositoryError::Internal("not used".into()))
        }

        async fn config(
            &self,
            _name: &str,
            _version: &str,
        ) -> Result<ModelConfig, RepositoryError> {
            Err(RepositoryError::Internal("not used".into()))
        }

        async fn statistics(&self, _name: &str) -> Result<Vec<ModelStatistics>, RepositoryError> {
            Err(RepositoryError::Internal("not used".into()))
        }

        async fn tensor_model(
            &self,
            _name: &str,
        ) -> Result<Option<Arc<TensorModel>>, RepositoryError> {
            Err(RepositoryError::Internal("not used".into()))
        }

        fn is_ready(&self, name: &str) -> bool {
            self.0.lock().expect("serving").contains(name)
        }
    }

    fn detectors() -> (Arc<Serving>, RepositoryDetectors) {
        let repository = Arc::new(Serving::default());
        let detectors = RepositoryDetectors {
            repository: Arc::clone(&repository) as Arc<dyn ModelRepository>,
            root: PathBuf::new(),
            loaded: Mutex::new(Vec::new()),
            encoders: vec!["pe_crop_encoder".to_owned()],
        };
        (repository, detectors)
    }

    #[tokio::test]
    async fn status_lists_the_models_load_model_loaded_beside_the_two_defaults() {
        let (repository, detectors) = detectors();
        let s = settings(&[]);
        let ready = |detectors: &RepositoryDetectors| {
            facts(
                detectors,
                &s,
                "fp16",
                &("card".into(), "uuid".into()),
                &Mutex::new(None),
            )
            .ready
        };
        assert!(!ready(&detectors), "no default model serves yet");
        for name in [&s.object_model, &s.face_model] {
            repository.0.lock().expect("serving").insert(name.clone());
        }
        let status = |detectors: &RepositoryDetectors| {
            facts(
                detectors,
                &s,
                "fp16",
                &("card".into(), "uuid".into()),
                &Mutex::new(None),
            )
        };
        let waiting = status(&detectors);
        assert!(
            !waiting.ready && waiting.not_ready_reason == "model pe_crop_encoder is not loaded",
            "the profile's encoder is not loaded: {}",
            waiting.not_ready_reason
        );
        repository
            .0
            .lock()
            .expect("serving")
            .insert("pe_crop_encoder".to_owned());
        assert!(
            ready(&detectors),
            "the service is ready on the two defaults and the profile's encoder"
        );
        let listed = |detectors: &RepositoryDetectors| {
            facts(
                detectors,
                &s,
                "fp16",
                &("card".into(), "uuid".into()),
                &Mutex::new(None),
            )
            .models
            .into_iter()
            .map(|m| m.name)
            .collect::<Vec<_>>()
        };
        assert_eq!(
            listed(&detectors),
            [
                s.object_model.clone(),
                s.face_model.clone(),
                "pe_crop_encoder".to_owned()
            ]
        );
        assert_eq!(detectors.load("second_detector").await, Ok(true));
        assert_eq!(
            detectors.load("second_detector").await,
            Ok(false),
            "already serving"
        );
        assert_eq!(
            detectors.load(&s.object_model).await,
            Ok(false),
            "the default is not listed twice"
        );
        assert_eq!(
            listed(&detectors),
            [
                s.object_model.clone(),
                s.face_model.clone(),
                "pe_crop_encoder".to_owned(),
                "second_detector".to_owned()
            ]
        );
        assert!(detectors.is_ready("second_detector"));
        repository
            .0
            .lock()
            .expect("serving")
            .remove("second_detector");
        assert!(
            ready(&detectors),
            "a loaded detector that goes away does not unready it"
        );
    }

    #[test]
    fn a_clip_needs_neither_of_the_products_detectors() {
        let empty = tempfile::tempdir().expect("a repository of no models");
        let shipped = Path::new(crate::video::test_support::SHIPPED_PROFILES);
        let video = settings(&[]);
        assert!(analyser_config(&video, empty.path(), shipped).is_err());
        let config = shared_config(&video, empty.path(), shipped, RECT_FACE_SIDE);
        let config = config.expect("the tracker alone");
        assert!(config.objects.is_none() && config.labels.is_empty());
    }

    fn settings(vars: &[(&str, &str)]) -> VideoSettings {
        VideoSettings::read(&|name| {
            vars.iter()
                .find(|(k, _)| *k == name)
                .map(|(_, v)| (*v).to_owned())
        })
        .expect("settings")
    }

    /// A decoder factory that makes nothing: only the delay the opener was given matters.
    struct NoDecoders;

    impl Decoders for NoDecoders {
        fn create(&self, _info: &StreamInfo) -> Result<Box<dyn Decoder>, VideoError> {
            Err(VideoError::Sink("a stub makes no decoder".into()))
        }
    }

    #[test]
    fn the_decode_ahead_setting_is_the_display_delay_the_decoders_are_opened_with() {
        for (vars, want) in [
            (&[][..], 0),
            (&[("OP_VIDEO_DECODE_AHEAD", "2")][..], 2),
            (&[("OP_VIDEO_DECODE_AHEAD", "4")][..], 4),
        ] {
            let seen = std::cell::Cell::new(u32::MAX);
            open_decoders(&settings(vars), |delay| {
                seen.set(delay);
                Ok(NoDecoders)
            })
            .expect("opened");
            assert_eq!(seen.get(), want, "{vars:?}");
        }
        let refused = open_decoders(&settings(&[]), |_| {
            Err::<NoDecoders, _>(VideoError::Sink("no libnvcuvid".into()))
        });
        assert!(
            refused.is_err_and(|e| e.starts_with("NVDEC: ") && e.contains("no libnvcuvid")),
            "an opener's refusal names NVDEC"
        );
    }

    fn shipped() -> &'static Path {
        Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/configs/tracker"))
    }

    fn profile(name: &str) -> Profile {
        tracker_profile(&TrackerProfile::Shipped(name.to_owned()), shipped()).expect(name)
    }

    /// The tracker file the C++ engine ran with, as the service ran it before profiles: the
    /// file's keys with the rules the gate adopted.
    fn the_cpp_engines_tracker() -> gpu_track::config::TrackerConfig {
        let mut tracker = gpu_track::config::TrackerConfig::parse(include_str!(
            "../../../../video_engine/configs/tracker_nvdcf_perf.yml"
        ))
        .expect("the file");
        tracker.targets.age_skipped_frames = true;
        tracker.targets.recovery.by_overlap = true;
        tracker.targets.recovery.where_last_seen = true;
        tracker
    }

    #[test]
    fn the_default_profile_is_todays_tracker_in_one_group_for_every_class() {
        let profile = profile("default");
        let [group] = profile.groups() else {
            panic!("one group");
        };
        assert_eq!(group.name, "default");
        assert!(group.classes.is_empty() && group.reid.is_none());
        assert_eq!(group.tracker, the_cpp_engines_tracker());
        assert_eq!(group.tracker.visual.tracker, VisualTrackerType::Dcf);
        assert_eq!(group.tracker.visual.feature_img_size_level, 2);
    }

    #[test]
    fn the_sort_profile_is_the_same_keys_with_no_visual_tracker() {
        let mut want = the_cpp_engines_tracker();
        want.visual.tracker = VisualTrackerType::None;
        assert_eq!(profile("sort").default_group().tracker, want);
    }

    #[test]
    fn the_previous_profile_leaves_the_files_keys_alone() {
        let mut want = the_cpp_engines_tracker();
        want.targets.age_skipped_frames = false;
        want.targets.recovery.by_overlap = false;
        want.targets.recovery.where_last_seen = false;
        assert_eq!(profile("previous").default_group().tracker, want);
    }

    #[test]
    fn a_profile_that_is_not_there_or_not_valid_is_refused_naming_the_setting() {
        let missing = tracker_profile(&TrackerProfile::Shipped("nope".into()), shipped())
            .expect_err("no such profile");
        assert!(
            missing.starts_with("OP_VIDEO_TRACKER_PROFILE: "),
            "{missing}"
        );
        let dir = tempfile::tempdir().expect("a folder");
        let file = dir.path().join("p.toml");
        std::fs::write(
            dir.path().join("t.yml"),
            "%YAML:1.0\nBaseConfig:\n  checkClassMatch: 1\n",
        )
        .expect("a tracker file");
        std::fs::write(
            &file,
            "[[group]]\nname = \"person\"\nmode = \"cascade\"\ntracker = \"t.yml\"\n",
        )
        .expect("a profile");
        let refused =
            tracker_profile(&TrackerProfile::File(file), shipped()).expect_err("no default group");
        assert!(
            refused.contains("OP_VIDEO_TRACKER_PROFILE") && refused.contains("default"),
            "{refused}"
        );
    }

    /// The face cap is the C++ engine's `topk` (`faces_primary.txt`), read from the file the engine ran with.
    #[test]
    fn the_face_cap_is_the_cpp_engines_topk() {
        let config = include_str!("../../../../video_engine/configs/faces_primary.txt");
        let topk: u32 = config
            .lines()
            .find_map(|l| l.strip_prefix("topk="))
            .and_then(|v| v.trim().parse().ok())
            .expect("faces_primary.txt sets topk");
        assert_eq!(MAX_FACES, topk);
    }
}
