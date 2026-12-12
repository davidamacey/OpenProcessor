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

use gpu_nn::kernels::{Options, open_runtime};
use gpu_track::config::{TrackerConfig, VisualTrackerType};
use gpu_track::dcf::DcfParams;
use gpu_track::dcf::device::DcfKernels;
use gpu_video::VideoError;
use tokio::net::TcpListener;
use tokio::signal::unix::{SignalKind, signal};
use tokio::sync::oneshot;
use tokio::task::JoinHandle;

use super::analyser::{AnalyserConfig, FaceModel, ObjectModel};
use super::analysers::{Detectors, EngineAnalysers, OBJECT_FILL};
use super::card::{Card, CardParts, GpuPixelsFactory};
use super::device::{FileSources, NvdecDecoders};
use super::metrics::VideoMetrics;
use super::models::{self, DetectorFacts, ModelFactsError};
use super::proto::ModelStatus;
use super::service::{Decoders, Deps, Facts, ServiceConfig, VideoService, serve};
use super::settings::{
    DRAIN, EVENT_QUEUE, FACE_THRESHOLD, FaceInput, IDLE, OBJECT_THRESHOLD, TrackerKind,
    TrackingRules, VideoSettings,
};
use super::stage::VideoCalls;
use crate::engine::GpuPipeline;
use crate::pipeline::Pipeline;
use crate::repository::ModelRepository;
use crate::settings::Settings;
use crate::wire::plan::FaceSpec;

/// The tracker's settings: the file the C++ engine ran with, read in place (one copy).
const TRACKER_CONFIG: &str =
    include_str!("../../../../video_engine/configs/tracker_nvdcf_perf.yml");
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
/// # Errors
///
/// A detector has no readable manifest, or the tracker's settings do not parse.
pub fn analyser_config(s: &VideoSettings, root: &Path) -> Result<AnalyserConfig, ModelFactsError> {
    let objects = models::object_detector(root, &s.object_model)?;
    let faces = models::face_detector(root, &s.face_model)?;
    if s.inputs.faces == FaceInput::Rect && faces.input_size != RECT_FACE_SIDE {
        return Err(ModelFactsError::Invalid(format!(
            "OP_VIDEO_FACE_INPUT=640x384 is the rectangle of a 640 model, and {} is converted at {}",
            s.face_model, faces.input_size
        )));
    }
    let (tracker, dcf) = tracker_config(s)
        .map_err(|e| ModelFactsError::Invalid(format!("the tracker settings: {e}")))?;
    Ok(AnalyserConfig {
        objects: Some(ObjectModel {
            name: s.object_model.clone(),
            input_size: objects.input_size,
            fill: OBJECT_FILL,
            threshold: OBJECT_THRESHOLD,
        }),
        faces: FaceModel {
            spec: FaceSpec {
                detector: s.face_model.clone(),
                input_size: faces.input_size,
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
        labels: objects.labels,
        interval: s.object_interval,
        faces_interval: s.object_interval,
        tracker,
        dcf,
        inputs: s.inputs,
    })
}

/// The tracker the settings choose: the tracker file's keys, with no visual tracker for
/// `OP_VIDEO_TRACKER=sort` and `OP_VIDEO_TRACKER_FEATURE_LEVEL` over the file's
/// `featureImgSizeLevel`; with the correlation filter's tables when the visual tracker is on.
///
/// Over the file's keys, the rules the video gate adopted (plan 05 section 3.5, lane
/// v8-video-interval): a frame the detector skipped counts toward a target's age (FR5), and the
/// recovery stage runs by overlap and where last seen, within its age bound (`gpu_track::sort`).
/// On the 91 judged clips they bring coverage, purity and tracks per appearance to at least the
/// other arm's, at no detector cost. `OP_VIDEO_FACE_TRACKING=previous` keeps the file's keys alone
/// (arm B0).
///
/// # Errors
///
/// The tracker file or the tables do not build.
pub fn tracker_config(s: &VideoSettings) -> Result<(TrackerConfig, Option<DcfParams>), String> {
    let mut tracker = TrackerConfig::parse(TRACKER_CONFIG).map_err(|e| e.to_string())?;
    let targets = &mut tracker.targets;
    if s.tracking_rules == TrackingRules::Adopted {
        targets.age_skipped_frames = true;
        targets.recovery.by_overlap = true;
        targets.recovery.where_last_seen = true;
    }
    match s.tracker {
        TrackerKind::Sort => tracker.visual.tracker = VisualTrackerType::None,
        TrackerKind::Nvdcf => {
            if let Some(level) = s.feature_level {
                tracker.visual.feature_img_size_level = level;
            }
        }
    }
    let dcf = (tracker.visual.tracker == VisualTrackerType::Dcf)
        .then(|| DcfParams::from_config(&tracker))
        .transpose()
        .map_err(|e| e.to_string())?;
    Ok((tracker, dcf))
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
    let names = [&s.object_model, &s.face_model];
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

/// Loads the two models the service needs; a refusal is kept for `Status`.
async fn load_models(repository: &dyn ModelRepository, s: &VideoSettings) -> Option<String> {
    for name in [&s.object_model, &s.face_model] {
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
    /// The detectors' precision as `Status` names it.
    pub precision: &'static str,
    /// Where each run's stage totals go ([`crate::video::metrics::VideoMetrics::sink`] in the engine).
    pub on_run_end: crate::video::metrics::RunSink,
}

/// Starts the service on `listener` with `video`'s settings: it serves until the engine stops it
/// ([`VideoTask::finished`]) or SIGTERM or SIGINT, then drains.
///
/// # Errors
///
/// The text naming what could not start: the models' manifests, the card's kernels or NVDEC.
pub fn start<C: VideoCalls>(
    video: VideoSettings,
    listener: TcpListener,
    res: Resources<C>,
) -> Result<VideoTask, String> {
    let config = analyser_config(&video, &res.model_dir).map_err(|e| e.to_string())?;
    let visual = config.dcf.is_some().then(visual_kernels).transpose()?;
    let card = Card::new(res.parts, tokio::runtime::Handle::current(), visual)
        .map_err(|e| format!("the video kernels: {e}"))?;
    let identity = gpu_frame::device_identity(CARD).map_err(|e| format!("no CUDA device: {e}"))?;
    let load_error = Arc::new(Mutex::new(None));
    let detectors = Arc::new(RepositoryDetectors {
        repository: Arc::clone(&res.repository),
        root: res.model_dir.clone(),
        loaded: Mutex::new(Vec::new()),
    });
    let facts = {
        let (detectors, video, load_error, precision) = (
            Arc::clone(&detectors),
            video.clone(),
            Arc::clone(&load_error),
            res.precision,
        );
        Arc::new(move || facts(&detectors, &video, precision, &identity, &load_error))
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
    let service = VideoService::new(
        ServiceConfig {
            slots: video.slots,
            fresh_slots: video.fresh_slots,
            media_roots: video.media_roots.clone(),
            idle: IDLE,
            queue: EVENT_QUEUE,
            on_run_end: res.on_run_end,
        },
        deps,
        facts,
    )
    .map_err(|e| e.to_string())?;
    let mut term = signal(SignalKind::terminate()).map_err(|e| e.to_string())?;
    let mut int = signal(SignalKind::interrupt()).map_err(|e| e.to_string())?;
    // the models load beside the serving: `Status` answers "not ready" until they do
    let repository = res.repository;
    tokio::spawn(async move {
        if let Some(why) = load_models(&*repository, &video).await {
            tracing::error!("{why}");
            *load_error.lock().unwrap_or_else(PoisonError::into_inner) = Some(why);
        }
    });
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
        if let Err(e) = serve(listener, serving, DRAIN, stop).await {
            tracing::error!("the video service stopped: {e}");
        }
    });
    Ok(VideoTask {
        stop: stop_tx,
        handle,
        service,
    })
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
) -> Result<Option<VideoTask>, String> {
    let video = settings.video.clone();
    let Some(port) = video.port else {
        return Ok(None);
    };
    let (Some(model_dir), Some(repository)) = (&settings.native.model_dir, pipeline.repository())
    else {
        return Err(
            "OP_VIDEO_ENGINE_PORT needs the in-process models: set OP_FRAME_ENGINE_MODEL_DIR"
                .into(),
        );
    };
    let listener = TcpListener::bind(("0.0.0.0", port))
        .await
        .map_err(|e| format!("the video service cannot listen on port {port}: {e}"))?;
    let (major, minor) = pipeline
        .gpu()
        .context()
        .compute_capability()
        .map_err(|e| format!("the card's compute capability: {e}"))?;
    let capability = (major.unsigned_abs(), minor.unsigned_abs());
    let res = Resources {
        parts: pipeline.gpu().video_parts(),
        repository,
        model_dir: model_dir.clone(),
        precision: settings
            .native
            .yolo_precision
            .resolve(capability, "the video detectors")
            .name(),
        on_run_end: metrics.sink(),
    };
    let slots = video.slots;
    let task = start(video, listener, res)?;
    let service = task.service.clone();
    metrics.set_running(move || service.running());
    tracing::info!("video service listening on {port} ({slots} slots)");
    Ok(Some(task))
}

#[cfg(test)]
mod tests {
    use gpu_track::config::{RECOVERY_MAX_AGE, VisualTrackerType};

    use std::collections::BTreeSet;
    use std::path::PathBuf;
    use std::sync::{Arc, Mutex};

    use gpu_video::VideoError;
    use gpu_video::demux::StreamInfo;
    use gpu_video::session::Decoder;

    use super::{MAX_FACES, RepositoryDetectors, facts, open_decoders, tracker_config};
    use crate::proto::{ModelConfig, ModelStatistics};
    use crate::repository::{IndexEntry, ModelRepository, RepositoryError};
    use crate::video::analysers::Detectors;
    use crate::video::service::Decoders;
    use crate::video::settings::VideoSettings;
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
        assert!(
            ready(&detectors),
            "the service is ready on the two defaults alone"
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
            [s.object_model.clone(), s.face_model.clone()]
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

    #[test]
    fn the_default_tracker_is_the_files_visual_tracker() {
        let (tracker, dcf) = tracker_config(&settings(&[])).expect("tracker");
        assert_eq!(tracker.visual.tracker, VisualTrackerType::Dcf);
        assert_eq!(tracker.visual.feature_img_size_level, 2);
        assert!(dcf.is_some());
    }

    #[test]
    fn the_service_adds_the_rules_the_gate_adopted_to_the_files_keys() {
        // Plan 05 section 3.5: skipped frames count toward the age (FR5) and the recovery stage
        // runs by overlap and where last seen, within its age bound; both trackers.
        for vars in [&[][..], &[("OP_VIDEO_TRACKER", "sort")][..]] {
            let (tracker, _) = tracker_config(&settings(vars)).expect("tracker");
            let t = &tracker.targets;
            assert!(t.age_skipped_frames);
            assert!(t.recovery.by_overlap && t.recovery.where_last_seen);
            assert_eq!(t.recovery.max_age, RECOVERY_MAX_AGE);
        }
    }

    #[test]
    fn the_previous_rules_leave_the_files_keys_alone_and_differ_only_in_the_adopted_ones() {
        // Plan 05 section 3.5, arm B0 against Y3: the three keys the gate turned on.
        let (adopted, _) = tracker_config(&settings(&[])).expect("adopted");
        let (previous, _) =
            tracker_config(&settings(&[("OP_VIDEO_FACE_TRACKING", "previous")])).expect("previous");
        assert!(!previous.targets.age_skipped_frames);
        assert!(
            !previous.targets.recovery.by_overlap && !previous.targets.recovery.where_last_seen
        );
        let mut restored = adopted.clone();
        restored.targets.age_skipped_frames = false;
        restored.targets.recovery.by_overlap = false;
        restored.targets.recovery.where_last_seen = false;
        assert_eq!(restored, previous);
        assert_ne!(adopted, previous);
    }

    #[test]
    fn sort_turns_the_visual_tracker_off_and_keeps_the_other_keys() {
        let (tracker, dcf) =
            tracker_config(&settings(&[("OP_VIDEO_TRACKER", "sort")])).expect("sort");
        let (file, _) = tracker_config(&settings(&[])).expect("file");
        assert_eq!(tracker.visual.tracker, VisualTrackerType::None);
        assert!(dcf.is_none());
        assert_eq!(tracker.targets, file.targets);
        assert_eq!(tracker.association, file.association);
    }

    #[test]
    fn the_feature_level_replaces_the_files_and_sizes_the_filter() {
        let (small, small_dcf) =
            tracker_config(&settings(&[("OP_VIDEO_TRACKER_FEATURE_LEVEL", "1")])).expect("1");
        let (large, large_dcf) =
            tracker_config(&settings(&[("OP_VIDEO_TRACKER_FEATURE_LEVEL", "5")])).expect("5");
        assert_eq!(small.visual.feature_img_size_level, 1);
        assert_eq!(large.visual.feature_img_size_level, 5);
        assert!(small_dcf.expect("dcf").n < large_dcf.expect("dcf").n);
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
