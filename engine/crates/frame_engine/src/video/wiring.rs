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

use gpu_frame::ModelCalls;
use gpu_nn::kernels::{NnRuntime, Options};
use gpu_track::config::{TrackerConfig, VisualTrackerType};
use gpu_track::dcf::DcfParams;
use gpu_track::dcf::device::DcfKernels;
use tokio::net::TcpListener;
use tokio::signal::unix::{SignalKind, signal};
use tokio::sync::oneshot;
use tokio::task::JoinHandle;

use super::analyser::{AnalyserConfig, FaceModel, ObjectModel};
use super::analysers::EngineAnalysers;
use super::card::{Card, CardParts, GpuPixelsFactory};
use super::device::{FileSources, NvdecDecoders};
use super::models::{self, ModelFactsError};
use super::proto::ModelStatus;
use super::service::{Deps, Facts, ServiceConfig, VideoService, serve};
use super::settings::{
    DETECTOR_INTERVAL, DRAIN, EVENT_QUEUE, FACE_THRESHOLD, IDLE, OBJECT_THRESHOLD, VideoSettings,
};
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
/// The card's identity as `Status` reports it.
const CARD: usize = 0;

/// The running service.
#[derive(Debug)]
pub struct VideoTask {
    stop: oneshot::Sender<()>,
    handle: JoinHandle<()>,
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

/// The analyser's settings from the models on disk.
///
/// # Errors
///
/// A detector has no readable manifest, or the tracker's settings do not parse.
pub fn analyser_config(s: &VideoSettings, root: &Path) -> Result<AnalyserConfig, ModelFactsError> {
    let objects = models::object_detector(root, &s.object_model)?;
    let faces = models::face_detector(root, &s.face_model)?;
    let tracker = TrackerConfig::parse(TRACKER_CONFIG)
        .map_err(|e| ModelFactsError::Invalid(format!("the tracker settings: {e}")))?;
    let dcf = (tracker.visual.tracker == VisualTrackerType::Dcf)
        .then(|| DcfParams::from_config(&tracker))
        .transpose()
        .map_err(|e| ModelFactsError::Invalid(format!("the tracker settings: {e}")))?;
    Ok(AnalyserConfig {
        objects: ObjectModel {
            name: s.object_model.clone(),
            input_size: objects.input_size,
            fill: 114,
            threshold: OBJECT_THRESHOLD,
        },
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
        interval: DETECTOR_INTERVAL,
        faces_interval: DETECTOR_INTERVAL,
        tracker,
        dcf,
    })
}

/// The correlation filter's kernels on card 0, on a kernel runtime of their own (the models' runtime
/// is the in-process runtime's; both are the card's primary context).
fn visual_kernels() -> Result<Arc<DcfKernels>, String> {
    let runtime = NnRuntime::open(CARD, Options::default())
        .map_err(|e| format!("the kernel runtime of the visual tracker: {e}"))?;
    DcfKernels::load(Arc::new(runtime))
        .map(Arc::new)
        .map_err(|e| e.to_string())
}

/// What `Status` reports, read each time from the repository: ready while both models serve.
fn facts(
    repository: &dyn ModelRepository,
    s: &VideoSettings,
    precision: &str,
    card: &(String, String),
    load_error: &Mutex<Option<String>>,
) -> Facts {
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
            .map(|(n, built)| ModelStatus {
                name: (*n).clone(),
                precision: precision.to_owned(),
                engine_built: *built,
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

/// What the engine lends the service besides the card: the models and who calls them.
pub struct Resources<M: ModelCalls> {
    /// The photo engine's card resources.
    pub parts: CardParts,
    /// The model calls (the photo engine's own, so the resident models are shared).
    pub calls: Arc<M>,
    /// The repository the models load from and report readiness through.
    pub repository: Arc<dyn ModelRepository>,
    /// The folder of the repository on disk, for the detectors' manifests.
    pub model_dir: PathBuf,
    /// The detectors' precision as `Status` names it.
    pub precision: &'static str,
}

/// Starts the service on `listener` with `video`'s settings: it serves until the engine stops it
/// ([`VideoTask::finished`]) or SIGTERM or SIGINT, then drains.
///
/// # Errors
///
/// The text naming what could not start: the models' manifests, the card's kernels or NVDEC.
pub fn start<M: ModelCalls + 'static>(
    video: VideoSettings,
    listener: TcpListener,
    res: Resources<M>,
) -> Result<VideoTask, String> {
    let config = analyser_config(&video, &res.model_dir).map_err(|e| e.to_string())?;
    let visual = config.dcf.is_some().then(visual_kernels).transpose()?;
    let card = Card::new(
        res.parts,
        res.calls,
        tokio::runtime::Handle::current(),
        visual,
    )
    .map_err(|e| format!("the video kernels: {e}"))?;
    let identity = gpu_frame::device_identity(CARD).map_err(|e| format!("no CUDA device: {e}"))?;
    let load_error = Arc::new(Mutex::new(None));
    let facts = {
        let (repository, video, load_error, precision) = (
            Arc::clone(&res.repository),
            video.clone(),
            Arc::clone(&load_error),
            res.precision,
        );
        Arc::new(move || facts(&*repository, &video, precision, &identity, &load_error))
    };
    let deps = Deps {
        sources: Arc::new(FileSources),
        decoders: Arc::new(NvdecDecoders(
            gpu_video::session::NvdecFactory::open(CARD).map_err(|e| format!("NVDEC: {e}"))?,
        )),
        analysers: Arc::new(EngineAnalysers::new(
            GpuPixelsFactory(Arc::new(card)),
            config,
        )),
    };
    let service = VideoService::new(
        ServiceConfig {
            slots: video.slots,
            fresh_slots: video.fresh_slots,
            media_roots: video.media_roots.clone(),
            idle: IDLE,
            queue: EVENT_QUEUE,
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
    let handle = tokio::spawn(async move {
        let stop = async {
            tokio::select! {
                _ = term.recv() => {}
                _ = int.recv() => {}
                _ = stop_rx => {}
            }
        };
        if let Err(e) = serve(listener, service, DRAIN, stop).await {
            tracing::error!("the video service stopped: {e}");
        }
    });
    Ok(VideoTask {
        stop: stop_tx,
        handle,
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
) -> Result<Option<VideoTask>, String> {
    let video = VideoSettings::read(&|name| std::env::var(name).ok()).map_err(|e| e.to_string())?;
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
    let gpu = Arc::clone(pipeline.gpu());
    let res = Resources {
        parts: gpu.video_parts(),
        calls: gpu,
        repository,
        model_dir: model_dir.clone(),
        precision: if settings.native.yolo_fp16 {
            "fp16"
        } else {
            "fp32"
        },
    };
    let slots = video.slots;
    let task = start(video, listener, res)?;
    tracing::info!("video service listening on {port} ({slots} slots)");
    Ok(Some(task))
}

#[cfg(test)]
mod tests {
    use super::MAX_FACES;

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
