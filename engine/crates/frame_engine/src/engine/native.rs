//! The in-process runtime of the engine, built once at start (card P2.4, plan 6.3): the card's one
//! ledger, the weight store, the model registry, the `InProcess` filling of
//! [`gpu_frame::ModelCalls`] and the repository the front serves.
//!
//! Generic over the card, so the order of the start and its refusals are tested on a fake one;
//! `GpuPipeline::start` passes the real card ([`gpu_runtime::CudaDevice`]) and the card's sessions
//! ([`crate::models::device::CudaSessions`]).
//!
//! The start leases the frame pool from the ledger first ([`crate::models::ledger`]): a pool that
//! does not fit the card refuses the start with the governor's arithmetic, and every model loaded
//! afterwards is refused the same way when it does not fit beside the pool. The engine loads no
//! model unasked: on demand and idle unload are the API's policy and arrive as repository calls,
//! and the models of `OP_FRAME_ENGINE_PRELOAD` load before the front serves, each refused one
//! refusing the start.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use gpu_runtime::fake::{FakeDevice, FakeProbe};
use gpu_runtime::{
    DeviceBackend, EvictingGovernor, GpuError, MemoryProbe, ModelRegistry, NoSink, PinnedPool,
    RuntimeSettings, VramBudget, VramError, VramProbe, WeightStore,
};
use gpu_sched::SystemClock;
use ppocr_rs::buckets::Shape;

use crate::models::families::{Family, NativeFamilies, Sessions};
use crate::models::floors::DetectorFloors;
use crate::models::ledger::{FramePool, lease_frame_pool};
use crate::models::stub::StubFamilies;
use crate::models::{InProcess, ModelEvents, ModelMetrics, Queueing, Residents};
use crate::repository::{NativeRepository, PreloadError};

/// Bytes of each pinned staging block the weight upload goes through.
const STAGING_BLOCK_BYTES: usize = 4 << 20;
/// Staging blocks: weights are uploaded one tensor at a time, so a few keep the copy engine busy.
const STAGING_BLOCKS: usize = 4;
/// How long a weight upload waits for a staging block.
const STAGING_WAIT: Duration = Duration::from_secs(30);
/// How long an unload waits for the calls that hold the model before it reports it.
const UNLOAD_GRACE: Duration = Duration::from_secs(30);

/// The memory of the fake card a stub engine's repository loads onto.
const STUB_CARD_BYTES: u64 = 1 << 30;

/// What the start needs from the settings.
#[derive(Debug, Clone)]
pub struct NativeConfig {
    /// The frame pool's cap in bytes, leased from the ledger.
    pub pool_bytes: u64,
    /// Card memory left out of the ledger (the CUDA context, the libraries' workspaces).
    pub reserve_bytes: u64,
    /// The model repository: `<name>/config.pbtxt` and `<name>/<version>/model.json`.
    pub model_dir: PathBuf,
    /// How long one model call may take.
    pub call_timeout: Duration,
    /// The OCR shape buckets the detector and recogniser are lowered at.
    pub ocr_shapes: Vec<Shape>,
    /// The models loaded before the engine serves, in order.
    pub preload: Vec<String>,
}

/// What reads the card's memory: the ledger's view of other processes, and the frame pool's own
/// figure.
pub struct Probes {
    /// Free and total device memory, for the ledger's budget.
    pub vram: Arc<dyn VramProbe>,
    /// What the frame pool holds, checked against its declaration.
    pub pool: Arc<dyn MemoryProbe>,
}

/// Why the start was refused.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum StartError {
    /// The card's memory could not be read, or the budget leaves nothing.
    #[error("the card's ledger: {0}")]
    Ledger(String),
    /// The frame pool does not fit the card's ledger.
    #[error("the frame pool of {bytes} bytes does not fit the card's ledger: {source}")]
    FramePool {
        /// The pool asked for.
        bytes: u64,
        /// The governor's arithmetic.
        source: VramError,
    },
    /// Pinned staging could not be allocated.
    #[error("pinned staging: {0}")]
    Staging(GpuError),
    /// A model of the start list was refused.
    #[error(transparent)]
    Preload(PreloadError),
    /// The model repository cannot be read.
    #[error("model repository {path}: {why}")]
    Repository {
        /// The directory.
        path: PathBuf,
        /// What failed.
        why: String,
    },
}

/// The in-process runtime of one card.
pub struct Native<D: DeviceBackend> {
    /// The `InProcess` filling of [`gpu_frame::ModelCalls`].
    pub process: Arc<InProcess<D>>,
    /// The repository calls of the front.
    pub repository: NativeRepository<D>,
    /// The frame pool's cap and its lease on the ledger.
    pub frame_pool: FramePool,
    /// The models of the repository at the start whose architecture a family serves: the models
    /// the health tick samples the gauges of (besides every model loaded since).
    pub names: Vec<String>,
}

impl<D> Native<D>
where
    D: DeviceBackend,
    D::Buffer: Sync,
{
    /// Build the ledger, lease the frame pool, build the store, the registry and the
    /// repository.
    ///
    /// # Errors
    ///
    /// [`StartError`]: the pool does not fit, the card cannot be read, or the repository is not a
    /// directory.
    pub fn start(
        dev: Arc<D>,
        probes: Probes,
        cfg: &NativeConfig,
        sessions: Arc<dyn Sessions<D>>,
        metrics: &ModelMetrics,
    ) -> Result<Self, StartError> {
        let governor = ledger_of(&*dev, probes.vram, cfg.reserve_bytes, metrics)?;
        let frame_pool = lease_frame_pool(&governor, cfg.pool_bytes, probes.pool).map_err(|e| {
            StartError::FramePool {
                bytes: cfg.pool_bytes,
                source: e,
            }
        })?;
        let (registry, weights) = registry_over(&dev, &governor)?;
        let names = native_models(&cfg.model_dir)?;
        let floors = Arc::new(DetectorFloors::default());
        let families = NativeFamilies::new(
            sessions,
            Arc::clone(&governor),
            cfg.ocr_shapes.clone(),
            metrics.clone(),
        )
        .with_floors(Arc::clone(&floors));
        let repository = NativeRepository::new(
            cfg.model_dir.clone(),
            registry.clone(),
            Arc::new(families),
            metrics.clone(),
            UNLOAD_GRACE,
        );
        repository
            .preload(&cfg.preload)
            .map_err(StartError::Preload)?;
        let process = Arc::new(
            InProcess::new(
                registry,
                Residents { governor, weights },
                cfg.call_timeout,
                Queueing::default(),
            )
            .with_floors(floors),
        );
        Ok(Self {
            process,
            repository,
            frame_pool,
            names,
        })
    }
}

/// The card's one ledger: its whole memory less `reserve_bytes`, counting loads and unloads in
/// `metrics`.
///
/// # Errors
///
/// [`StartError::Ledger`] when the card's memory cannot be read or the budget leaves nothing.
pub(crate) fn ledger_of<D: DeviceBackend>(
    dev: &D,
    vram: Arc<dyn VramProbe>,
    reserve_bytes: u64,
    metrics: &ModelMetrics,
) -> Result<Arc<EvictingGovernor>, StartError> {
    let (_, total) = dev
        .mem_info()
        .map_err(|e| StartError::Ledger(e.to_string()))?;
    let governor = EvictingGovernor::new(
        VramBudget {
            budget_bytes: total,
            headroom_bytes: reserve_bytes,
            reserved_external_bytes: 0,
        },
        vram,
    )
    .map_err(|e| StartError::Ledger(e.to_string()))?
    .with_events(Arc::new(ModelEvents(metrics.clone())));
    Ok(Arc::new(governor))
}

/// The repository a stub engine serves: a fake card of 1 GiB, the stub family over it
/// ([`StubFamilies`]) and the same [`NativeRepository`] as the real engine, over `dir`, with
/// `preload` loaded. A model loads and unloads, lists and answers `ModelReady` and `ModelConfig`
/// from its `config.pbtxt` alone; no card, kernel or weight file is involved.
///
/// # Errors
///
/// [`StartError`]: the card's ledger, or a model of `preload` was refused.
pub fn stub_repository(
    dir: &Path,
    preload: &[String],
    metrics: &ModelMetrics,
) -> Result<NativeRepository<FakeDevice>, StartError> {
    let dev = Arc::new(FakeDevice::new(STUB_CARD_BYTES, STUB_CARD_BYTES));
    let vram = Arc::new(FakeProbe::new(STUB_CARD_BYTES, STUB_CARD_BYTES));
    let governor = ledger_of(&*dev, vram, 0, metrics)?;
    let (registry, _) = registry_over(&dev, &governor)?;
    let repository = NativeRepository::new(
        dir.to_owned(),
        registry,
        Arc::new(StubFamilies::new(governor, metrics.clone())),
        metrics.clone(),
        UNLOAD_GRACE,
    );
    repository.preload(preload).map_err(StartError::Preload)?;
    Ok(repository)
}

/// The weight store and the registry of one card over its governor: pinned staging, then the store
/// that uploads through it, then the registry that loads into both.
///
/// # Errors
///
/// [`StartError::Staging`] when the pinned blocks cannot be allocated.
pub(crate) fn registry_over<D>(
    dev: &Arc<D>,
    governor: &Arc<EvictingGovernor>,
) -> Result<(ModelRegistry<D>, Arc<WeightStore<D>>), StartError>
where
    D: DeviceBackend,
    D::Buffer: Sync,
{
    let staging = Arc::new(
        PinnedPool::new(Arc::clone(dev), STAGING_BLOCK_BYTES, STAGING_BLOCKS)
            .map_err(StartError::Staging)?,
    );
    let weights = Arc::new(WeightStore::new(
        Arc::clone(dev),
        Arc::clone(governor),
        staging,
        Arc::new(NoSink),
        STAGING_WAIT,
    ));
    let registry = ModelRegistry::new(
        Arc::clone(dev),
        Arc::clone(governor),
        Arc::clone(&weights),
        Arc::new(SystemClock),
        RuntimeSettings::default(),
    );
    Ok((registry, weights))
}

/// The models of the repository whose latest version is of an architecture a family serves, by name.
///
/// # Errors
///
/// [`StartError::Repository`] when `dir` cannot be read.
pub fn native_models(dir: &Path) -> Result<Vec<String>, StartError> {
    let refused = |why: String| StartError::Repository {
        path: dir.to_owned(),
        why,
    };
    let mut names = Vec::new();
    for entry in fs::read_dir(dir)
        .map_err(|e| refused(e.to_string()))?
        .flatten()
    {
        let path = entry.path();
        let Some(name) = entry.file_name().to_str().map(str::to_owned) else {
            continue;
        };
        if !path.join("config.pbtxt").is_file() {
            continue;
        }
        let latest = fs::read_dir(&path)
            .into_iter()
            .flatten()
            .flatten()
            .filter(|v| v.path().is_dir())
            .filter_map(|v| Some((v.file_name().to_str()?.parse::<u64>().ok()?, v.path())))
            .max_by_key(|(version, _)| *version);
        let architecture = latest
            .and_then(|(_, v)| fs::read_to_string(v.join("model.json")).ok())
            .and_then(|text| serde_json::from_str::<serde_json::Value>(&text).ok())
            .and_then(|v| v.get("architecture")?.as_str().map(str::to_owned));
        if architecture
            .as_deref()
            .and_then(Family::of_architecture)
            .is_some()
        {
            names.push(name);
        }
    }
    names.sort_unstable();
    Ok(names)
}

/// The OCR shapes the engine lowers the networks at when they load: detector canvases of the
/// common sides (multiples of 32) and the recogniser's line widths. They are the shapes ready at
/// the first call, not the shapes served: the preprocess sizes the detector input from the photo
/// as PaddleOCR does and the recogniser's batch from its widest line, and the session lowers any
/// other size of the network on its first use (`ppocr_rs::buckets::ShapeSlots`), never running a
/// call at a near one.
#[must_use]
pub fn default_ocr_shapes() -> Vec<Shape> {
    const DET_SIDES: [usize; 3] = [480, 640, 960];
    const REC_WIDTHS: [usize; 8] = [96, 160, 224, 320, 480, 640, 960, 1280];
    let det = DET_SIDES
        .iter()
        .flat_map(|&h| DET_SIDES.iter().map(move |&w| Shape::det(h, w)));
    let rec = REC_WIDTHS.iter().map(|&w| Shape::rec(w));
    det.chain(rec).filter_map(Result::ok).collect()
}

#[cfg(test)]
mod tests {
    use gpu_runtime::VramError;
    use gpu_runtime::fake::{FakeDevice, FakeMemoryProbe, FakeProbe};

    use super::*;
    use crate::models::tests::family::FakeSessions;

    const MIB: u64 = 1 << 20;

    /// A repository of `pe_crop_encoder` (the tiny PE fixture), a detector, a model of an
    /// architecture no family serves and a folder that is no model; `second_version` adds a newer
    /// version of the PE model that no family serves.
    fn repository(second_version: bool) -> tempfile::TempDir {
        let dir = tempfile::tempdir().expect("a folder");
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let config = |name: &str| {
            fs::read_to_string(root.join("../models").join(name).join("config.pbtxt"))
                .expect("a tracked config")
        };
        let model = |name: &str, version: &str, json: &str| {
            let at = dir.path().join(name).join(version);
            fs::create_dir_all(&at).expect("a version");
            fs::write(at.join("model.json"), json).expect("a manifest");
        };
        let pe = dir.path().join("pe_crop_encoder");
        fs::create_dir_all(&pe).expect("a model");
        fs::write(
            pe.join("config.pbtxt"),
            config("pe_crop_encoder").replace("3, 224, 224", "3, 32, 32"),
        )
        .expect("a config");
        let tiny = fs::read_to_string(root.join("crates/vit_rs/tests/fixtures/tiny_pe/model.json"))
            .expect("the PE fixture");
        model("pe_crop_encoder", "1", &tiny);
        if second_version {
            model("pe_crop_encoder", "2", r#"{"architecture": "vgg"}"#);
        }
        let det = dir.path().join("yolov11_small_trt_end2end");
        fs::create_dir_all(&det).expect("a model");
        fs::write(
            det.join("config.pbtxt"),
            config("yolov11_small_trt_end2end"),
        )
        .expect("a config");
        model(
            "yolov11_small_trt_end2end",
            "1",
            r#"{"architecture": "yolo11"}"#,
        );
        let other = dir.path().join("vgg_classifier");
        fs::create_dir_all(&other).expect("a model");
        fs::write(
            other.join("config.pbtxt"),
            config("yolov11_small_trt_end2end")
                .replace("yolov11_small_trt_end2end", "vgg_classifier"),
        )
        .expect("a config");
        model("vgg_classifier", "1", r#"{"architecture": "vgg"}"#);
        fs::create_dir_all(dir.path().join("not_a_model/1")).expect("a folder");
        dir
    }

    fn config(dir: &Path, pool_mib: u64) -> NativeConfig {
        NativeConfig {
            pool_bytes: pool_mib * MIB,
            reserve_bytes: 0,
            model_dir: dir.to_owned(),
            call_timeout: Duration::from_secs(10),
            ocr_shapes: default_ocr_shapes(),
            preload: Vec::new(),
        }
    }

    fn start(cfg: &NativeConfig, card_mib: u64) -> Result<Native<FakeDevice>, StartError> {
        let bytes = card_mib * MIB;
        Native::start(
            Arc::new(FakeDevice::new(bytes, bytes)),
            Probes {
                vram: Arc::new(FakeProbe::new(bytes, bytes)),
                pool: Arc::new(FakeMemoryProbe::new(0)),
            },
            cfg,
            FakeSessions::new(),
            &ModelMetrics::default(),
        )
    }

    #[tokio::test]
    async fn the_start_leases_the_frame_pool_and_serves_the_models_of_every_family() {
        let dir = repository(false);
        let native = start(&config(dir.path(), 16), 64).expect("starts");
        assert_eq!(native.frame_pool.cap.limit(), (16 * MIB) as usize);
        assert_eq!(
            native.names,
            ["pe_crop_encoder", "yolov11_small_trt_end2end"],
            "no family serves the classifier"
        );
        // the repository the front serves loads through the families and the registry
        use crate::repository::ModelRepository;
        native
            .repository
            .load("pe_crop_encoder")
            .await
            .expect("loads");
        assert!(native.repository.is_ready("pe_crop_encoder"));
        let refused = native.repository.load("vgg_classifier").await;
        assert!(
            matches!(
                refused,
                Err(crate::repository::RepositoryError::NotNative(_))
            ),
            "{refused:?}"
        );
    }

    fn preloading(dir: &Path, models: &[&str]) -> NativeConfig {
        NativeConfig {
            preload: models.iter().map(|m| (*m).to_owned()).collect(),
            ..config(dir, 16)
        }
    }

    #[tokio::test]
    async fn the_models_of_the_preload_list_are_loaded_when_the_start_returns() {
        use crate::repository::ModelRepository;
        let dir = repository(false);
        let native = start(&preloading(dir.path(), &["pe_crop_encoder"]), 64).expect("starts");
        assert!(native.repository.is_ready("pe_crop_encoder"));
        let unlisted = start(&config(dir.path(), 16), 64).expect("starts");
        assert!(
            !unlisted.repository.is_ready("pe_crop_encoder"),
            "nothing loads unasked"
        );
    }

    #[test]
    fn a_preloaded_model_that_is_unknown_or_of_no_family_refuses_the_start_with_the_reason() {
        let dir = repository(false);
        let unknown = start(&preloading(dir.path(), &["missing"]), 64)
            .err()
            .expect("refused");
        let StartError::Preload(p) = &unknown else {
            panic!("a preload refusal: {unknown}");
        };
        assert_eq!(p.model, "missing");
        assert!(
            matches!(p.reason, crate::repository::RepositoryError::NotFound(_)),
            "{unknown}"
        );
        let other = start(&preloading(dir.path(), &["vgg_classifier"]), 64)
            .err()
            .expect("refused");
        assert!(
            matches!(&other, StartError::Preload(p)
                if matches!(p.reason, crate::repository::RepositoryError::NotNative(_))),
            "{other}"
        );
        assert!(other.to_string().contains("vgg_classifier"), "{other}");
    }

    #[test]
    fn a_preloaded_model_over_the_ledger_refuses_the_start_with_the_arithmetic() {
        let dir = repository(false);
        // 64 MiB card, 48 MiB left out, a 16 MiB pool: nothing is left for the model's arena
        let cfg = NativeConfig {
            reserve_bytes: 48 * MIB,
            ..preloading(dir.path(), &["pe_crop_encoder"])
        };
        let refused = start(&cfg, 64).err().expect("refused");
        assert!(
            matches!(&refused, StartError::Preload(p)
                if matches!(p.reason, crate::repository::RepositoryError::OverBudget(_))),
            "{refused}"
        );
        assert!(
            refused.to_string().contains("preload pe_crop_encoder"),
            "{refused}"
        );
    }

    #[test]
    fn a_pool_that_does_not_fit_the_ledger_refuses_the_start_with_the_arithmetic() {
        let dir = repository(false);
        let error = start(&config(dir.path(), 80), 64).err().expect("refused");
        let StartError::FramePool { bytes, source } = &error else {
            panic!("a pool refusal: {error}");
        };
        assert_eq!(*bytes, 80 * MIB);
        assert!(
            matches!(source, VramError::OverBudget { requested, usable, .. }
                if *requested == 80 * MIB && *usable == 64 * MIB),
            "{source}"
        );
        assert!(error.to_string().contains("does not fit"), "{error}");
    }

    #[test]
    fn a_repository_that_is_not_a_directory_refuses_the_start() {
        let dir = repository(false);
        let missing = dir.path().join("nowhere");
        let error = start(&config(&missing, 16), 64).err().expect("refused");
        assert!(matches!(error, StartError::Repository { .. }), "{error}");
    }

    #[test]
    fn a_model_is_of_the_family_its_latest_version_says() {
        let dir = repository(false);
        let all = native_models(dir.path()).expect("reads");
        assert_eq!(
            all,
            ["pe_crop_encoder", "yolov11_small_trt_end2end"],
            "no family serves the classifier"
        );
        let newer = repository(true);
        assert_eq!(
            native_models(newer.path()).expect("reads"),
            ["yolov11_small_trt_end2end"],
            "version 2 of the encoder's folder is of no family"
        );
    }
}
