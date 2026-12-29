//! The GPU pipeline (`frame_engine/engine.py` and `__main__.py`'s start): one card, its decode
//! lanes, launch and finish pools, the in-process models, the input region their inputs are
//! written into, and the photo flow over them, behind the front's [`Pipeline`] seam.
//!
//! Start, in order, each step logged with its time: the card's name and PCI bus id, read without
//! a context (refused when `OP_FRAME_ENGINE_EXPECT_BUS_ID` names another card), the context, how
//! threads wait on it (`OP_FRAME_ENGINE_WAIT`), the in-process runtime (its ledger leases the
//! frame pool first; the preload list loads), the frame pool under `OP_FRAME_ENGINE_POOL_MIB`, the
//! input region, the lanes, the kernels (embedded cubins loaded) and the pools.
//!
//! Readiness: the first health check has run and the context is not lost; one atomic read. A
//! lost context is a sticky CUDA code from any call (`gpu_frame`'s table): every photo is refused,
//! readiness turns false and the health tick ends the process for its restart policy.

mod gpu;
mod gpu_native;
mod idle_trim;
pub mod native;
pub mod sidecar_lease;
mod slots;

use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use gpu_frame::OutputTensor;
use gpu_frame::{Context, FramePool, InputArena};
use gpu_runtime::{CudaDevice, GpuError};
use tokio::sync::Notify;

pub use self::gpu::{Gpu, GpuConfig};
use self::idle_trim::{IdleTrim, POOL_IDLE_TRIM};
use self::native::Native;
use self::sidecar_lease::{SEGMENTER, SideCar};
pub use self::slots::Frame;
use crate::branches::ocr::ctc::{CtcDecoder, DICTIONARY_PATH};
use crate::colour::ColourStep;
use crate::lane_budget;
use crate::metrics::{ByCode, ByKind, Metrics};
use crate::models::ledger::FRAME_POOL;
use crate::photo::budget::{GpuBudget, HostDecodeBudget};
use crate::photo::derived_files::{DerivedRequest, DerivedStore};
use crate::photo::read::KeyedRoots;
use crate::photo::{PhotoFlow, PhotoSettings};
use crate::pipeline::{CardFacts, Photo, PhotoAnswer, Pipeline, PipelineError, TensorCall};
use crate::repository::ModelRepository;
use crate::settings::{Settings, parse_bus_id};
use crate::wire::request::RequestError;
use op_local_file::FileRef;
use op_storage::local::prepare_landing;

const MIB: u64 = 1 << 20;
/// Launch threads per card before N0's measurement by thread role sets them (plan 17 section
/// 2.1): the physical cores over 6, at least 2.
pub fn launch_threads(physical_cores: usize) -> usize {
    (physical_cores / 6).max(2)
}

/// Decode lanes to start: `OP_FRAME_ENGINE_LANES` when set, else the cores lowered to what fits in
/// the card's free memory (the pool cap set aside; the input region is already taken). The lane buffers
/// sit outside the pool cap, so the count has to come from the card (plan 17 section 2.3).
fn lane_count(s: &Settings, ctx: &Context) -> usize {
    if s.lanes_set {
        return s.lanes as usize;
    }
    let free = match ctx.memory_info() {
        Ok((free, _total)) => free as u64,
        Err(e) => {
            let lanes = lane_budget::default_lanes_unfitted(s.lanes);
            tracing::warn!(
                "free card memory unreadable ({e}): decode lanes follow the cores, at most {}: {lanes}",
                lane_budget::MEASURED_KNEE_LANES
            );
            return lanes as usize;
        }
    };
    let pool = u64::from(s.pool_mib) * MIB;
    let sized = lane_budget::sized_megapixels(s.max_megapixels);
    let fit = lane_budget::lanes_that_fit(free, pool, sized);
    let lanes = lane_budget::default_lanes(s.lanes, fit);
    if !fit.fits {
        tracing::warn!(
            "not even {} decode lane fits: {} MiB free after the region, {} MiB pool cap, \
             photos up to {sized} MP; starting with {lanes}",
            lane_budget::MIN_LANES,
            free >> 20,
            s.pool_mib
        );
    }
    tracing::info!(
        "decode lanes {lanes}: cores {}, fit in {} MiB free {}",
        s.lanes,
        free >> 20,
        fit.lanes
    );
    lanes as usize
}

/// The card's name and bus id, refused when the expected card is another one.
///
/// # Errors
///
/// There is no CUDA device 0, or `expect` is set and names another PCI bus id.
pub fn identify(expect: Option<&str>) -> Result<(String, String), String> {
    let (name, bus) = gpu_frame::device_identity(0).map_err(|e| format!("no CUDA device: {e}"))?;
    tracing::info!("device 0: {name}, PCI bus id {bus}");
    if let Some(want) = expect
        && parse_bus_id(want) != parse_bus_id(&bus)
    {
        return Err(format!(
            "OP_FRAME_ENGINE_EXPECT_BUS_ID is {want} but device 0 is {bus} ({name}); \
             host runs set CUDA_DEVICE_ORDER=PCI_BUS_ID and CUDA_VISIBLE_DEVICES"
        ));
    }
    Ok((name, bus))
}

/// The roots a photo named by a key is read under, and the size no file may pass (the message
/// limit a bytes request is held to). When the landing folder is the `landing` folder of the
/// local store, it is created first: a fresh volume has none and the engine may start before the
/// front.
///
/// # Errors
///
/// The text naming the root or the setting that is not usable.
pub fn read_roots(s: &Settings) -> Result<KeyedRoots, String> {
    if let (Some(store), Some(landing)) = (&s.store_root, &s.landing_root) {
        prepare_landing(store, landing)
            .map_err(|e| format!("the landing root {}: {e}", landing.display()))?;
    }
    KeyedRoots::new(
        s.landing_root.as_deref(),
        s.source_root.as_deref(),
        u64::from(s.max_message_mib) * MIB,
    )?
    .with_store_root(s.store_root.as_deref())
}

/// The GPU pipeline.
pub struct GpuPipeline {
    flow: PhotoFlow<Gpu, GpuBudget>,
    gpu: Arc<Gpu>,
    ready: AtomicBool,
    lost_counted: AtomicBool,
    /// nvJPEG's device peak last logged, in steps of [`NVJPEG_LOG_STEP`].
    nvjpeg_logged: AtomicU64,
    /// When the frame pool is next given back to the driver.
    idle_trim: Mutex<IdleTrim>,
    /// The in-process runtime: every model the engine serves.
    native: Native<CudaDevice>,
}

/// The host decode budget: `OP_FRAME_ENGINE_HOST_DECODE_MIB`, or what the memory this engine can
/// use gives ([`Settings::host_decode_bytes`]), with its floor in the log.
fn host_decode_budget(s: &Settings, metrics: &Metrics) -> HostDecodeBudget {
    let bytes = s.host_decode_bytes(crate::memory::usable_bytes());
    tracing::info!(
        "host decode budget {} MiB (floor {} MiB)",
        bytes / MIB,
        s.host_decode_floor_bytes().div_ceil(MIB)
    );
    HostDecodeBudget::new(
        bytes,
        s.budget_wait_seconds,
        metrics.host_decode_in_use.clone(),
    )
}

/// The nvJPEG device peak is logged each time it passes another step of this many bytes.
const NVJPEG_LOG_STEP: u64 = 256 * MIB;

fn step<T, E: std::fmt::Display>(
    what: &str,
    f: impl FnOnce() -> Result<T, E>,
) -> Result<T, String> {
    let started = Instant::now();
    let out = f().map_err(|e| format!("{what}: {e}"))?;
    tracing::info!(
        "start: {what} in {:.0} ms",
        started.elapsed().as_secs_f64() * 1000.0
    );
    Ok(out)
}

impl GpuPipeline {
    /// Everything up to the first health check. Call inside the tokio runtime; it blocks while the
    /// kernels and the preloaded models load.
    ///
    /// # Errors
    ///
    /// Any start step fails (device identity, CUDA context, in-process runtime, pools, input
    /// region, kernels); the text names the step.
    pub fn start(
        s: &Settings,
        metrics: Arc<Metrics>,
        derived: Option<Arc<DerivedStore>>,
    ) -> Result<Self, String> {
        Self::start_reading(s, metrics, derived, Path::new(DICTIONARY_PATH))
    }

    /// [`GpuPipeline::start`] with `beside` holding card memory next to the engine: the segmenter,
    /// booked on this card's ledger.
    ///
    /// # Errors
    ///
    /// As [`GpuPipeline::start`].
    pub fn start_beside(
        s: &Settings,
        metrics: Arc<Metrics>,
        derived: Option<Arc<DerivedStore>>,
        beside: Option<Arc<dyn SideCar>>,
    ) -> Result<Self, String> {
        Self::start_all(s, metrics, derived, Path::new(DICTIONARY_PATH), beside)
    }

    /// [`GpuPipeline::start`] with the OCR dictionary at `dictionary`: a device test runs outside
    /// the image, which is the only place [`DICTIONARY_PATH`] exists.
    ///
    /// # Errors
    ///
    /// As [`GpuPipeline::start`].
    pub fn start_reading(
        s: &Settings,
        metrics: Arc<Metrics>,
        derived: Option<Arc<DerivedStore>>,
        dictionary: &Path,
    ) -> Result<Self, String> {
        Self::start_all(s, metrics, derived, dictionary, None)
    }

    fn start_all(
        s: &Settings,
        metrics: Arc<Metrics>,
        derived: Option<Arc<DerivedStore>>,
        dictionary: &Path,
        beside: Option<Arc<dyn SideCar>>,
    ) -> Result<Self, String> {
        let (_, bus) = identify(s.expect_bus_id.as_deref())?;
        let dictionary = step("OCR dictionary", || CtcDecoder::from_file(dictionary))?;
        let ctx = step("context", || Context::new(0))?;
        // the models and the lanes share this context, so the mode is set before any of them waits
        step(&format!("wait mode {}", s.wait), || {
            ctx.set_wait_mode(s.wait)
        })?;
        // the in-process runtime's ledger leases the frame pool before anything else is allocated
        let (native, pool_held) = step("in-process runtime", || {
            gpu_native::open(s, &metrics, beside)
        })?;
        // A step that fails after the models loaded ends their threads before the start returns
        // the refusal: the process exits with it, and a thread still dropping a TensorRT engine
        // races the library's exit teardown.
        let card_side = Self::card_side(s, (&ctx, &bus), dictionary, &native, metrics, derived);
        let (flow, gpu) = native.repository.unload_on_error(card_side)?;
        let reserved = gpu.frame_pool().reserved_reader();
        pool_held.attach(
            move || {
                reserved().map_err(|e| GpuError::Driver {
                    call: "cuMemPoolGetAttribute",
                    message: e.to_string(),
                })
            },
            gpu.nvjpeg_device_count(),
        );
        Ok(Self {
            flow,
            gpu,
            ready: AtomicBool::new(false),
            lost_counted: AtomicBool::new(false),
            nvjpeg_logged: AtomicU64::new(0),
            idle_trim: Mutex::new(IdleTrim::default()),
            native,
        })
    }

    /// The lanes, kernels and pools over the models `native` loaded, and the photo flow on them.
    fn card_side(
        s: &Settings,
        (ctx, bus): (&Arc<Context>, &str),
        dictionary: CtcDecoder,
        native: &Native<CudaDevice>,
        metrics: Arc<Metrics>,
        derived: Option<Arc<DerivedStore>>,
    ) -> Result<(PhotoFlow<Gpu, GpuBudget>, Arc<Gpu>), String> {
        let frames = step("frame pool", || {
            // nvJPEG's lane buffers come from the pool, outside its cap. The lanes start after
            // the pool, so this counts the most that can start (a small card may fit fewer)
            let lanes = if s.lanes_set {
                s.lanes
            } else {
                lane_budget::default_lanes_unfitted(s.lanes)
            };
            let per_lane = lane_budget::sized_megapixels(s.max_megapixels)
                * lane_budget::NVJPEG_BYTES_PER_MEGAPIXEL_PER_LANE as f64;
            let lane_bytes = u64::from(lanes) * per_lane.ceil() as u64;
            FramePool::with_lane_budget(ctx, Arc::clone(&native.frame_pool.cap), lane_bytes)
        })?;
        let input_bytes = usize::try_from(u64::from(s.input_mib) * MIB).unwrap_or(usize::MAX);
        let arena = step("input arena", || InputArena::new(ctx, input_bytes))?;
        let lanes = lane_count(s, ctx);
        let cfg = GpuConfig {
            lanes,
            launch_threads: launch_threads(crate::cores::physical_cores()),
            finish_threads: s.encode_threads as usize,
            jpeg_quality: s.jpeg_quality,
            crop_max_side: s.crop_max_side,
            stage_sync: s.stage_sync,
        };
        let gpu = Arc::new(step("lanes, kernels and pools", || {
            Gpu::start(ctx, frames, arena, &cfg, Arc::clone(&native.process))
        })?);
        let (major, minor, patch) = gpu.nvjpeg_version();
        tracing::info!(
            "frame engine on {bus}: {} decode lanes (nvJPEG {major}.{minor}.{patch}), {} launch \
             and {} finish threads, input region {} MiB, budget {} MiB, pool {} MiB, workers {}; \
             nvJPEG lane buffers {} MiB, counted outside the pool (grow-only, \
             op_frame_engine_nvjpeg_peak_bytes)",
            gpu.lane_count(),
            cfg.launch_threads,
            cfg.finish_threads,
            s.input_mib,
            s.budget_mib,
            s.pool_mib,
            s.workers,
            gpu.nvjpeg_device().0 >> 20,
        );
        let budget_bytes = u64::from(s.budget_mib) * MIB;
        let keyed = step("read-only roots", || read_roots(s))?;
        let flow = PhotoFlow {
            device: Arc::clone(&gpu),
            budget: GpuBudget::new(
                s.workers,
                budget_bytes,
                s.budget_wait_seconds,
                metrics.budget_in_use.clone(),
            ),
            host: host_decode_budget(s, &metrics),
            settings: PhotoSettings {
                min_megapixels: s.min_megapixels,
                max_megapixels: s.max_megapixels,
                decoders: s.decoders.clone(),
                budget_bytes,
                budget_wait: Duration::from_secs_f64(s.budget_wait_seconds),
                slab_wait: Duration::from_secs_f64(s.slab_wait_seconds),
                window: input_bytes / (s.workers as usize).max(1),
                keyed: Arc::new(keyed),
            },
            colour: ColourStep::new(s.colour_tables as usize, metrics.colour_table_bytes.clone()),
            metrics,
            dictionary: Arc::new(dictionary),
            derived,
        };
        Ok((flow, gpu))
    }

    fn metrics(&self) -> &Metrics {
        &self.flow.metrics
    }

    /// The frame pool's and the ledger's gauges, and the idle trim: a pool with nothing in use for
    /// [`POOL_IDLE_TRIM`] gives its cached memory back (`cuMemPoolTrimTo`).
    fn sample_pool(&self, m: &Metrics, busy: bool) {
        let gauge = |v: u64| i64::try_from(v).unwrap_or(i64::MAX);
        let pool = self.gpu.frame_pool();
        let due = self
            .idle_trim
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .due(Instant::now(), busy, POOL_IDLE_TRIM);
        if due {
            match pool.trim_idle() {
                Ok((before, after)) => {
                    m.pool_trims.inc();
                    tracing::info!(
                        "frame pool idle for {} s: trimmed {} MiB to {} MiB",
                        POOL_IDLE_TRIM.as_secs(),
                        before >> 20,
                        after >> 20
                    );
                }
                Err(e) => tracing::warn!("frame pool trim failed: {e}"),
            }
        }
        match (pool.reserved(), pool.reserved_peak()) {
            (Ok(now), Ok(peak)) => {
                m.pool_reserved.set(gauge(now));
                m.pool_reserved_peak.set(gauge(peak));
            }
            (Err(e), _) | (_, Err(e)) => tracing::warn!("frame pool size unreadable: {e}"),
        }
        let segmenter = self.native.process.card_memory().leases;
        let segmenter = segmenter.iter().filter(|l| l.model.as_str() == SEGMENTER);
        m.segmenter_leased
            .set(gauge(segmenter.map(|l| l.bytes).sum()));
        let (weights, workspace) = self.native.process.leased_by_kind();
        for (kind, bytes) in [("weights", weights), ("workspace", workspace)] {
            m.ledger_bytes
                .get_or_create(&ByKind { kind: kind.into() })
                .set(gauge(bytes));
        }
    }

    /// Count a lost context once, by the code its message names.
    fn count_lost(&self, why: &str) {
        if self.lost_counted.swap(true, Ordering::AcqRel) {
            return;
        }
        let code = why
            .split(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
            .find(|w| w.starts_with("CUDA_ERROR_"))
            .unwrap_or("unknown");
        self.metrics()
            .context_lost
            .get_or_create(&ByCode { code: code.into() })
            .inc();
        tracing::error!("CUDA context lost ({why}): refusing work, exiting");
    }
}

impl Pipeline for GpuPipeline {
    fn ready(&self) -> bool {
        self.ready.load(Ordering::Acquire) && !self.gpu.context().is_lost()
    }

    fn lost(&self) -> bool {
        self.gpu.context().is_lost()
    }

    fn wake(&self) -> &Notify {
        &self.gpu.wake
    }

    fn check_source(&self, file: &FileRef) -> Result<(), RequestError> {
        let store = self.flow.derived.as_ref().map(|d| &d.durable);
        self.flow.settings.keyed.check(file, store)
    }

    fn check_derived(&self, _derived: &DerivedRequest) -> Result<(), RequestError> {
        self.flow
            .derived
            .as_ref()
            .map(|_| ())
            .ok_or_else(RequestError::missing_store)
    }

    fn repository(&self) -> Option<Arc<dyn ModelRepository>> {
        Some(Arc::new(self.native.repository.clone()) as Arc<dyn ModelRepository>)
    }

    fn card(&self) -> Option<CardFacts> {
        let memory = self.native.process.card_memory();
        let (_, total_bytes) = memory.device?;
        let models = memory
            .leases
            .iter()
            .filter(|lease| lease.model.as_str() != FRAME_POOL);
        Some(CardFacts {
            name: self.gpu.context().device_name().ok()?,
            total_bytes,
            budget_bytes: memory.usable_bytes,
            held_bytes: models.map(|lease| lease.bytes).sum(),
        })
    }

    async fn check(&self) {
        let lost = self.lost();
        if lost {
            self.count_lost("found by the health check");
        }
        self.ready.store(!lost, Ordering::Release);
        let m = self.metrics();
        self.native.process.sample(&m.models, &self.native.names);
        let usage = self.gpu.arena().usage();
        let gauge = |v: u64| i64::try_from(v).unwrap_or(i64::MAX);
        m.slab_in_use.set(gauge(usage.in_use as u64));
        m.slab_peak.set(gauge(usage.peak as u64));
        m.slab_waits.set(gauge(usage.waits));
        self.sample_pool(m, usage.in_use > 0);
        let (nvjpeg, nvjpeg_peak) = self.gpu.nvjpeg_device();
        m.nvjpeg_in_use.set(gauge(nvjpeg as u64));
        m.nvjpeg_peak.set(gauge(nvjpeg_peak as u64));
        let step = nvjpeg_peak as u64 / NVJPEG_LOG_STEP;
        if self.nvjpeg_logged.fetch_max(step, Ordering::AcqRel) < step {
            tracing::info!(
                "nvJPEG lane buffers: peak {} MiB, {} MiB now, over {} lanes (outside the pool)",
                nvjpeg_peak >> 20,
                nvjpeg >> 20,
                self.gpu.lane_count()
            );
        }
    }

    fn tensor_model_ready(&self, model: &str) -> bool {
        // shipped or not (promoted, bake-off), a model serves once the repository has it loaded
        self.native.repository.is_ready(model)
    }

    async fn infer_tensors(&self, call: TensorCall) -> Result<Vec<OutputTensor>, PipelineError> {
        let answer = self.gpu.infer_host(call).await;
        if let Err(PipelineError::ContextLost(why)) = &answer {
            self.ready.store(false, Ordering::Release);
            self.count_lost(why);
        }
        answer
    }

    async fn process(&self, photo: Photo) -> Result<PhotoAnswer, PipelineError> {
        let answer = self.flow.process(photo).await;
        if let Err(PipelineError::ContextLost(why)) = &answer {
            self.ready.store(false, Ordering::Release);
            self.count_lost(why);
        }
        answer
    }

    async fn close(self) {
        let Self {
            flow, gpu, native, ..
        } = self;
        drop(flow);
        // Every model thread ends before the process does: each drops its TensorRT engine and
        // contexts, which must not race the library's exit teardown.
        let repository = native.repository.clone();
        match tokio::task::spawn_blocking(move || repository.unload_all()).await {
            Ok(failed) => {
                for (model, why) in failed {
                    tracing::warn!(%model, "the model did not unload at close: {why}");
                }
            }
            Err(e) => tracing::warn!("the unload of the models at close failed: {e}"),
        }
        if Arc::try_unwrap(gpu).is_err() {
            tracing::warn!(
                "photos still hold the pipeline: its card memory is left to process exit"
            );
        }
    }
}

impl GpuPipeline {
    /// The card side of the pipeline, for the video service that runs beside the photos.
    #[must_use]
    pub fn gpu(&self) -> &Arc<Gpu> {
        &self.gpu
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn launch_threads_derive_from_the_cores_with_a_floor_of_two() {
        assert_eq!(launch_threads(24), 4);
        assert_eq!(launch_threads(8), 2);
        assert_eq!(launch_threads(1), 2);
    }

    #[test]
    fn a_landing_folder_inside_the_store_is_made_at_the_start_and_any_other_is_not() {
        let dir = tempfile::tempdir().expect("a directory");
        let store = std::fs::canonicalize(dir.path()).expect("canonical");
        let settings = |landing: &str| Settings {
            store_root: Some(store.clone()),
            landing_root: Some(store.join(landing)),
            ..Settings::default()
        };
        read_roots(&settings("landing")).expect("the folder is made");
        assert!(store.join("landing").is_dir());
        let err = read_roots(&settings("elsewhere")).expect_err("not made, not usable");
        assert!(err.contains("landing root"), "{err}");
    }
}
