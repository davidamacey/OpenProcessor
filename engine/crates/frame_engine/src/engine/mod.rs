//! The GPU pipeline (`frame_engine/engine.py` and `__main__.py`'s start): one card, its decode
//! lanes, launch and finish pools, the region registered with the model server, and the photo
//! flow over them, behind the front's [`Pipeline`] seam.
//!
//! Start, in order, each step logged with its time: the card's name and PCI bus id, read without
//! a context (refused when `OP_FRAME_ENGINE_EXPECT_BUS_ID` names another card), the context, the
//! frame pool under `OP_FRAME_ENGINE_POOL_MIB`, the region, the model-server channels (opened
//! lazily: the server may start later), the lanes, the kernels (embedded cubins loaded) and the pools. The region
//! is registered by the first health check, after the purge of this card's prefix.
//!
//! Readiness (`transport.ready() and not engine.lost`): the model server answers ready, the region
//! is registered, and the context is not lost; one atomic read. A lost context is a sticky CUDA
//! code from any call (`gpu_frame`'s table): every photo is refused, readiness turns false and the
//! health tick ends the process for its restart policy. At a clean stop the region is unregistered,
//! then freed (`ModelServer::close`).

mod gpu;
mod gpu_native;
pub mod native;
mod slots;

use std::sync::Arc;
use std::sync::Mutex as StdMutex;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant};

use gpu_frame::OutputTensor;
use gpu_frame::model_server::RegistrationCause;
use gpu_frame::{Context, DeviceCap, FramePool, InputMode, ModelServer, ModelServerConfig, Region};
use gpu_runtime::CudaDevice;
use tokio::sync::Notify;

pub use self::gpu::{Gpu, GpuConfig, NativeCalls};
use self::native::Native;
pub use self::slots::Frame;
use crate::branches::ocr::ctc::{CtcDecoder, DICTIONARY_PATH};
use crate::colour::ColourStep;
use crate::lane_budget;
use crate::metrics::{ByCause, ByCode, Metrics};
use crate::photo::budget::{GpuBudget, HostDecodeBudget};
use crate::photo::derived_files::{DerivedRequest, DerivedStore};
use crate::photo::read::KeyedRoots;
use crate::photo::{PhotoFlow, PhotoSettings};
use crate::pipeline::{Photo, PhotoAnswer, Pipeline, PipelineError, TensorCall};
use crate::repository::ModelRepository;
use crate::settings::{Settings, Transport, parse_bus_id};
use crate::wire::contract::contract;
use crate::wire::request::RequestError;
use op_local_file::FileRef;
use op_storage::local::prepare_landing;

const MIB: u64 = 1 << 20;
/// Region names start with this, then the card and the instance (`transport.REGION_PREFIX`).
const REGION_PREFIX: &str = "op-fe-";

/// `transport.region_prefix`: every region of this card's engine `instance` carries it.
pub fn region_prefix(card: &str, instance: &str) -> String {
    let safe: String = card
        .to_lowercase()
        .chars()
        .map(|c| if c.is_alphanumeric() { c } else { '-' })
        .collect();
    format!("{REGION_PREFIX}{safe}-{instance}-")
}

/// `transport.process_identity`: the host name (the container id under Docker) and the process id.
pub fn process_identity() -> String {
    let host = std::fs::read_to_string("/proc/sys/kernel/hostname")
        .map_or_else(|_| "host".into(), |h| h.trim().to_owned());
    format!("{host}-{}", std::process::id())
}

/// Launch threads per card before N0's measurement by thread role sets them (plan 17 section
/// 2.1): the physical cores over 6, at least 2.
pub fn launch_threads(physical_cores: usize) -> usize {
    (physical_cores / 6).max(2)
}

/// Decode lanes to start: `OP_FRAME_ENGINE_LANES` when set, else the cores lowered to what fits in
/// the card's free memory (the pool cap set aside; the region is already taken). The lane buffers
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

/// The in-process runtime, when `OP_FRAME_ENGINE_NATIVE_FAMILIES` names families.
fn start_native(s: &Settings, metrics: &Metrics) -> Result<Option<Native<CudaDevice>>, String> {
    if s.native.families.is_empty() {
        return Ok(None);
    }
    step("in-process runtime", || gpu_native::open(s, metrics)).map(Some)
}

/// The frame pool's cap: a lease of the in-process runtime's ledger when there is one, else the
/// engine's own cap.
fn frame_cap(s: &Settings, native: Option<&Native<CudaDevice>>) -> Arc<DeviceCap> {
    native.map_or_else(
        || DeviceCap::new(usize::try_from(u64::from(s.pool_mib) * MIB).unwrap_or(usize::MAX)),
        |n| Arc::clone(&n.frame_pool.cap),
    )
}

/// The model-server connection that holds `region`, its transport and its name prefix as given.
fn model_server(
    s: &Settings,
    (prefix, body): (&str, bool),
    region: Region,
) -> Result<ModelServer, gpu_frame::model_server::ConfigError> {
    ModelServer::new(
        ModelServerConfig {
            url: s.triton_url.clone(),
            channels: s.triton_channels as usize,
            call_timeout: Duration::from_secs_f64(s.triton_timeout_seconds),
            region_name: format!("{prefix}{}", process_identity()),
            region_prefix: prefix.to_owned(),
            device_id: i64::from(s.triton_device_id),
            inputs: if body {
                InputMode::Body
            } else {
                InputMode::SharedMemory
            },
        },
        region,
    )
}

/// The GPU pipeline.
pub struct GpuPipeline {
    flow: PhotoFlow<Gpu, GpuBudget>,
    gpu: Arc<Gpu>,
    ready: AtomicBool,
    lost_counted: AtomicBool,
    registrations: [AtomicU64; 3],
    /// nvJPEG's device peak last logged, in steps of [`NVJPEG_LOG_STEP`].
    nvjpeg_logged: AtomicU64,
    /// The registration failure last logged, so a check that fails the same way every tick logs
    /// it once.
    registration_logged: StdMutex<Option<String>>,
    /// The in-process runtime, when `OP_FRAME_ENGINE_NATIVE_FAMILIES` names families.
    native: Option<Native<CudaDevice>>,
}

/// `now` when it differs from the failure last seen (and remembers it); None when it repeats or
/// the failure is gone, so a failure that comes back is logged again.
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

fn new_failure(seen: &StdMutex<Option<String>>, now: Option<String>) -> Option<String> {
    let mut seen = seen
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if *seen == now {
        return None;
    }
    seen.clone_from(&now);
    now
}

/// The nvJPEG device peak is logged each time it passes another step of this many bytes.
const NVJPEG_LOG_STEP: u64 = 256 * MIB;

const CAUSES: [RegistrationCause; 3] = [
    RegistrationCause::Start,
    RegistrationCause::ServerLostRegion,
    RegistrationCause::RegionUnknown,
];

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
    /// Everything up to the first health check. Call inside the tokio runtime (the model-server
    /// channels are tonic's); it blocks while the kernels load.
    ///
    /// # Errors
    ///
    /// Any start step fails (device identity, CUDA context, pools, region, model-server channels, kernels, registration); the text names the step.
    pub fn start(
        s: &Settings,
        metrics: Arc<Metrics>,
        derived: Option<Arc<DerivedStore>>,
    ) -> Result<Self, String> {
        let (_, bus) = identify(s.expect_bus_id.as_deref())?;
        let dictionary = step("OCR dictionary", || {
            CtcDecoder::from_file(std::path::Path::new(DICTIONARY_PATH))
        })?;
        let ctx = step("context", || Context::new(0))?;
        // the in-process runtime's ledger leases the frame pool before anything else is allocated
        let native = start_native(s, &metrics)?;
        let cap = frame_cap(s, native.as_ref());
        let frames = step("frame pool", || FramePool::new(&ctx, cap))?;
        let region_bytes = usize::try_from(u64::from(s.region_mib) * MIB).unwrap_or(usize::MAX);
        let body = s.transport == Transport::Body;
        // the body transport never lets the model server import the region: it is not exported
        let region = step("region", || {
            if body {
                Region::local(&ctx, region_bytes)
            } else {
                Region::new(&ctx, region_bytes)
            }
        })?;
        let prefix = region_prefix(&bus, &s.instance);
        let server = step("model-server channels", || {
            model_server(s, (&prefix, body), region)
        })?;
        let lanes = lane_count(s, &ctx);
        let cfg = GpuConfig {
            lanes,
            launch_threads: launch_threads(crate::cores::physical_cores()),
            finish_threads: s.encode_threads as usize,
            jpeg_quality: s.jpeg_quality,
            crop_max_side: s.crop_max_side,
            stage_sync: s.stage_sync,
            body,
        };
        let gpu = Arc::new(step("lanes, kernels and pools", || {
            Gpu::start(
                &ctx,
                frames,
                server,
                &cfg,
                native.as_ref().map(Native::calls),
            )
        })?);
        let (major, minor, patch) = gpu.nvjpeg_version();
        tracing::info!(
            "frame engine on {bus}: {} decode lanes (nvJPEG {major}.{minor}.{patch}), {} launch \
             and {} finish threads, region {} MiB ({}), budget {} MiB, pool {} MiB, workers {}; \
             nvJPEG lane buffers {} MiB, counted outside the pool (grow-only, \
             op_frame_engine_nvjpeg_peak_bytes)",
            gpu.lane_count(),
            cfg.launch_threads,
            cfg.finish_threads,
            s.region_mib,
            gpu.server.region_name(),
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
                window: region_bytes / (s.workers as usize).max(1),
                keyed: Arc::new(keyed),
            },
            colour: ColourStep::new(s.colour_tables as usize, metrics.colour_table_bytes.clone()),
            metrics,
            dictionary: Arc::new(dictionary),
            derived,
        };
        Ok(Self {
            flow,
            gpu,
            ready: AtomicBool::new(false),
            lost_counted: AtomicBool::new(false),
            registrations: Default::default(),
            nvjpeg_logged: AtomicU64::new(0),
            registration_logged: StdMutex::new(None),
            native,
        })
    }

    fn metrics(&self) -> &Metrics {
        &self.flow.metrics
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
        self.native
            .as_ref()
            .map(|n| Arc::new(n.repository.clone()) as Arc<dyn ModelRepository>)
    }

    async fn check(&self) {
        let health = self.gpu.server.check().await;
        let failure = self.gpu.server.registration_error();
        if let Some(why) = new_failure(&self.registration_logged, failure) {
            tracing::warn!("{why}");
        }
        let lost = self.lost();
        if lost {
            self.count_lost("found by the health check");
        }
        self.ready.store(health.ready() && !lost, Ordering::Release);
        let m = self.metrics();
        for (k, cause) in CAUSES.into_iter().enumerate() {
            let now = self.gpu.server.registrations(cause);
            let seen = self.registrations[k].swap(now, Ordering::AcqRel);
            if now > seen {
                m.registrations
                    .get_or_create(&ByCause {
                        cause: cause.label().into(),
                    })
                    .inc_by(now - seen);
            }
        }
        if let Some(native) = &self.native {
            native.process.sample(&m.models, &native.names);
        }
        let usage = self.gpu.server.region().usage();
        let gauge = |v: u64| i64::try_from(v).unwrap_or(i64::MAX);
        m.slab_in_use.set(gauge(usage.in_use as u64));
        m.slab_peak.set(gauge(usage.peak as u64));
        m.slab_waits.set(gauge(usage.waits));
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
        if contract().tensor_model(model).is_none() {
            // not shipped: a repository model (promoted, bake-off) serves once it is loaded
            return self
                .native
                .as_ref()
                .is_some_and(|n| n.repository.is_ready(model));
        }
        self.native.as_ref().is_none_or(|n| {
            n.names
                .binary_search_by(|name| name.as_str().cmp(model))
                .is_err()
                || n.repository.is_ready(model)
        })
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
        let Self { flow, gpu, .. } = self;
        drop(flow);
        let Ok(gpu) = Arc::try_unwrap(gpu) else {
            tracing::warn!("photos still hold the pipeline: the region is left to process exit");
            return;
        };
        let server = gpu.into_server();
        if let Ok(server) = Arc::try_unwrap(server) {
            let freed = server.close().await;
            tracing::info!("region unregistered and freed: {freed}");
        } else {
            tracing::warn!("a call still holds the region: it is left to process exit");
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
    fn a_repeating_registration_failure_is_reported_once_and_again_after_it_cleared() {
        let seen = StdMutex::new(None);
        let why = || Some("registering region x failed: no".to_string());
        assert_eq!(new_failure(&seen, None), None);
        assert_eq!(new_failure(&seen, why()), why());
        assert_eq!(new_failure(&seen, why()), None);
        assert_eq!(new_failure(&seen, None), None);
        assert_eq!(new_failure(&seen, why()), why());
    }

    #[test]
    fn the_region_is_named_as_the_python_transport_names_it() {
        assert_eq!(
            region_prefix("0000:65:00.0", "fe0"),
            "op-fe-0000-65-00-0-fe0-"
        );
        assert_eq!(
            region_prefix("0000:B3:00.0", "fe-1"),
            "op-fe-0000-b3-00-0-fe-1-"
        );
        let id = process_identity();
        assert!(id.ends_with(&format!("-{}", std::process::id())));
    }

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
