//! A model's lease names what its load puts on the card, and the card's ledger never admits a load
//! the card cannot hold (the release round RR12 red: on the 12 GB card a load the ledger admitted
//! failed in the driver, `DriverError(CUDA_ERROR_OUT_OF_MEMORY)`). Every test is `#[ignore]`d: it
//! needs a card, `libnvinfer.so.11`, NVML listing this process (run on the host, not in a container)
//! and a repository whose models have their engines built (`scripts/test/build_test_engines.sh`).
//!
//! What this process holds on the card is NVML's per-process figure, so another process of the same
//! card does not move it. A first load and unload of each model come first: the session's kernel
//! runtime and TensorRT's own start are made once for the engine's life, which the reserve
//! (`OP_FRAME_ENGINE_VRAM_RESERVE_MIB`) is for, not a model's lease.
//!
//! ```text
//! CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 CUDAKIT_REQUIRE_GPU=1 \
//! OP_TRT_TEST_MODELS=<repository> OP_TRT_LIB_DIR=<folder of libnvinfer.so.11> \
//!   cargo test --release -p frame_engine --features gpu-tests --test trt_lease_device -- \
//!   --ignored --nocapture --test-threads 1
//! ```
//!
//! `OP_TRT_TEST_LEASE_MODELS` names the models (comma separated; default the detector, whose three
//! shapes at every batch to 64 are the most execution contexts of a fixed engine, and the PE crop
//! encoder, the model RR12 failed on).
#![cfg(feature = "gpu-tests")]

mod device_rig;

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::Duration;

use device_rig::{env_path, native_on_tensorrt};
use frame_engine::engine::native::{Native, NativeConfig, default_ocr_shapes};
use frame_engine::repository::{ModelRepository, RepositoryError};
use gpu_runtime::{CudaDevice, GpuError, NvmlLib, NvmlSource, VramProbe};

const MIB: u64 = 1 << 20;
/// NVML reports a process's memory at the driver's 2 MiB granularity.
const NVML_GRAIN: u64 = 2 * MIB;
/// The frame pool the start leases; no photo runs, so it is never filled.
const POOL: u64 = 64 * MIB;

/// What NVML attributes to this process on the card.
struct Own {
    nvml: NvmlLib,
    uuid: String,
}

impl Own {
    fn of(dev: &CudaDevice) -> Self {
        let nvml = NvmlLib::load()
            .expect("NVML starts")
            .expect("NVML is on this host");
        Self {
            nvml,
            uuid: dev.uuid().expect("the card's UUID"),
        }
    }

    fn bytes(&self) -> Result<u64, GpuError> {
        let reading = self.nvml.reading(&self.uuid, std::process::id())?;
        reading.own_bytes.ok_or_else(|| GpuError::Driver {
            call: "nvmlDeviceGetComputeRunningProcesses",
            message: "NVML does not list this process: run on the host, not in a container"
                .to_owned(),
        })
    }

    fn now(&self) -> u64 {
        self.bytes().expect("NVML reads this process")
    }
}

/// A card of `cap` bytes holding only this process: what a smaller card than the test's would
/// report free, read from NVML's figure for this process. Until the cap and the reading are set
/// (after the start) it reports the cap free.
struct SmallCard {
    own: OnceLock<Arc<Own>>,
    cap: AtomicU64,
}

impl VramProbe for SmallCard {
    fn mem_info(&self) -> Result<(u64, u64), GpuError> {
        let cap = self.cap.load(Ordering::Relaxed);
        let held = match self.own.get() {
            Some(own) => own.bytes()?,
            None => 0,
        };
        Ok((cap.saturating_sub(held), cap))
    }
}

fn models() -> Vec<String> {
    gpu_parity::inputs::optional("OP_TRT_TEST_LEASE_MODELS")
        .unwrap_or_else(|| "yolov11_small_trt_end2end,pe_crop_encoder".to_owned())
        .split(',')
        .map(str::to_owned)
        .collect()
}

fn config(reserve: u64) -> NativeConfig {
    NativeConfig {
        pool_bytes: POOL,
        reserve_bytes: reserve,
        model_dir: env_path("OP_TRT_TEST_MODELS"),
        call_timeout: Duration::from_secs(30),
        ocr_shapes: default_ocr_shapes(),
        preload: Vec::new(),
        rect_shapes: false,
    }
}

fn runtime() -> tokio::runtime::Runtime {
    tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .expect("a runtime")
}

fn leased(native: &Native<CudaDevice>) -> u64 {
    let (weights, workspace) = native.process.leased_by_kind();
    weights + workspace
}

fn load(
    rt: &tokio::runtime::Runtime,
    native: &Native<CudaDevice>,
    name: &str,
) -> Result<(), RepositoryError> {
    rt.block_on(native.repository.load(name))
}

fn unload_all(native: &Native<CudaDevice>) {
    let failed = native.repository.unload_all();
    assert!(failed.is_empty(), "the models did not unload: {failed:?}");
}

/// Waits for the card's work: cudarc's default pool (release threshold 0) gives what was freed back
/// to the driver at a synchronisation, so NVML's figure is then what allocations hold (an unloaded
/// model's memory stays in the pool until one).
fn settle_card(dev: &CudaDevice) {
    dev.context().synchronize().expect("the card's work ends");
}

/// What a load of `name` adds to the card and to the ledger, as `(card, ledger)`, after a first
/// load and unload made what lives as long as the engine.
fn growth(
    rt: &tokio::runtime::Runtime,
    (native, dev): (&Native<CudaDevice>, &CudaDevice),
    own: &Own,
    name: &str,
) -> (u64, u64) {
    settle_card(dev);
    let (card, ledger) = (own.now(), leased(native));
    load(rt, native, name).unwrap_or_else(|e| panic!("{name}: {e}"));
    let first = (
        own.now().saturating_sub(card),
        leased(native).saturating_sub(ledger),
    );
    unload_all(native);
    let cached = own.now();
    settle_card(dev);
    let (card, ledger) = (own.now(), leased(native));
    println!(
        "{name}: the first load put {:.1} MiB on the card, {:.1} MiB on the ledger; after the unload the pool kept {:.1} MiB until trimmed",
        first.0 as f64 / MIB as f64,
        first.1 as f64 / MIB as f64,
        cached.saturating_sub(card) as f64 / MIB as f64,
    );
    load(rt, native, name).unwrap_or_else(|e| panic!("{name}: {e}"));
    let grown = (
        own.now().saturating_sub(card),
        leased(native).saturating_sub(ledger),
    );
    unload_all(native);
    settle_card(dev);
    grown
}

#[test]
#[ignore = "needs a card, TensorRT, NVML and the built engines"]
fn a_fixed_engines_load_puts_no_more_on_the_card_than_its_lease() {
    let rt = runtime();
    let (native, dev) = native_on_tensorrt(&config(1 << 30), None).expect("the engine starts");
    let own = Own::of(&dev);
    let mut over = Vec::new();
    for name in models() {
        let (card, ledger) = growth(&rt, (&native, &dev), &own, &name);
        println!(
            "{name}: the second load put {:.1} MiB on the card and {:.1} MiB on the ledger ({:+.1} MiB unleased)",
            card as f64 / MIB as f64,
            ledger as f64 / MIB as f64,
            (card as f64 - ledger as f64) / MIB as f64,
        );
        if card > ledger + NVML_GRAIN {
            over.push(format!("{name}: {card} bytes on the card, {ledger} leased"));
        }
    }
    unload_all(&native);
    assert!(
        over.is_empty(),
        "a load put more on the card than its lease: {over:?}"
    );
}

/// Samples what this process holds every few milliseconds while a load runs, and keeps the most.
struct Peak {
    most: Arc<AtomicU64>,
    stop: Arc<AtomicBool>,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl Peak {
    fn watch(own: &Arc<Own>) -> Self {
        let most = Arc::new(AtomicU64::new(own.now()));
        let stop = Arc::new(AtomicBool::new(false));
        let thread = {
            let (own, most, stop) = (Arc::clone(own), Arc::clone(&most), Arc::clone(&stop));
            std::thread::spawn(move || {
                while !stop.load(Ordering::Relaxed) {
                    if let Ok(bytes) = own.bytes() {
                        most.fetch_max(bytes, Ordering::Relaxed);
                    }
                    std::thread::sleep(Duration::from_millis(5));
                }
            })
        };
        Self {
            most,
            stop,
            thread: Some(thread),
        }
    }

    fn most(mut self, own: &Own) -> u64 {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(thread) = self.thread.take() {
            thread.join().expect("the sampler ends");
        }
        self.most.load(Ordering::Relaxed).max(own.now())
    }
}

/// The ledger reads the card through [`SmallCard`]: a card that holds this process's start, the
/// first model's lease and 32 MiB more, less than a load makes beside its leases, with a reserve of
/// 256 MiB. Each model in turn either loads within the small card or is refused by the ledger
/// (`OverBudget`, `RESOURCE_EXHAUSTED`); at no point does the process hold more than the small card has,
/// which on a real card of that size is the driver's `CUDA_ERROR_OUT_OF_MEMORY`. Before the fix the
/// first model passed the ledger and then made its execution contexts and graphs beside the lease,
/// past the small card.
#[test]
#[ignore = "needs a card, TensorRT, NVML and the built engines"]
fn on_a_small_card_every_load_fits_or_is_refused_by_the_ledger() {
    let rt = runtime();
    let names = models();
    let reserve = 256 * MIB;
    let card = Arc::new(SmallCard {
        own: OnceLock::new(),
        cap: AtomicU64::new(u64::MAX),
    });
    let (native, dev) =
        native_on_tensorrt(&config(reserve), Some(card.clone())).expect("the engine starts");
    let own = Arc::new(Own::of(&dev));
    assert!(card.own.set(Arc::clone(&own)).is_ok(), "set once");
    let first = &names[0];
    // learn the first model's lease, and make what lives as long as the engine
    load(&rt, &native, first).unwrap_or_else(|e| panic!("{first}: {e}"));
    let lease = leased(&native) - POOL;
    unload_all(&native);
    settle_card(&dev);
    let base = own.now();
    let cap = base + lease + 32 * MIB;
    card.cap.store(cap, Ordering::Relaxed);
    println!(
        "a card of {:.1} MiB: {:.1} MiB held after the start, {first}'s lease {:.1} MiB, reserve {:.1} MiB",
        cap as f64 / MIB as f64,
        base as f64 / MIB as f64,
        lease as f64 / MIB as f64,
        reserve as f64 / MIB as f64,
    );
    let mut over = Vec::new();
    for name in &names {
        let peak = Peak::watch(&own);
        let result = load(&rt, &native, name);
        let most = peak.most(&own);
        println!(
            "{name}: the process held {:.1} MiB at most: {result:?}",
            most as f64 / MIB as f64
        );
        if !matches!(result, Ok(()) | Err(RepositoryError::OverBudget(_))) {
            over.push(format!(
                "{name}: neither loaded nor refused by the ledger: {result:?}"
            ));
        }
        if most > cap {
            over.push(format!(
                "{name}: the process reached {most} bytes on a card of {cap}"
            ));
        }
    }
    unload_all(&native);
    assert!(over.is_empty(), "{over:#?}");
}
