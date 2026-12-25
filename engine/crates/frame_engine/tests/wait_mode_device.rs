//! The waits of the host for the card. The wait modes of `OP_FRAME_ENGINE_WAIT`: the driver takes
//! each flag on the retained primary context, and a stream wait ends under each. That a waiting
//! thread sleeps under `block` is a measurement (the process's CPU seconds), not judged here. And
//! their number: a detector call on the `rust` executor waits for the card once, counted through
//! the weight store's sink. Needs a card:
//! `CUDA_VISIBLE_DEVICES=2 cargo test -p frame_engine --features gpu-tests --test wait_mode_device -- --ignored`.
#![cfg(feature = "gpu-tests")]

use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use gpu_frame::{Context, DeviceCap, DeviceRange, FramePool, Stream, WaitMode};
use gpu_nn::kernels::{NnRuntime, Options};
use gpu_nn::net::cuda::{DeviceSource, Started};
use gpu_nn::net::fp16::Precision;
use gpu_runtime::{
    CudaDevice, DeviceBackend, DeviceSelection, Direction, EvictingGovernor, ModelId, PinnedPool,
    TransferSink, VramBudget, WeightStore,
};
use yolors::arch::{Spec, Task, Template};
use yolors::exec::{DeviceSession, ModelFiles};
use yolors::manifest::Manifest;

#[test]
#[ignore = "needs a card"]
fn the_driver_takes_every_wait_mode_and_streams_still_wait() {
    let ctx = Context::new(0).expect("a card");
    for mode in [WaitMode::Block, WaitMode::Spin, WaitMode::Auto] {
        assert_eq!(ctx.set_wait_mode(mode), Ok(()), "{mode}");
        let stream = Stream::new(&ctx).expect("stream");
        assert_eq!(stream.synchronize(), Ok(()), "{mode}");
    }
}

/// Counts the host waits a session reports.
#[derive(Default)]
struct Waits(AtomicUsize);

impl Waits {
    fn count(&self) -> usize {
        self.0.load(Ordering::Relaxed)
    }
}

impl TransferSink for Waits {
    fn pinned_copy(&self, _direction: Direction, _bytes: u64) {}

    fn stream_wait(&self) {
        self.0.fetch_add(1, Ordering::Relaxed);
    }
}

/// The kernel runtime and a weight store on its context whose sessions report to `sink`.
fn card(sink: Arc<dyn TransferSink>) -> (Arc<NnRuntime>, WeightStore<CudaDevice>) {
    let selected = DeviceSelection::new(0).resolve_system().expect("card 0");
    let runtime = Arc::new(NnRuntime::open(0, Options::default()).expect("kernel runtime"));
    let dev = Arc::new(
        CudaDevice::open_on(&selected, runtime.gpu().context().clone()).expect("the card"),
    );
    let (_, total) = dev.mem_info().expect("the card's memory");
    let governor = Arc::new(
        EvictingGovernor::new(
            VramBudget {
                budget_bytes: total / 2,
                headroom_bytes: 0,
                reserved_external_bytes: 0,
            },
            dev.clone(),
        )
        .expect("a budget"),
    );
    let staging = Arc::new(PinnedPool::new(Arc::clone(&dev), 1 << 20, 2).expect("staging"));
    let weights = WeightStore::new(dev, governor, staging, sink, Duration::from_secs(120));
    (runtime, weights)
}

#[test]
#[ignore = "needs a card: scripts/test/gpu_device_tests.sh runs it"]
fn a_detector_call_on_the_rust_executor_waits_for_the_card_once() {
    let waits = Arc::new(Waits::default());
    let (runtime, weights) = card(waits.clone());
    let dir =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../yolors/tests/fixtures/tiny_detect");
    let manifest = Manifest::read(&dir).expect("model.json");
    // the fixture's own scale, given to the template as the tests of `yolors` give it
    let template = Template::builtin("yolo26", Task::Detect)
        .expect("the yolo26 template")
        .with_scale("t", [0.5, 0.03125, 1024.0]);
    let spec = Spec::from_manifest_with(&manifest, &template).expect("the fixture's spec");
    let mut session = DeviceSession::new(
        &runtime,
        (&weights, &ModelId::new("tiny_detect")),
        ModelFiles {
            folder: &dir,
            manifest: &manifest,
            spec: &spec,
        },
        ((64, 64), 1),
    )
    .expect("a detector session");
    let ctx = Context::new(0).expect("a card");
    let stream = Stream::new(&ctx).expect("stream");
    let pool = FramePool::new(&ctx, DeviceCap::new(1 << 24)).expect("a pool");
    let image = pool
        .upload(&vec![128; 3 * 64 * 64], &stream)
        .expect("on the card");
    let parts = [DeviceSource::new(image.device_addr(), image.len())];
    assert_eq!(waits.count(), 0, "a load's waits are not a call's");

    session
        .run_from_device_at(Precision::Fp32, 1, &parts)
        .expect("a call");
    assert_eq!(waits.count(), 1, "a call answered at once");

    let Started::Queued(pending) = session
        .launch_from_device_at(Precision::Fp32, 1, &parts)
        .expect("a launch")
    else {
        panic!("an FP32 session queues its batch");
    };
    assert_eq!(waits.count(), 1, "a launch waits for nothing");
    session.finish(pending).expect("its answer");
    assert_eq!(waits.count(), 2, "one wait for a launched call");
}
