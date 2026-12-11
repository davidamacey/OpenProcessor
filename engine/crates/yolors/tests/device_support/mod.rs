//! The card and the answer helpers the device tests of `yolors` share (`device_gpu.rs`,
//! `device_suppression_gpu.rs`).

#![allow(dead_code, reason = "each device test binary uses a different subset")]

use std::sync::Arc;
use std::time::Duration;

use gpu_nn::kernels::{NnRuntime, Options, open_runtime};
use gpu_runtime::{
    CudaDevice, DeviceSelection, EvictingGovernor, NoSink, PinnedPool, VramBudget, WeightStore,
};
use yolors::Answer;

pub struct Card {
    pub runtime: Arc<NnRuntime>,
    pub store: WeightStore<CudaDevice>,
}

/// The card and its weight store, or `None` (with a note) unless `CUDAKIT_REQUIRE_GPU=1`.
pub fn card() -> Option<Card> {
    if std::env::var_os("CUDAKIT_REQUIRE_GPU").is_none_or(|v| v != "1") {
        eprintln!("skipping: set CUDAKIT_REQUIRE_GPU=1 to run GPU tests");
        return None;
    }
    let selected = DeviceSelection::new(0).resolve_system().expect("card 0");
    // The weight store shares the runtime's context: a graph capture pauses cudarc's event
    // tracking on that context only.
    let runtime = Arc::new(open_runtime(0, Options::default()).expect("the kernel runtime"));
    let dev = Arc::new(
        CudaDevice::open_on(&selected, runtime.gpu().context().clone()).expect("the device"),
    );
    let (_, total) = gpu_runtime::VramProbe::mem_info(dev.as_ref()).expect("memory");
    let gov = Arc::new(
        EvictingGovernor::new(
            VramBudget {
                budget_bytes: total / 2,
                headroom_bytes: 0,
                reserved_external_bytes: 0,
            },
            dev.clone(),
        )
        .expect("a governor"),
    );
    let staging = Arc::new(PinnedPool::new(dev.clone(), 1 << 20, 2).expect("staging"));
    let store = WeightStore::new(dev, gov, staging, Arc::new(NoSink), Duration::from_secs(5));
    Some(Card { runtime, store })
}

/// Each image's rows as `[x1, y1, x2, y2, score, class]` floats.
pub fn rows(answers: &[Answer]) -> Vec<Vec<f32>> {
    answers
        .iter()
        .map(|a| {
            a.detections()
                .expect("a detector's answer")
                .rows
                .iter()
                .flat_map(|r| {
                    [
                        r.bbox[0],
                        r.bbox[1],
                        r.bbox[2],
                        r.bbox[3],
                        r.score,
                        r.class as f32,
                    ]
                })
                .collect()
        })
        .collect()
}
