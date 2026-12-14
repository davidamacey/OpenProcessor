//! The card of the benches that time a real model: the kernel runtime of card 0 and a weight store on the same
//! context, with half of the card's memory as the budget. Shared by `ppocr_rs`'s and `vit_rs`'s benches
//! (`#[path]`), so the setup is written once.

use std::sync::Arc;
use std::time::Duration;

use gpu_nn::kernels::{NnRuntime, Options};
use gpu_runtime::{
    CudaDevice, DeviceSelection, EvictingGovernor, NoSink, PinnedPool, VramBudget, WeightStore,
};

/// The runtime and the store; a failure unless `CUDAKIT_REQUIRE_GPU=1`.
pub fn card() -> (Arc<NnRuntime>, WeightStore<CudaDevice>) {
    gpu_parity::inputs::require_gpu_switch();
    let selected = DeviceSelection::new(0).resolve_system().expect("card 0");
    let runtime = Arc::new(NnRuntime::open(0, Options::default()).expect("the kernel runtime"));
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
    let store = WeightStore::new(
        dev,
        gov,
        staging,
        Arc::new(NoSink),
        Duration::from_secs(120),
    );
    (runtime, store)
}
