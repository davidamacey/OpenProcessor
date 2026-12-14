//! A converted real plate reader (`cct`) on a card over planar `uint8` crops; the logits are written for
//! `scripts/native_parity/real_compare.py` to judge against ONNX Runtime. Not a pass/fail test: it is
//! `#[ignore]`d and fails ("not run: missing input ...") unless `OP_REAL_MODEL_DIR`, `OP_REAL_INPUT`
//! (`n * 3 * 64 * 128` bytes), `OP_REAL_OUT` and `CUDAKIT_REQUIRE_GPU=1` are set.
//!
//! Files written: `<out>.f32` (logits `[n][slots][classes]`, batches of 8) and `<out>.b1.f32` (alone).

mod common;

use std::sync::Arc;
use std::time::Duration;

use gpu_nn::kernels::{Options, open_runtime};
use gpu_runtime::{
    CudaDevice, DeviceSelection, EvictingGovernor, ModelId, NoSink, PinnedPool, VramBudget,
    WeightStore,
};
use vit_rs::cct::CctSpec;
use vit_rs::cct::exec::DeviceSession;
use vit_rs::exec::ModelFiles;
use vit_rs::manifest::Manifest;

const BATCH: usize = 8;

fn write(path: &str, values: &[f32]) {
    let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    std::fs::write(path, bytes).expect("an output file");
    eprintln!("wrote {path} ({} values)", values.len());
}

#[test]
#[ignore = "writer: judged by scripts/native_parity/real_compare.py (tier native-parity-real)"]
fn a_real_plate_reader_on_the_card_writes_its_logits() {
    let (dir, input, out) = (
        gpu_parity::inputs::required(
            "OP_REAL_MODEL_DIR",
            "a converted model folder (model.json and model.safetensors)",
        ),
        gpu_parity::inputs::required(
            "OP_REAL_INPUT",
            "a file of planar uint8 inputs for the model",
        ),
        gpu_parity::inputs::required("OP_REAL_OUT", "the prefix of the output files to write"),
    );
    gpu_parity::inputs::require_gpu_switch();
    let dir = std::path::PathBuf::from(dir);
    let manifest = Manifest::read(&dir).expect("model.json");
    let spec = CctSpec::from_manifest(&manifest).expect("the architecture");
    let bytes = std::fs::read(input).expect("the input file");
    let pixels = 3 * spec.input_height * spec.input_width;
    assert_eq!(bytes.len() % pixels, 0, "whole crops");

    let selected = DeviceSelection::new(0).resolve_system().expect("card 0");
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
    let store = WeightStore::new(
        dev,
        gov,
        staging,
        Arc::new(NoSink),
        Duration::from_secs(120),
    );
    let mut session = DeviceSession::new(
        &runtime,
        (&store, &ModelId::new("real_plate")),
        ModelFiles {
            folder: &dir,
            manifest: &manifest,
            spec: &spec,
        },
        BATCH,
    )
    .expect("a device session");
    let mut together = Vec::new();
    for chunk in bytes.chunks(BATCH * pixels) {
        together.extend(session.run(chunk.len() / pixels, chunk).expect("a batch"));
    }
    let mut alone = Vec::new();
    for crop in bytes.chunks(pixels) {
        alone.extend(session.run(1, crop).expect("one crop"));
    }
    write(&format!("{out}.f32"), &together);
    write(&format!("{out}.b1.f32"), &alone);
    eprintln!(
        "batch of {BATCH} and alone identical: {}",
        together == alone
    );
}
