//! A converted real PE folder on the card over files of planar `uint8` images, one file per
//! bucket; the embeddings are written for the parity gate to judge against ONNX Runtime off the
//! card. Not a pass/fail test: it skips unless `OP_REAL_MODEL_DIR`, `OP_REAL_INPUTS` (a comma
//! list of `<side>:<file>`, each `n * 3 * side * side` bytes), `OP_REAL_OUT` and
//! `CUDAKIT_REQUIRE_GPU=1` are set; `OP_REAL_MATH` (`fp32`, the default, or `tf32`) picks the
//! precision of the linear layers.
//!
//! Files written per bucket: `<out>.<side>.b2.f32` (batches of 2) and `<out>.<side>.b1.f32`
//! (every image alone, for batch invariance).

use std::sync::Arc;
use std::time::Duration;

use gpu_nn::kernels::linear::Math;
use gpu_nn::kernels::{Options, open_runtime};
use gpu_runtime::{
    CudaDevice, DeviceSelection, EvictingGovernor, ModelId, NoSink, PinnedPool, VramBudget,
    WeightStore,
};
use vit_rs::arch::PeSpec;
use vit_rs::exec::{DeviceSession, ModelFiles};
use vit_rs::manifest::Manifest;

fn write(path: String, values: &[f32]) {
    let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    std::fs::write(&path, bytes).expect("an output file");
    eprintln!("wrote {path} ({} values)", values.len());
}

#[test]
fn a_real_pe_model_on_the_card_writes_its_embeddings() {
    let var = |k: &str| std::env::var(k).ok();
    let (Some(dir), Some(inputs), Some(out)) = (
        var("OP_REAL_MODEL_DIR"),
        var("OP_REAL_INPUTS"),
        var("OP_REAL_OUT"),
    ) else {
        eprintln!("skipping: set OP_REAL_MODEL_DIR, OP_REAL_INPUTS, OP_REAL_OUT");
        return;
    };
    if var("CUDAKIT_REQUIRE_GPU").is_none_or(|v| v != "1") {
        eprintln!("skipping: set CUDAKIT_REQUIRE_GPU=1 to run GPU tests");
        return;
    }
    let dir = std::path::PathBuf::from(dir);
    let manifest = Manifest::read(&dir).expect("model.json");
    let spec = PeSpec::from_manifest(&manifest).expect("the architecture");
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
    let math = match var("OP_REAL_MATH").as_deref() {
        None | Some("fp32") => Math::Fp32,
        Some("tf32") => Math::Tf32,
        Some(other) => panic!("OP_REAL_MATH={other}: fp32 or tf32"),
    };
    let mut session = DeviceSession::new(
        &runtime,
        (&store, &ModelId::new("real_pe")),
        ModelFiles {
            folder: &dir,
            manifest: &manifest,
            spec: &spec,
        },
        2,
        math,
    )
    .expect("a device session");
    for item in inputs.split(',') {
        let (side, file) = item.split_once(':').expect("<side>:<file>");
        let side: usize = side.parse().expect("a side");
        let bytes = std::fs::read(file).expect("an input file");
        let pixels = 3 * side * side;
        let mut together = Vec::new();
        for chunk in bytes.chunks(2 * pixels) {
            together.extend(
                session
                    .run((side, side), chunk.len() / pixels, chunk)
                    .expect("a batch"),
            );
        }
        write(format!("{out}.{side}.b2.f32"), &together);
        let mut alone = Vec::new();
        for image in bytes.chunks(pixels) {
            alone.extend(session.run((side, side), 1, image).expect("one image"));
        }
        write(format!("{out}.{side}.b1.f32"), &alone);
        eprintln!("{side}: batch 2 and alone identical: {}", together == alone);
    }
}
