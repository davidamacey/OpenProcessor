//! A converted real MobileCLIP image tower or CLIP-style text tower (MobileCLIP or PE text) on a card;
//! the embeddings are written for `scripts/native_parity/real_compare.py` to judge against ONNX Runtime.
//! Not a pass/fail test: it is `#[ignore]`d and fails ("not run: missing input ...") unless `OP_REAL_MODEL_DIR`, `OP_REAL_KIND` (`image`, `text`),
//! `OP_REAL_INPUT` (an image tower: `n * 3 * side * side` bytes with `OP_REAL_SIDE`; a text tower:
//! little-endian `i32` ids, `n * OP_REAL_LEN` of them), `OP_REAL_OUT` and `CUDAKIT_REQUIRE_GPU=1` are set.
//!
//! Files written: `<out>.f32` (batches of 8) and `<out>.b1.f32` (every row alone).

mod common;

use std::sync::Arc;
use std::time::Duration;

use gpu_nn::kernels::{NnRuntime, Options, open_runtime};
use gpu_runtime::{
    CudaDevice, DeviceSelection, EvictingGovernor, ModelId, NoSink, PinnedPool, VramBudget,
    WeightStore,
};
use vit_rs::clip::DeviceSession;
use vit_rs::exec::ModelFiles;
use vit_rs::manifest::Manifest;
use vit_rs::mobileclip::MciSpec;
use vit_rs::text::TextSpec;

const BATCH: usize = 8;

type Card = (Arc<NnRuntime>, WeightStore<CudaDevice>);

fn write(path: &str, values: &[f32]) {
    let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    std::fs::write(path, bytes).expect("an output file");
    eprintln!("wrote {path} ({} values)", values.len());
}

/// The kernel runtime and a weight store on card 0, with half of its memory as the budget.
fn card() -> Card {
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
    (runtime, store)
}

/// Every image in batches of 8, then every image alone.
fn image_run(
    (runtime, store): &Card,
    dir: &std::path::Path,
    (side, bytes): (usize, &[u8]),
) -> (Vec<f32>, Vec<f32>) {
    let manifest = Manifest::read(dir).expect("model.json");
    let spec = MciSpec::from_manifest(&manifest).expect("the architecture");
    let mut session = DeviceSession::image(
        runtime,
        (store, &ModelId::new("real_clip")),
        ModelFiles {
            folder: dir,
            manifest: &manifest,
            spec: &spec,
        },
        BATCH,
    )
    .expect("a device session");
    let pixels = 3 * side * side;
    assert_eq!(bytes.len() % pixels, 0, "whole images");
    let mut together = Vec::new();
    for chunk in bytes.chunks(BATCH * pixels) {
        together.extend(
            session
                .run_image(chunk.len() / pixels, chunk)
                .expect("a batch"),
        );
    }
    let mut alone = Vec::new();
    for image in bytes.chunks(pixels) {
        alone.extend(session.run_image(1, image).expect("one image"));
    }
    (together, alone)
}

/// Every row of ids in batches of 8, then every row alone.
fn text_run(
    (runtime, store): &Card,
    dir: &std::path::Path,
    (len, bytes): (usize, &[u8]),
) -> (Vec<f32>, Vec<f32>) {
    let manifest = Manifest::read(dir).expect("model.json");
    let spec = TextSpec::from_manifest(&manifest).expect("the architecture");
    let mut session = DeviceSession::text(
        runtime,
        (store, &ModelId::new("real_clip")),
        (
            ModelFiles {
                folder: dir,
                manifest: &manifest,
                spec: &spec,
            },
            len,
        ),
        BATCH,
    )
    .expect("a device session");
    let ids: Vec<i32> = bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| i32::from_le_bytes(*b))
        .collect();
    assert_eq!(ids.len() % len, 0, "whole rows");
    let mut together = Vec::new();
    for chunk in ids.chunks(BATCH * len) {
        together.extend(session.run_text(chunk.len() / len, chunk).expect("a batch"));
    }
    let mut alone = Vec::new();
    for row in ids.chunks(len) {
        alone.extend(session.run_text(1, row).expect("one row"));
    }
    (together, alone)
}

#[test]
#[ignore = "writer: judged by scripts/native_parity/real_compare.py (tier native-parity-real)"]
fn a_real_clip_tower_on_the_card_writes_its_embeddings() {
    let (dir, kind, input, out) = (
        gpu_parity::inputs::required(
            "OP_REAL_MODEL_DIR",
            "a converted model folder (model.json and model.safetensors)",
        ),
        gpu_parity::inputs::required(
            "OP_REAL_KIND",
            "the kind of the model (scrfd, arcface, facemesh, blendshape, det, rec, image or text)",
        ),
        gpu_parity::inputs::required(
            "OP_REAL_INPUT",
            "a file of planar uint8 inputs for the model",
        ),
        gpu_parity::inputs::required("OP_REAL_OUT", "the prefix of the output files to write"),
    );
    gpu_parity::inputs::require_gpu_switch();
    let dir = std::path::PathBuf::from(dir);
    let bytes = std::fs::read(input).expect("the input file");
    let number = |k: &str| -> usize {
        gpu_parity::inputs::required(k, "a size of the model input")
            .parse()
            .expect("a number")
    };
    let (together, alone) = if kind == "image" {
        image_run(&card(), &dir, (number("OP_REAL_SIDE"), &bytes))
    } else {
        text_run(&card(), &dir, (number("OP_REAL_LEN"), &bytes))
    };
    write(&format!("{out}.f32"), &together);
    write(&format!("{out}.b1.f32"), &alone);
    eprintln!(
        "batch of {BATCH} and alone identical: {}",
        together == alone
    );
}
