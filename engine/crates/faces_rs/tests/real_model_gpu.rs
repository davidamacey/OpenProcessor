//! A converted real SCRFD or ArcFace folder on the card over a file of planar `uint8` inputs; the
//! outputs are written for the parity gate to judge against ONNX Runtime off the card. Not a
//! pass/fail test: it skips unless `OP_REAL_KIND` (`scrfd` or `arcface`), `OP_REAL_MODEL_DIR`,
//! `OP_REAL_INPUT` (`n * 3 * h * w` bytes), `OP_REAL_HW` (`HxW`), `OP_REAL_OUT` and
//! `CUDAKIT_REQUIRE_GPU=1` are set.
//!
//! Files written: `<out>.b8.f32` (batch of 8 per run: SCRFD per image and level `scores`, `boxes`,
//! `points`; ArcFace the embeddings) and `<out>.b1.f32` (every image alone, for batch invariance).

mod common;

use std::sync::Arc;
use std::time::Duration;

use faces_rs::arcface::{self, ArcfaceSpec};
use faces_rs::exec::DeviceSession;
use faces_rs::manifest::Manifest;
use faces_rs::scrfd::{self, Heads, ScrfdSpec};
use faces_rs::weights::{self, Checkpoint};
use gpu_nn::kernels::{NnRuntime, Options};
use gpu_runtime::{
    CudaDevice, DeviceSelection, EvictingGovernor, ModelId, NoSink, PinnedPool, VramBudget,
    WeightStore,
};

fn write(path: String, values: &[f32]) {
    let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    std::fs::write(&path, bytes).expect("an output file");
    eprintln!("wrote {path} ({} values)", values.len());
}

#[test]
fn a_real_face_model_on_the_card_writes_its_outputs() {
    let var = |k: &str| std::env::var(k).ok();
    let (Some(kind), Some(dir), Some(input), Some(hw), Some(out)) = (
        var("OP_REAL_KIND"),
        var("OP_REAL_MODEL_DIR"),
        var("OP_REAL_INPUT"),
        var("OP_REAL_HW"),
        var("OP_REAL_OUT"),
    ) else {
        eprintln!(
            "skipping: set OP_REAL_KIND, OP_REAL_MODEL_DIR, OP_REAL_INPUT, OP_REAL_HW, OP_REAL_OUT"
        );
        return;
    };
    if var("CUDAKIT_REQUIRE_GPU").is_none_or(|v| v != "1") {
        eprintln!("skipping: set CUDAKIT_REQUIRE_GPU=1 to run GPU tests");
        return;
    }
    let (h, w) = hw.split_once('x').expect("HxW");
    let hw: (usize, usize) = (h.parse().expect("h"), w.parse().expect("w"));
    let dir = std::path::PathBuf::from(dir);
    let manifest = Manifest::read(&dir).expect("model.json");
    let bytes = std::fs::read(input).expect("the input file");
    let pixels = 3 * hw.0 * hw.1;
    let n = bytes.len() / pixels;
    assert_eq!(bytes.len(), n * pixels, "whole images");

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
    let store = WeightStore::new(dev, gov, staging, Arc::new(NoSink), Duration::from_secs(60));
    let batch = 8usize;
    let lowered_and_ckpt = |kind: &str| -> (faces_rs::Lowered, Checkpoint, Option<ScrfdSpec>) {
        if kind == "scrfd" {
            let spec = ScrfdSpec::from_manifest(&manifest).expect("spec");
            let ckpt = weights::read(&dir, &manifest, &spec.tensors()).expect("weights");
            (scrfd::lower(&spec, hw).expect("lowers"), ckpt, Some(spec))
        } else {
            let spec = ArcfaceSpec::from_manifest(&manifest).expect("spec");
            let ckpt = weights::read(&dir, &manifest, &spec.tensors()).expect("weights");
            (arcface::lower(&spec, hw).expect("lowers"), ckpt, None)
        }
    };
    let (lowered, ckpt, scrfd_spec) = lowered_and_ckpt(&kind);
    let mut session = DeviceSession::new(
        &runtime,
        (&store, &ModelId::new("real_face")),
        (lowered, &ckpt),
        batch,
    )
    .expect("a device session");
    let flatten = |rows: &[f32], b: usize| -> Vec<f32> {
        match &scrfd_spec {
            None => rows.to_vec(),
            Some(spec) => Heads::split(spec, hw, rows, b)
                .iter()
                .flat_map(|image| {
                    image.levels.iter().flat_map(|l| {
                        l.scores
                            .iter()
                            .chain(&l.boxes)
                            .chain(&l.points)
                            .copied()
                            .collect::<Vec<_>>()
                    })
                })
                .collect(),
        }
    };
    let mut all = Vec::new();
    for chunk in bytes.chunks(batch * pixels) {
        let b = chunk.len() / pixels;
        all.extend(flatten(&session.run(b, chunk).expect("a batch"), b));
    }
    write(format!("{out}.b8.f32"), &all);
    let mut alone = Vec::new();
    for image in bytes.chunks(pixels) {
        alone.extend(flatten(&session.run(1, image).expect("one image"), 1));
    }
    write(format!("{out}.b1.f32"), &alone);
    eprintln!(
        "{kind}: {n} images, batch 8 and alone identical: {}",
        all == alone
    );
}
