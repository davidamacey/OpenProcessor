//! The PE image encoder, the plate reader and the MobileCLIP image tower at FP32 replay captured
//! graphs (card F3 of plan 12 and its MobileCLIP follow-up), and a replay answers the bytes of the
//! eager runner: for every bucket and batch size, the session's output equals the same program
//! launched step by step on the same weights and input; loading captured one graph per bucket and
//! batch size and traffic captured none.
//!
//! Pending wave run, on GPU 0 or 1: needs `--features kernels` (the `conv`, `yolo`, `norm`, `gelu`,
//! `attn` and `clip` areas built in the pinned builder image) and `CUDAKIT_REQUIRE_GPU=1`; without
//! the switch every test returns at once. One test thread: `graphs_captured` counts the whole
//! process, so a second test loading a session would move the count another test reads.
//! `CUDAKIT_REQUIRE_GPU=1 cargo test -p vit_rs --features kernels --test captured_gpu -- --test-threads=1`

mod cct_common;
mod common;

use std::sync::Arc;
use std::time::Duration;

use cct_common::{CROPS, cct_dir, golden, tiny_cct};
use common::{BUCKETS, Golden, fixture, image_tower, tiny, tiny_dir};
use gpu_nn::kernels::linear::Math;
use gpu_nn::kernels::{NnRuntime, Options, open_runtime};
use gpu_nn::net::cuda::{Bound, Runner, graphs_captured};
use gpu_nn::net::session::arena;
use gpu_nn::net::{Program, Step};
use gpu_runtime::weights::HostTensor;
use gpu_runtime::{
    CudaDevice, DeviceSelection, EvictingGovernor, ModelId, NoSink, PinnedPool, VramBudget,
    WeightStore,
};
use vit_rs::arch::{Stop, lower};
use vit_rs::cct::exec::{DeviceSession as Reader, ModelFiles as ReaderFiles};
use vit_rs::clip::{DeviceSession as ClipSession, build as build_clip};
use vit_rs::exec::{DeviceSession, ModelFiles, Precision};
use vit_rs::mobileclip::{self, Stop as ImageStop};

const MAX_BATCH: usize = 2;

struct Card {
    runtime: Arc<NnRuntime>,
    store: WeightStore<CudaDevice>,
}

fn card() -> Card {
    gpu_parity::inputs::require_gpu_switch();
    let selected = DeviceSelection::new(0).resolve_system().expect("card 0");
    let dev = Arc::new(CudaDevice::open(&selected).expect("the device"));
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
    let runtime = Arc::new(open_runtime(0, Options::default()).expect("the kernel runtime"));
    Card { runtime, store }
}

fn bits(rows: &[f32]) -> Vec<u32> {
    rows.iter().map(|v| v.to_bits()).collect()
}

/// `program` launched step by step on a runner of its own, products at `math`, `weights` named and
/// valued as the session loads them: the forward the session ran before it captured graphs.
fn eager(
    card: &Card,
    (program, weights): (&Program, &[(String, Vec<f32>)]),
    math: Math,
    batch: usize,
    input: &[u8],
) -> Vec<f32> {
    let mut runner = Runner::load(&card.runtime)
        .expect("a runner")
        .with_transformer_at(math)
        .expect("the transformer areas");
    if program
        .steps
        .iter()
        .any(|s| matches!(s, Step::ChannelScale(_)))
    {
        runner = runner.with_clip().expect("the clip area");
    }
    let plan = arena(program, batch).expect("a plan");
    let device_arena = runner.alloc_arena(plan.total_bytes).expect("an arena");
    let mut bound = Bound::new(&runner, program, &plan, batch, &device_arena).expect("bound");
    let owner = ModelId::new("eager");
    let tensors: Vec<_> = weights
        .iter()
        .map(|(name, values)| {
            card.store
                .load_host(&owner, name, &HostTensor::f32(values))
                .expect("a weight")
        })
        .collect();
    let buffers: Vec<_> = tensors.iter().map(|t| t.buffer()).collect();
    let mut staged = runner.alloc_input(input.len()).expect("an input");
    runner.upload_input(input, &mut staged).expect("an upload");
    bound.run(&runner, &staged, &buffers).expect("a run");
    bound.read_output(&runner).expect("a read")
}

fn pe_replays_the_eager_bytes(math: Math) {
    let card = card();
    assert!(
        !(math == Math::Tf32 && card.runtime.gpu().compute_capability().major < 8),
        "missing input: TF32 needs compute capability 8.0"
    );
    let (manifest, spec, ckpt) = tiny();
    let g = Golden::read();
    let before = graphs_captured();
    let mut device = DeviceSession::with_precision(
        &card.runtime,
        (&card.store, &ModelId::new("tiny_pe")),
        ModelFiles {
            folder: &tiny_dir(),
            manifest: &manifest,
            spec: &spec,
        },
        MAX_BATCH,
        (Precision::Fp32, math),
    )
    .expect("a device session");
    assert_eq!(
        device.load_counts().graphs,
        BUCKETS.len() * MAX_BATCH,
        "one graph per bucket and batch size"
    );
    let at_load = graphs_captured();
    assert_eq!(
        at_load - before,
        (BUCKETS.len() * MAX_BATCH) as u64,
        "the load captured them"
    );
    for size in BUCKETS {
        let one = lower(&spec, (size, size), Stop::Embedding).expect("lowers");
        let host = vit_rs::weights::build(&one.weights, &ckpt, &spec, one.bucket).expect("weights");
        let named: Vec<(String, Vec<f32>)> = one
            .weights
            .iter()
            .zip(host)
            .map(|(plan, values)| (format!("{:?}@{size}", plan.source), values))
            .collect();
        let images: Vec<Vec<u8>> = (0..MAX_BATCH)
            .map(|k| g.u8s(&format!("s{size}/{k}/image")))
            .collect();
        for batch in 1..=MAX_BATCH {
            let input = images[..batch].concat();
            let want = eager(&card, (&one.program, &named), math, batch, &input);
            let got = device.run((size, size), batch, &input).expect("a replay");
            assert_eq!(
                bits(&got),
                bits(&want),
                "{size} px, batch {batch}, {math:?}: replay against the eager run"
            );
        }
    }
    assert_eq!(
        graphs_captured(),
        at_load,
        "traffic captured nothing after the load"
    );
}

#[test]
#[ignore = "needs a card: scripts/test/gpu_device_tests.sh runs it"]
fn the_pe_encoder_replays_the_bytes_of_the_eager_fp32_run() {
    pe_replays_the_eager_bytes(Math::Fp32);
}

#[test]
#[ignore = "needs a card: scripts/test/gpu_device_tests.sh runs it"]
fn the_pe_encoder_replays_the_bytes_of_the_eager_tf32_run() {
    pe_replays_the_eager_bytes(Math::Tf32);
}

#[test]
#[ignore = "needs a card: scripts/test/gpu_device_tests.sh runs it"]
fn the_plate_reader_replays_the_bytes_of_the_eager_fp32_run() {
    let card = card();
    let (manifest, spec, ckpt) = tiny_cct();
    let g = golden();
    let mut device = Reader::with_precision(
        &card.runtime,
        (&card.store, &ModelId::new("tiny_cct")),
        ReaderFiles {
            folder: &cct_dir(),
            manifest: &manifest,
            spec: &spec,
        },
        (MAX_BATCH, Precision::Fp32),
    )
    .expect("a device session");
    assert_eq!(
        device.load_counts().graphs,
        MAX_BATCH,
        "one graph per batch size"
    );
    let at_load = graphs_captured();
    let lowered = vit_rs::cct::lower(&spec, vit_rs::cct::Stop::Logits).expect("lowers");
    let host = vit_rs::cct::weights::build(&lowered.weights, &ckpt, &spec).expect("weights");
    let named: Vec<(String, Vec<f32>)> = lowered
        .weights
        .iter()
        .zip(host)
        .map(|(plan, values)| (format!("{:?}", plan.source), values))
        .collect();
    let crops: Vec<Vec<u8>> = CROPS
        .iter()
        .take(MAX_BATCH)
        .map(|name| g.u8s(&format!("{name}/image")))
        .collect();
    for batch in 1..=MAX_BATCH {
        let input = crops[..batch].concat();
        let want = eager(&card, (&lowered.program, &named), Math::Fp32, batch, &input);
        let got = device.run(batch, &input).expect("a replay");
        assert_eq!(
            bits(&got),
            bits(&want),
            "batch {batch}: replay against the eager run"
        );
    }
    assert_eq!(
        graphs_captured(),
        at_load,
        "traffic captured nothing after the load"
    );
}

#[test]
#[ignore = "needs a card: scripts/test/gpu_device_tests.sh runs it"]
fn the_mobileclip_image_tower_replays_the_bytes_of_the_eager_fp32_run() {
    let card = card();
    let (manifest, spec, ckpt) = image_tower();
    let folder = fixture("tiny_mci");
    let g = Golden::open(&folder);
    let before = graphs_captured();
    let mut device = ClipSession::image_with_precision(
        &card.runtime,
        (&card.store, &ModelId::new("tiny_mci")),
        ModelFiles {
            folder: &folder,
            manifest: &manifest,
            spec: &spec,
        },
        (MAX_BATCH, Precision::Fp32),
    )
    .expect("a device session");
    assert_eq!(device.precision(), Precision::Fp32);
    assert_eq!(
        device.load_counts().graphs,
        MAX_BATCH,
        "one graph per batch size"
    );
    let at_load = graphs_captured();
    assert_eq!(at_load - before, MAX_BATCH as u64, "the load captured them");
    let lowered = mobileclip::lower(&spec, &manifest, &ImageStop::Embedding).expect("lowers");
    let host = build_clip(&lowered.weights, &ckpt).expect("weights");
    let named: Vec<(String, Vec<f32>)> = lowered
        .weights
        .iter()
        .zip(host)
        .map(|(plan, values)| (format!("{:?}", plan.source), values))
        .collect();
    let images: Vec<Vec<u8>> = ["img0", "img1"]
        .iter()
        .map(|i| g.u8s(&format!("{i}.pixels")))
        .collect();
    for batch in 1..=MAX_BATCH {
        let input = images[..batch].concat();
        let want = eager(&card, (&lowered.program, &named), Math::Fp32, batch, &input);
        let got = device.run_image(batch, &input).expect("a replay");
        assert_eq!(
            bits(&got),
            bits(&want),
            "batch {batch}: replay against the eager run"
        );
    }
    assert_eq!(
        graphs_captured(),
        at_load,
        "traffic captured nothing after the load"
    );
}

#[test]
#[ignore = "needs a card: scripts/test/gpu_device_tests.sh runs it"]
fn the_mobileclip_image_tower_captures_one_graph_per_batch_size_at_fp16() {
    let card = card();
    assert!(
        !(card.runtime.gpu().compute_capability().major < 8),
        "missing input: FP16 sessions need compute capability 8.0"
    );
    let (manifest, spec, _) = image_tower();
    let folder = fixture("tiny_mci");
    let g = Golden::open(&folder);
    let mut device = ClipSession::image_with_precision(
        &card.runtime,
        (&card.store, &ModelId::new("tiny_mci_fp16")),
        ModelFiles {
            folder: &folder,
            manifest: &manifest,
            spec: &spec,
        },
        (MAX_BATCH, Precision::Fp16),
    )
    .expect("a device session");
    assert_eq!(device.load_counts().graphs, MAX_BATCH);
    let input = g.u8s("img0.pixels");
    let rows = device.run_image(1, &input).expect("a replay");
    assert!(rows.iter().all(|v| v.is_finite()), "finite embeddings");
}
