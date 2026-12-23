//! The OCR networks at FP32 replay captured graphs (card F3 of plan 12), and a replay answers the
//! bytes of the eager runner: for every shape and batch size the detector's maps and the
//! recogniser's probabilities equal the same program launched step by step on the same weights and
//! input, the recogniser's best-class read on the card is the first maximum of those probabilities,
//! loading captured one graph per shape and batch size, and a shape lowered on its first call
//! captures its own then and nothing after.
//!
//! Pending wave run: needs `--features kernels` (the `conv`, `yolo`, `clip`, `norm`, `gelu` and
//! `attn` areas built in the pinned builder image) and `CUDAKIT_REQUIRE_GPU=1`; without the switch
//! every test returns at once.
//! `CUDAKIT_REQUIRE_GPU=1 cargo test -p ppocr_rs --features kernels --test captured_gpu`

mod common;

use std::sync::Arc;
use std::time::Duration;

use common::{Golden, tiny_det, tiny_rec};
use cudakit::cudarc::driver::DevicePtr;
use gpu_nn::kernels::{NnRuntime, Options, open_runtime};
use gpu_nn::net::Program;
use gpu_nn::net::cuda::{Bound, DeviceSource, Runner, graphs_captured};
use gpu_nn::net::session::arena;
use gpu_runtime::weights::HostTensor;
use gpu_runtime::{
    CudaDevice, DeviceSelection, EvictingGovernor, ModelId, NoSink, PinnedPool, VramBudget,
    WeightStore,
};
use ppocr_rs::buckets::Shape;
use ppocr_rs::exec::DeviceSession;
use ppocr_rs::graph::{Lowered, lower_det, lower_rec};
use ppocr_rs::weights::build;

const MAX_BATCH: usize = 2;

struct Card {
    runtime: Arc<NnRuntime>,
    store: Arc<WeightStore<CudaDevice>>,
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
    let store = Arc::new(WeightStore::new(
        dev,
        gov,
        staging,
        Arc::new(NoSink),
        Duration::from_secs(5),
    ));
    let runtime = Arc::new(open_runtime(0, Options::default()).expect("the kernel runtime"));
    Card { runtime, store }
}

fn bits(rows: &[f32]) -> Vec<u32> {
    rows.iter().map(|v| v.to_bits()).collect()
}

/// The lowered program launched step by step on a runner of its own: the forward the FP32 session
/// ran before it captured graphs.
fn eager(
    card: &Card,
    lowered: &Lowered,
    host: &[Vec<f32>],
    batch: usize,
    input: &[u8],
) -> (Program, Vec<f32>) {
    let runner = Runner::load(&card.runtime)
        .expect("a runner")
        .with_transformer()
        .expect("the transformer areas")
        .with_clip()
        .expect("the clip area");
    let plan = arena(&lowered.program, batch).expect("a plan");
    let device_arena = runner.alloc_arena(plan.total_bytes).expect("an arena");
    let mut bound =
        Bound::new(&runner, &lowered.program, &plan, batch, &device_arena).expect("bound");
    let owner = ModelId::new("eager");
    let tensors: Vec<_> = lowered
        .weights
        .iter()
        .zip(host)
        .map(|(plan, values)| {
            card.store
                .load_host(
                    &owner,
                    &format!("{:?}", plan.source),
                    &HostTensor::f32(values),
                )
                .expect("a weight")
        })
        .collect();
    let buffers: Vec<_> = tensors.iter().map(|t| t.buffer()).collect();
    let mut staged = runner.alloc_input(input.len()).expect("an input");
    runner.upload_input(input, &mut staged).expect("an upload");
    bound.run(&runner, &staged, &buffers).expect("a run");
    (
        lowered.program.clone(),
        bound.read_output(&runner).expect("a read"),
    )
}

#[test]
#[ignore = "needs a card: scripts/test/gpu_device_tests.sh runs it"]
fn the_detector_replays_the_bytes_of_the_eager_run_at_every_shape_and_batch() {
    let card = card();
    let (_, spec, ckpt) = tiny_det();
    let golden = Golden::open("tiny_det");
    let shapes = [(64, 96), (32, 32)];
    let before = graphs_captured();
    let mut session = DeviceSession::det(
        &card.runtime,
        (&card.store, &ModelId::new("tiny_det")),
        (&spec, &ckpt, &shapes),
        MAX_BATCH,
    )
    .expect("a session");
    let at_load = graphs_captured();
    assert_eq!(
        (at_load - before) as usize,
        shapes.len() * MAX_BATCH,
        "one graph per shape and batch size"
    );
    assert_eq!(session.load_counts().graphs, shapes.len() * MAX_BATCH);
    for (case, hw) in [("a0", (64, 96)), ("b0", (32, 32))] {
        let (planes, _) = golden.input(case);
        let lowered = lower_det(&spec, hw).expect("a bucket");
        let host = build(&lowered.weights, &ckpt).expect("weights");
        let shape = Shape::det(hw.0, hw.1).expect("a bucket");
        for batch in 1..=MAX_BATCH {
            let input = planes.repeat(batch);
            let (_, want) = eager(&card, &lowered, &host, batch, &input);
            let got = session.run(shape, batch, &input).expect("a replay");
            assert_eq!(
                bits(&got),
                bits(&want),
                "{case}, batch {batch}: replay against the eager run"
            );
        }
    }
    assert_eq!(
        graphs_captured(),
        at_load,
        "traffic at held shapes captured nothing"
    );
}

#[test]
#[ignore = "needs a card: scripts/test/gpu_device_tests.sh runs it"]
fn the_recogniser_replays_the_bytes_of_the_eager_run_and_reads_its_best_classes_on_the_card() {
    let card = card();
    let (_, spec, ckpt) = tiny_rec();
    let golden = Golden::open("tiny_rec");
    let widths = [72, 75];
    let mut session = DeviceSession::rec(
        &card.runtime,
        (&card.store, &ModelId::new("tiny_rec")),
        (&spec, &ckpt, &widths),
        MAX_BATCH,
    )
    .expect("a session");
    assert_eq!(session.load_counts().graphs, widths.len() * MAX_BATCH);
    let at_load = graphs_captured();
    let runtime = open_runtime(0, Options::default()).expect("an upload runtime");
    let stream = runtime.stream();
    for (case, w) in [("a0", 72), ("b0", 75)] {
        let (planes, _) = golden.input(case);
        let lowered = lower_rec(&spec, w).expect("a bucket");
        let host = build(&lowered.weights, &ckpt).expect("weights");
        let shape = Shape::rec(w).expect("a bucket");
        let pad = spec.padded_classes();
        for batch in 1..=MAX_BATCH {
            let input = planes.repeat(batch);
            let (_, want) = eager(&card, &lowered, &host, batch, &input);
            let got = session.run(shape, batch, &input).expect("a replay");
            assert_eq!(
                bits(&got),
                bits(&want),
                "{case}, batch {batch}: replay against the eager run"
            );
            let on_card = stream.clone_htod(&input).expect("an upload");
            stream.synchronize().expect("the upload finished");
            let (addr, _held) = on_card.device_ptr(stream);
            let (classes, scores) = session
                .best_classes_from_device(shape, batch, &[DeviceSource::new(addr, input.len())])
                .expect("the best read");
            let (want_classes, want_scores) =
                ppocr_rs::decode::best_classes(&want, (spec.classes, pad));
            assert_eq!(classes, want_classes, "{case}, batch {batch}: best classes");
            assert_eq!(
                bits(&scores),
                bits(&want_scores),
                "{case}, batch {batch}: best scores"
            );
        }
    }
    assert_eq!(
        graphs_captured(),
        at_load,
        "traffic at held shapes captured nothing"
    );
}

#[test]
#[ignore = "needs a card: scripts/test/gpu_device_tests.sh runs it"]
fn a_shape_lowered_on_its_first_call_captures_its_own_graphs_then_and_none_after() {
    let card = card();
    let (_, spec, ckpt) = tiny_rec();
    let mut session = DeviceSession::rec(
        &card.runtime,
        (&card.store, &ModelId::new("tiny_rec_late")),
        (&spec, &ckpt, &[72]),
        MAX_BATCH,
    )
    .expect("a session");
    let held = session.load_counts();
    assert_eq!(held.graphs, MAX_BATCH);
    let late = Shape::rec(80).expect("a bucket");
    let planes = vec![0u8; 3 * 48 * 80];
    session.run(late, 1, &planes).expect("lowered on its call");
    let after = session.load_counts();
    assert_eq!(
        after.graphs,
        2 * MAX_BATCH,
        "the late shape captured one graph per batch size"
    );
    let captured = graphs_captured();
    session.run(late, 1, &planes).expect("a second call");
    assert_eq!(graphs_captured(), captured, "the second call captured none");
}
