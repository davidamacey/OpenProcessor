//! Which batch sizes of a session run an eager pass before their graph is captured (plan 16, lane
//! V1). A size needs one when its plan prepares cuBLASLt products (a linear layer: the plan cache
//! cannot be filled during a capture) or when it launches a kernel no earlier size of the load
//! launched (the driver may load a kernel's code on its first launch, and the CUDA guide does not
//! say a launch under capture is exempt). A program of convolutions only launches the same kernels at
//! every size but where the tile choice changes, so the passes are one per distinct kernel set, not
//! one per size.
//!
//! The rule runs on any machine. The device legs are pending a wave run on a card: they need
//! `--features kernels` with the `convmma`, `conv`, `norm`, `gelu` and `attn` areas built, a card of
//! compute capability 8.0 or newer and `CUDAKIT_REQUIRE_GPU=1`; without the switch they return at once.
//! `CUDAKIT_REQUIRE_GPU=1 cargo test -p gpu_nn --features kernels --test capture_passes`

#[expect(
    dead_code,
    reason = "the helpers of the shared module serve the other tests"
)]
#[path = "common/mod.rs"]
mod common;
mod seq_programs;

use std::sync::Arc;
use std::time::Duration;

use gpu_nn::kernels::convmma::Tile;
use gpu_nn::kernels::linear::Math;
use gpu_nn::kernels::{NnRuntime, Options};
use gpu_nn::net::cuda::{
    Bound, EagerRule, LaunchPlan, Model, PrecisionSessions, Runner, TileChoice, launches,
    launches_fp16,
};
use gpu_nn::net::fp16::{Fp16Program, Precision};
use gpu_nn::net::half::{Stored, for_program};
use gpu_nn::net::session::{arena, arena_fp16};
use gpu_nn::net::tune::{Tiles, TuneTable};
use gpu_nn::net::{
    BufferId, Conv, FirstConv, Program, ProgramInput, Step, WeightId, heads::Softmax,
};
use gpu_nn::shape::Activation;
use gpu_runtime::weights::HostTensor;
use gpu_runtime::{
    CudaDevice, DeviceSelection, EvictingGovernor, ModelId, NoSink, PinnedPool, VramBudget,
    WeightStore,
};
use seq_programs::{attention, block, conv, desc, weight, whole};

/// Spans the three tile buckets of the tuning table (1, 2 to 8, 9 and more).
const MAX_BATCH: usize = 10;

/// First layer 3 -> 8, dense 8 -> 16, dense 16 -> 8 and a softmax over an 8 x 8 map: no linear
/// layer, so a program of the detectors' kind.
fn convolutions_only() -> Program {
    Program {
        buffers: vec![desc(64, 8), desc(64, 16), desc(64, 8), desc(64, 8)],
        weights: vec![
            weight(64),
            weight(8),
            weight(128),
            weight(16),
            weight(128),
            weight(8),
        ],
        steps: vec![
            Step::First(FirstConv {
                dst: whole(0, 8),
                weight: WeightId(0),
                bias: WeightId(1),
                wc: 8,
                k: 1,
                stride: 1,
                pad: 0,
                act: Activation::Silu,
                centred: false,
                in_hw: (8, 8),
            }),
            conv(whole(0, 8), whole(1, 16), 2, (8, 8), Activation::Silu),
            conv(whole(1, 16), whole(2, 8), 4, (8, 8), Activation::None),
            Step::Softmax(Softmax {
                src: whole(2, 8),
                dst: whole(3, 8),
                rows: 64,
            }),
        ],
        input: ProgramInput::Planes { hw: (8, 8) },
        output: BufferId(3),
    }
}

/// A tuning that changes tile with the bucket of the batch, as a measured table does.
struct ByBucket;

impl TileChoice for ByBucket {
    fn conv(&self, _: &Conv, batch: usize) -> Tile {
        match batch {
            1 => Tile::T32x32,
            2..=8 => Tile::T64x64W8,
            _ => Tile::T128x128,
        }
    }
}

fn plans32(program: &Program, sizes: usize) -> Vec<LaunchPlan> {
    (1..=sizes)
        .map(|b| launches(program, &arena(program, b).expect("an arena"), b).expect("lowers"))
        .collect()
}

fn plans16(program: &Program, sizes: usize, tiles: &dyn TileChoice) -> Vec<LaunchPlan> {
    let fp = Fp16Program::new(program).expect("an FP16 form");
    (1..=sizes)
        .map(|b| {
            let at = arena_fp16(&fp, b).expect("an arena");
            launches_fp16(&fp, &at, b, tiles).expect("lowers")
        })
        .collect()
}

/// The sizes (1-based) the rule asks an eager pass for, over the plans in size order.
fn passes(plans: &[LaunchPlan]) -> Vec<usize> {
    let mut rule = EagerRule::default();
    plans
        .iter()
        .enumerate()
        .filter_map(|(i, plan)| rule.needs_eager(plan).then_some(i + 1))
        .collect()
}

// not a device test: the pass counts are planned on the host from the lowered programs
#[test]
fn convolutions_at_fp32_need_one_pass_for_every_size() {
    assert_eq!(passes(&plans32(&convolutions_only(), MAX_BATCH)), [1]);
}

// not a device test: the pass counts are planned on the host from the lowered programs
#[test]
fn convolutions_at_fp16_need_one_pass_per_distinct_kernel_set_not_per_size() {
    let plans = plans16(&convolutions_only(), MAX_BATCH, &ByBucket);
    // Sizes 1, 2 and 9 are the first of a bucket: each launches a tile no earlier size did.
    assert_eq!(passes(&plans), [1, 2, 9]);
}

// not a device test: the pass counts are planned on the host from the lowered programs
#[test]
fn a_kernel_first_launched_at_a_later_size_gets_its_own_pass() {
    // The tile changes at size 5 only: sizes 2 to 4 launch what size 1 did.
    struct FromFive;
    impl TileChoice for FromFive {
        fn conv(&self, _: &Conv, batch: usize) -> Tile {
            if batch < 5 {
                Tile::T64x64W8
            } else {
                Tile::T128x128
            }
        }
    }
    assert_eq!(passes(&plans16(&convolutions_only(), 6, &FromFive)), [1, 5]);
}

// not a device test: the pass counts are planned on the host from the lowered programs
#[test]
fn a_program_with_a_linear_layer_keeps_one_pass_per_size() {
    for program in [attention(), block()] {
        assert_eq!(
            passes(&plans32(&program, 4)),
            [1, 2, 3, 4],
            "the cuBLASLt plan cache is filled by an eager run of each size"
        );
    }
    assert_eq!(
        passes(&plans16(&attention(), 4, &ByBucket)),
        [1, 2, 3, 4],
        "FP16 linear layers prepare their products too"
    );
}

// not a device test: the pass counts are planned on the host from the lowered programs
#[test]
fn every_op_of_the_programs_names_its_kernels_unless_it_is_a_cublaslt_product() {
    let mut checked = 0;
    for plan in plans32(&attention(), 2)
        .into_iter()
        .chain(plans32(&block(), 2))
        .chain(plans32(&convolutions_only(), 2))
        .chain(plans16(&attention(), 2, &ByBucket))
        .chain(plans16(&convolutions_only(), 2, &ByBucket))
    {
        for op in &plan.ops {
            assert!(
                op.needs_linear() || !op.entries().is_empty(),
                "{op:?} launches kernels the rule would not see"
            );
            checked += 1;
        }
    }
    assert!(checked > 50, "{checked} ops checked");
}

// ---- the device legs ----

struct Card {
    store: WeightStore<CudaDevice>,
}

fn card() -> Card {
    gpu_parity::inputs::require_gpu_switch();
    let selected = DeviceSelection::new(0).resolve_system().expect("card 0");
    let runtime = Arc::new(NnRuntime::open(0, Options::default()).expect("the kernel runtime"));
    assert!(
        runtime.gpu().compute_capability().major >= 8,
        "missing input: the FP16 path needs compute capability 8.0"
    );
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
    Card { store }
}

fn weights(program: &Program) -> Vec<Vec<f32>> {
    program
        .weights
        .iter()
        .enumerate()
        .map(|(i, w)| common::values(w.len, 3000 + i as u32, -0.5, 0.5))
        .collect()
}

fn labels(program: &Program, name: &str) -> Vec<String> {
    (0..program.weights.len())
        .map(|i| format!("{name}_{i}"))
        .collect()
}

fn images(program: &Program, n: usize) -> Vec<u8> {
    let ProgramInput::Planes { hw } = program.input else {
        panic!("planes")
    };
    common::values(n * 3 * hw.0 * hw.1, 91, 0.0, 255.0)
        .iter()
        .map(|v| *v as u8)
        .collect()
}

fn bits(rows: &[f32]) -> Vec<u32> {
    rows.iter().map(|v| v.to_bits()).collect()
}

fn open(card: &Card, program: &Program, name: &str, fp16: bool) -> PrecisionSessions {
    let labels = labels(program, name);
    let runtime = Arc::new(NnRuntime::open(0, Options::default()).expect("a runtime per session"));
    PrecisionSessions::load(
        &runtime,
        (&card.store, &ModelId::new(name)),
        Model {
            program,
            labels: labels.iter().map(String::as_str).collect(),
            weights: weights(program),
        },
        (MAX_BATCH, fp16, &Tiles(&TuneTable::new())),
    )
    .expect("a session")
}

/// The forward of `program` at `batch` images launched step by step, with no graph: what a size's
/// eager pass computes. `fp16` runs the tensor-core form with the weights converted as a session does.
fn eager(
    card: &Card,
    program: &Program,
    name: &str,
    fp16: bool,
    batch: usize,
    input: &[u8],
) -> Vec<f32> {
    let runtime = Arc::new(NnRuntime::open(0, Options::default()).expect("an eager runtime"));
    let owner = ModelId::new(name);
    let labels = labels(program, name);
    let names: Vec<&str> = labels.iter().map(String::as_str).collect();
    let mut runner = Runner::load(&runtime).expect("a runner");
    let (plan, tensors);
    if fp16 {
        runner = runner.with_convmma().expect("the convmma area");
        let fp = Fp16Program::new(program).expect("an FP16 form");
        let at = arena_fp16(&fp, batch).expect("an arena");
        plan = (
            launches_fp16(&fp, &at, batch, &Tiles(&TuneTable::new())).expect("lowers"),
            at.total_bytes,
        );
        tensors = for_program(&fp, &names, weights(program))
            .expect("weights")
            .into_iter()
            .zip(&names)
            .map(|(stored, label)| match stored {
                Stored::F16(bits) => card.store.load_host(&owner, label, &HostTensor::f16(&bits)),
                Stored::F32(values) => {
                    card.store
                        .load_host(&owner, label, &HostTensor::f32(&values))
                }
            })
            .collect::<Result<Vec<_>, _>>()
            .expect("tensors");
    } else {
        runner = runner
            .with_transformer_at(Math::Fp32)
            .expect("the transformer areas")
            .with_clip()
            .expect("the clip area");
        let at = arena(program, batch).expect("an arena");
        plan = (
            launches(program, &at, batch).expect("lowers"),
            at.total_bytes,
        );
        tensors = names
            .iter()
            .zip(weights(program))
            .map(|(label, values)| {
                card.store
                    .load_host(&owner, label, &HostTensor::f32(&values))
            })
            .collect::<Result<Vec<_>, _>>()
            .expect("tensors");
    }
    let device_arena = runner.alloc_arena(plan.1).expect("an arena");
    let mut bound = Bound::from_plan(&runner, plan.0, &device_arena).expect("bound");
    let buffers: Vec<_> = tensors.iter().map(|t| t.buffer()).collect();
    let mut staged = runner.alloc_input(input.len()).expect("an input");
    runner.upload_input(input, &mut staged).expect("an upload");
    bound.run(&runner, &staged, &buffers).expect("a run");
    bound.read_output(&runner).expect("a read")
}

/// The replay of sizes 1, 2, 5 and the largest equals the eager forward bit for bit, and traffic
/// captures nothing.
fn replays_equal_eager(card: &Card, program: &Program, name: &str, fp16: bool) {
    let mut session = open(card, program, name, fp16);
    let precision = if fp16 {
        Precision::Fp16
    } else {
        Precision::Fp32
    };
    let captured = gpu_nn::net::cuda::graphs_captured();
    let before = session.load_report();
    assert_eq!(
        before.counts.graphs, MAX_BATCH,
        "{name}: one graph per size"
    );
    let one = images(program, 1).len();
    let input = images(program, MAX_BATCH);
    for batch in [1, 2, 5, MAX_BATCH] {
        let part = &input[..batch * one];
        let want = eager(card, program, name, fp16, batch, part);
        let got = session
            .run_at(precision, batch, part)
            .expect("a replay, no value left FP16's range");
        assert_eq!(
            bits(&got.rows),
            bits(&want),
            "{name}: batch {batch} replay against the eager forward"
        );
    }
    assert_eq!(session.load_report(), before);
    assert_eq!(gpu_nn::net::cuda::graphs_captured(), captured);
}

#[test]
#[ignore = "needs a card: scripts/test/gpu_device_tests.sh runs it"]
fn the_conv_session_loads_with_fewer_passes_than_sizes_and_replays_the_eager_bytes() {
    let card = card();
    let program = convolutions_only();
    let fp32 = open(&card, &program, "conv32", false).load_report();
    assert_eq!(fp32.counts.eager_passes, 1);
    assert_eq!(fp32.counts.graphs, MAX_BATCH);
    let fp16 = open(&card, &program, "conv16", true).load_report();
    assert!(
        (1..=3).contains(&fp16.counts.eager_passes),
        "one pass per tile bucket at most, got {}",
        fp16.counts.eager_passes
    );
    assert_eq!(fp16.counts.graphs, MAX_BATCH);
    replays_equal_eager(&card, &program, "conv32r", false);
    replays_equal_eager(&card, &program, "conv16r", true);
}

#[test]
#[ignore = "needs a card: scripts/test/gpu_device_tests.sh runs it"]
fn a_linear_program_keeps_an_eager_pass_for_every_size_and_replays_the_eager_bytes() {
    let card = card();
    let program = attention();
    for fp16 in [false, true] {
        let name = if fp16 { "lin16" } else { "lin32" };
        let report = open(&card, &program, name, fp16).load_report();
        assert_eq!(report.counts.eager_passes, MAX_BATCH, "{name}");
        assert_eq!(report.counts.graphs, MAX_BATCH, "{name}");
    }
    replays_equal_eager(&card, &program, "lin32r", false);
}
