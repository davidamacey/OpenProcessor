//! A captured FP32 session answers the bytes of the eager runner (card F3 of plan 12): every batch
//! size of the transformer-step program and the squeeze-excite block, replayed from a graph, equals
//! the same program launched step by step on the same weights and input, with the default read, the
//! pageable read and TF32 products; the best-class read on the card equals the first maximum of the
//! rows; an image alone is the same image in a batch.
//!
//! Pending wave run: needs `--features kernels` with the `gelu`, `attn`, `norm` and `clip` areas
//! built, a card and `CUDAKIT_REQUIRE_GPU=1`; without the switch every test returns at once. The TF32
//! test also needs compute capability 8.0 or newer and skips below it.
//! `CUDAKIT_REQUIRE_GPU=1 cargo test -p gpu_nn --features kernels --test session_replay_fp32`

#[expect(
    dead_code,
    reason = "the helpers of the shared module serve the other tests"
)]
#[path = "common/mod.rs"]
mod common;
mod seq_programs;

use std::sync::Arc;
use std::time::Duration;

use cudakit::cudarc::driver::DevicePtr;
use gpu_nn::kernels::linear::Math;
use gpu_nn::kernels::{NnRuntime, Options};
use gpu_nn::net::cuda::{
    Bound, DeviceSource, Model, PrecisionSessions, ReadMode, Runner, SessionOptions,
};
use gpu_nn::net::fp16::Precision;
use gpu_nn::net::session::arena;
use gpu_nn::net::tune::{Tiles, TuneTable};
use gpu_nn::net::{Program, ProgramInput};
use gpu_runtime::weights::HostTensor;
use gpu_runtime::{
    CudaDevice, DeviceSelection, EvictingGovernor, ModelId, NoSink, PinnedPool, VramBudget,
    WeightStore,
};

const MAX_BATCH: usize = 4;

struct Card {
    store: WeightStore<CudaDevice>,
}

fn card() -> Card {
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
    let store = WeightStore::new(dev, gov, staging, Arc::new(NoSink), Duration::from_secs(60));
    Card { store }
}

fn weights(program: &Program) -> Vec<Vec<f32>> {
    program
        .weights
        .iter()
        .enumerate()
        .map(|(i, w)| common::values(w.len, 2000 + i as u32, -0.5, 0.5))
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

fn session(
    card: &Card,
    program: &Program,
    name: &str,
    options: SessionOptions,
) -> PrecisionSessions {
    let labels = labels(program, name);
    let runtime = Arc::new(NnRuntime::open(0, Options::default()).expect("a runtime per session"));
    PrecisionSessions::load_in_with(
        &runtime,
        (&card.store, &ModelId::new(name)),
        Model {
            program,
            labels: labels.iter().map(String::as_str).collect(),
            weights: weights(program),
        },
        (MAX_BATCH, false, &Tiles(&TuneTable::new())),
        None,
        options,
    )
    .expect("a session")
}

/// The eager forward of `program` at `batch` images, launched step by step on a runner of its own
/// with the products at `math`: what the session ran before it captured graphs.
fn eager(card: &Card, program: &Program, math: Math, batch: usize, input: &[u8]) -> Vec<f32> {
    let runtime = Arc::new(NnRuntime::open(0, Options::default()).expect("an eager runtime"));
    let runner = Runner::load(&runtime)
        .expect("a runner")
        .with_transformer_at(math)
        .expect("the transformer areas")
        .with_clip()
        .expect("the clip area");
    let plan = arena(program, batch).expect("a plan");
    let device_arena = runner.alloc_arena(plan.total_bytes).expect("an arena");
    let mut bound = Bound::new(&runner, program, &plan, batch, &device_arena).expect("bound");
    let owner = ModelId::new("eager");
    let tensors: Vec<_> = labels(program, "eager")
        .iter()
        .zip(weights(program))
        .map(|(label, values)| {
            card.store
                .load_host(&owner, label, &HostTensor::f32(&values))
                .expect("a weight")
        })
        .collect();
    let buffers: Vec<_> = tensors.iter().map(|t| t.buffer()).collect();
    let mut staged = runner.alloc_input(input.len()).expect("an input");
    runner.upload_input(input, &mut staged).expect("an upload");
    bound.run(&runner, &staged, &buffers).expect("a run");
    bound.read_output(&runner).expect("a read")
}

fn replay_equals_eager(card: &Card, program: &Program, name: &str, options: SessionOptions) {
    let mut captured = session(card, program, name, options);
    assert_eq!(
        captured.load_report().counts.graphs,
        MAX_BATCH,
        "{name}: one graph per batch size"
    );
    let one = images(program, 1).len();
    let input = images(program, MAX_BATCH);
    for batch in 1..=MAX_BATCH {
        let part = &input[..batch * one];
        let want = eager(card, program, options.math, batch, part);
        let got = captured
            .run_at(Precision::Fp32, batch, part)
            .expect("a replay");
        assert_eq!(
            bits(&got.rows),
            bits(&want),
            "{name}: batch {batch} replay against the eager run"
        );
    }
    // An image alone is the same image in a batch (batch invariance keeps holding under capture).
    let alone = captured
        .run_at(Precision::Fp32, 1, &input[one..2 * one])
        .expect("alone");
    let together = captured
        .run_at(Precision::Fp32, MAX_BATCH, &input)
        .expect("together");
    let per = together.rows.len() / MAX_BATCH;
    assert_eq!(
        bits(&alone.rows),
        bits(&together.rows[per..2 * per]),
        "{name}: image 1 alone against image 1 of the batch"
    );
}

#[test]
#[ignore = "needs a card: scripts/test/gpu_device_tests.sh runs it"]
fn the_transformer_program_replays_the_bytes_of_the_eager_run_at_every_size() {
    let card = card();
    let program = seq_programs::attention();
    for (name, read) in [
        ("attention_pinned", ReadMode::Pinned),
        ("attention_pageable", ReadMode::Pageable),
    ] {
        let options = SessionOptions {
            math: Math::Fp32,
            read,
            ..SessionOptions::default()
        };
        replay_equals_eager(&card, &program, name, options);
    }
}

#[test]
#[ignore = "needs a card: scripts/test/gpu_device_tests.sh runs it"]
fn tf32_products_replay_the_bytes_of_the_eager_tf32_run() {
    let card = card();
    let runtime = NnRuntime::open(0, Options::default()).expect("a runtime");
    let capability = runtime.gpu().compute_capability();
    assert!(
        !(capability.major < 8),
        "missing input: TF32 needs compute capability 8.0"
    );
    let options = SessionOptions {
        math: Math::Tf32,
        read: ReadMode::Pinned,
        ..SessionOptions::default()
    };
    replay_equals_eager(&card, &seq_programs::attention(), "attention_tf32", options);
}

#[test]
#[ignore = "needs a card: scripts/test/gpu_device_tests.sh runs it"]
fn the_squeeze_excite_block_replays_the_bytes_of_the_eager_run_at_every_size() {
    let card = card();
    replay_equals_eager(
        &card,
        &seq_programs::block(),
        "block",
        SessionOptions::default(),
    );
}

#[test]
#[ignore = "needs a card: scripts/test/gpu_device_tests.sh runs it"]
fn the_best_class_read_on_the_card_is_the_first_maximum_of_the_rows() {
    let card = card();
    let program = seq_programs::attention();
    let options = SessionOptions {
        math: Math::Fp32,
        read: ReadMode::Pageable,
        ..SessionOptions::default()
    };
    let mut captured = session(&card, &program, "best", options);
    let columns = program.buffers[program.output.0 as usize].c;
    let runtime = NnRuntime::open(0, Options::default()).expect("a runtime");
    let stream = runtime.stream();
    for batch in 1..=MAX_BATCH {
        let input = images(&program, batch);
        let rows = captured
            .run_at(Precision::Fp32, batch, &input)
            .expect("the rows")
            .rows;
        let on_card = stream.clone_htod(&input).expect("an upload");
        stream.synchronize().expect("the upload finished");
        let (addr, _held) = on_card.device_ptr(stream);
        let (index, value) = captured
            .best_from_device_at(batch, &[DeviceSource::new(addr, input.len())], columns)
            .expect("the best read");
        let (want_index, want_value): (Vec<u32>, Vec<f32>) = rows
            .chunks(columns)
            .map(|row| {
                let (at, best) =
                    row.iter()
                        .enumerate()
                        .fold((0, f32::NEG_INFINITY), |(at, best), (i, v)| {
                            if *v > best { (i, *v) } else { (at, best) }
                        });
                (at as u32, best)
            })
            .unzip();
        assert_eq!(index, want_index, "batch {batch}: best classes");
        assert_eq!(
            bits(&value),
            bits(&want_value),
            "batch {batch}: best values"
        );
    }
}

#[test]
#[ignore = "needs a card: scripts/test/gpu_device_tests.sh runs it"]
fn an_fp16_session_takes_neither_pageable_reads_nor_tf32_products() {
    let card = card();
    let program = seq_programs::attention();
    let runtime = Arc::new(NnRuntime::open(0, Options::default()).expect("a runtime"));
    let names = labels(&program, "refused");
    for options in [
        SessionOptions {
            math: Math::Fp32,
            read: ReadMode::Pageable,
            ..SessionOptions::default()
        },
        SessionOptions {
            math: Math::Tf32,
            read: ReadMode::Pinned,
            ..SessionOptions::default()
        },
    ] {
        let refused = PrecisionSessions::load_in_with(
            &runtime,
            (&card.store, &ModelId::new("refused")),
            Model {
                program: &program,
                labels: names.iter().map(String::as_str).collect(),
                weights: weights(&program),
            },
            (MAX_BATCH, true, &Tiles(&TuneTable::new())),
            None,
            options,
        );
        assert!(refused.is_err(), "{options:?} at FP16");
    }
}
