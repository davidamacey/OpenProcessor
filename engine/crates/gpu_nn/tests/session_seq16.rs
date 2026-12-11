//! The FP16 forms of the sequence and squeeze-excite steps on a real card (lane `v8-ocr-fp16`): a
//! small attention program (a row table, rotary embedding, attention, a product, GELU, a layer norm
//! and an FP32 class head) and a squeeze-excite block (window, global pool, gate, product, layer
//! norm) each answer the same as their FP32 session within FP16's rounding, and an image's rows do
//! not depend on its batch-mates.
//!
//! Pending wave run: needs `--features kernels` with the `convmma`, `attn`, `gelu`, `norm` and
//! (for the block) `ocr16` areas built, a card of compute capability 8.0 or newer and
//! `CUDAKIT_REQUIRE_GPU=1`; without the switch every test returns at once. The block test skips with a
//! note while the `ocr16` area is not built.
//! `CUDAKIT_REQUIRE_GPU=1 cargo test -p gpu_nn --features kernels --test session_seq16 -- --nocapture`

#[expect(
    dead_code,
    reason = "the helpers of the shared module serve the other tests"
)]
#[path = "common/mod.rs"]
mod common;
mod seq_programs;

use std::sync::Arc;
use std::time::Duration;

use gpu_nn::kernels::{NnRuntime, Options};
use gpu_nn::net::cuda::{Model, PrecisionSessions};
use gpu_nn::net::fp16::Precision;
use gpu_nn::net::tune::{Tiles, TuneTable};
use gpu_nn::net::{Program, ProgramInput};
use gpu_runtime::{
    CudaDevice, DeviceSelection, EvictingGovernor, ModelId, NoSink, PinnedPool, VramBudget,
    WeightStore,
};

const MAX_BATCH: usize = 4;

struct Card {
    store: WeightStore<CudaDevice>,
}

fn card() -> Option<Card> {
    if std::env::var_os("CUDAKIT_REQUIRE_GPU").is_none_or(|v| v != "1") {
        eprintln!("skipping: set CUDAKIT_REQUIRE_GPU=1 to run GPU tests");
        return None;
    }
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
    Some(Card { store })
}

/// Weights of every length, uniform in a small range (a gain of one for a layer norm's even
/// weights is not needed: the data is only to tell a wrong form from the right one).
fn weights(program: &Program) -> Vec<Vec<f32>> {
    program
        .weights
        .iter()
        .enumerate()
        .map(|(i, w)| common::values(w.len, 1000 + i as u32, -0.5, 0.5))
        .collect()
}

fn open(card: &Card, program: &Program, name: &str, fp16: bool) -> PrecisionSessions {
    let host = weights(program);
    let labels: Vec<String> = (0..program.weights.len())
        .map(|i| format!("{name}_{i}"))
        .collect();
    let runtime = Arc::new(NnRuntime::open(0, Options::default()).expect("a runtime per session"));
    PrecisionSessions::load(
        &runtime,
        (&card.store, &ModelId::new(name)),
        Model {
            program,
            labels: labels.iter().map(String::as_str).collect(),
            weights: host,
        },
        (MAX_BATCH, fp16, &Tiles(&TuneTable::new())),
    )
    .expect("a session")
}

fn images(program: &Program, n: usize) -> Vec<u8> {
    let ProgramInput::Planes { hw } = program.input else {
        panic!("planes")
    };
    common::values(n * 3 * hw.0 * hw.1, 77, 0.0, 255.0)
        .iter()
        .map(|v| *v as u8)
        .collect()
}

fn max_abs(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f32::max)
}

fn compare(card: &Card, program: &Program, name: &str, bound: f32) {
    let mut fp32 = open(card, program, &format!("{name}32"), false);
    let mut fp16 = open(card, program, &format!("{name}16"), true);
    let input = images(program, 3);
    let want = fp32.run_at(Precision::Fp32, 3, &input).expect("FP32");
    let got = fp16.run_at(Precision::Fp16, 3, &input).expect("FP16");
    assert!(!got.fell_back, "no value left FP16's range");
    let diff = max_abs(&want.rows, &got.rows);
    eprintln!("{name}: max abs {diff:.3e} over {} values", want.rows.len());
    assert!(diff > 0.0, "{name}: the FP16 session ran the FP32 kernels");
    assert!(diff <= bound, "{name}: {diff} > {bound}");
    // Batch invariance: image 1 alone is image 1 of the batch, bit for bit.
    let per = input.len() / 3;
    let alone = fp16
        .run_at(Precision::Fp16, 1, &input[per..2 * per])
        .expect("one image");
    let rows = got.rows.len() / 3;
    assert_eq!(
        alone.rows.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        got.rows[rows..2 * rows]
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>()
    );
}

#[test]
fn the_attention_program_answers_in_fp16_as_in_fp32() {
    let Some(card) = card() else { return };
    compare(&card, &seq_programs::attention(), "attention", 1.5e-3);
}

#[test]
fn the_squeeze_excite_block_answers_in_fp16_as_in_fp32() {
    let Some(card) = card() else { return };
    if gpu_nn::net::cuda::Runner::check_ocr16_built().is_err() {
        eprintln!("skipping: the ocr16 area is not built into this binary");
        return;
    }
    compare(&card, &seq_programs::block(), "block", 1.5e-3);
}
